"""Integer component programs: chains of contractions, elementwise maps, sums, prefix sums, fills and views.

Every direct operation of the source function is given one meaning from its indexing maps and typed scalar
body.  Values stay symbolic (uniform constants, reshapes, permutations, broadcasts, widenings) until a device
operation or a return needs them, so a widening of a permuted view is one movement and not three.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from xdsl.ir.affine import AffineConstantExpr

from ..program import Decline, Op, Program, prod
from ..spelling import FULL, I32, LinearSpelling, publish_in_order, substitute
from ..wholeprog import bind_single_task
from . import ir
from . import scalar as S
from .scalar import E

PRIORITY = 60


INTEGERS = ("i8", "i16", "i32", "i64")


class NotMine(Exception):
    """The program contains an operation outside the integer component vocabulary."""


@dataclass(frozen=True)
class Val:
    """A tensor value: `const` uniform, or tensor `name` seen through one movement `form`."""
    shape: tuple
    dtype: str
    name: str | None = None
    const: int | None = None
    form: tuple | None = None      # None | ("reshape",) | ("permute", perm) | ("broadcast",) | ("repeat", repeats)
    base: tuple | None = None      # (shape, dtype) of `name` when form or widening is pending

    @property
    def plain(self) -> bool:
        return self.const is None and self.form is None and self.base is None


def _strip(shape):
    return tuple(d for d in shape if d != 1)


class Builder:
    def __init__(self, func, text):
        self.func, self.p, self.env = func, Program("linalg", source_text=text), {}
        self.range: dict = {}       # proven bounds of int32 tensors
        self.exact = True           # the persisted commands never saturate where the source wraps
        self.index = 0
        for a in func.body.block.args:
            n = ir.arg_name(a)
            shape, dtype = ir.shape(a.type), ir.dtype(a.type)
            if dtype == "i1":                   # held as the byte 0 or 1: command buffers have no i1
                dtype, self.range[n] = "i8", (0, 1)
            if dtype not in INTEGERS:
                raise NotMine(f"argument {n}: {a.type}")
            self.p.add(n, shape, dtype, "input")
            self.env[a] = Val(shape, dtype, n)

    # ---- values --------------------------------------------------------------------------------
    def temp(self, shape, dtype, hint="t") -> str:
        n = self.p.fresh(hint)
        self.p.add(n, shape, dtype, "intermediate")
        return n

    def emit(self, kind, operands, attrs, **kw):
        self.p.ops.append(Op(kind, operands, attrs, (self.index,), **kw))

    def result(self, kind, operands, attrs, shape, dtype) -> Val:
        n = self.temp(shape, dtype)
        self.emit(kind, {**operands, "dst": n}, attrs)
        return Val(tuple(shape), dtype, n)

    def map(self, terms, const, relu, shape, dtype, scale=1.0) -> Val:
        """dst = narrow(act(sum(w * tensor) + const) * scale) over (weight, tensor name) terms, scale a power of two."""
        dst = self.temp(tuple(shape), dtype)
        said = LinearSpelling(self.p, terms, const, relu, dst, scale, ranges=self.range)
        self.exact &= said.exact
        self.range[dst] = said.range.get(dst, FULL[dtype])
        self.emit("linear_map", {**{f"src{i}": n for i, (_, n) in enumerate(terms)}, "dst": dst},
                  {"weights": [w for w, _ in terms], "constant": const, "relu": relu, "scale": scale}, persist=said.recs)
        return Val(tuple(shape), dtype, dst)

    def move(self, v: Val, dst: str):
        """Realize a pending view (or an identity copy) into tensor `dst`."""
        if v.const is not None:
            return self.emit("fill", {"dst": dst}, {"value_code": v.const, "output_dtype": v.dtype})
        a = {"output_dtype": v.dtype}
        if v.form:
            a["form"] = v.form[0]
            if v.form[0] == "permute":
                a["perm"] = list(v.form[1])
            elif v.form[0] == "repeat":
                a["repeats"] = list(v.form[1])
        self.emit("movement", {"src": v.name, "dst": dst}, a)

    def mat(self, v: Val) -> Val:
        """A declared tensor holding v exactly."""
        if v.plain:
            return v
        n = self.temp(v.shape, v.dtype, "view")
        base = self.p.tensors[v.name].dtype if v.name else v.dtype
        self.range[n] = (v.const, v.const) if v.const is not None else self.range.get(v.name, FULL.get(base))
        if v.form == ("reshape",) and v.base[1] == v.dtype:
            self.p.storage[n] = v.name        # row-major reshape: the same bytes under another shape
        self.move(v, n)
        return Val(v.shape, v.dtype, n)

    def _through(self, v: Val, form, shape) -> Val:
        base = v.base or (v.shape, v.dtype)
        return Val(tuple(shape), v.dtype, v.name, None, form, base)

    def reshape(self, v: Val, shape) -> Val:
        shape = tuple(shape)
        if shape == v.shape:
            return v
        if v.const is not None:
            return replace(v, shape=shape)
        if v.form is None or v.form == ("reshape",):
            if v.base and shape == v.base[0]:
                return replace(v, shape=shape, form=None, base=None if v.base[1] == v.dtype else v.base)
            return self._through(v, ("reshape",), shape)
        return self.reshape(self.mat(v), shape)

    def permute(self, v: Val, perm) -> Val:
        perm = tuple(perm)
        shape = tuple(v.shape[i] for i in perm)
        if v.const is not None:
            return replace(v, shape=shape)
        moved = [i for i in perm if v.shape[i] != 1]
        if moved == sorted(moved):              # only unit dimensions move
            return self.reshape(v, shape)
        if v.form is None:
            return self._through(v, ("permute", perm), shape)
        if v.form[0] == "permute":
            q = tuple(v.form[1][i] for i in perm)
            if q == tuple(range(len(q))):
                return replace(v, shape=shape, form=None, base=None if v.base[1] == v.dtype else v.base)
            return self._through(v, ("permute", q), shape)
        return self.permute(self.mat(v), perm)

    def widen(self, v: Val, dtype) -> Val:
        if v.dtype == dtype:
            return v
        if v.const is not None:
            return replace(v, dtype=dtype)
        return replace(v, dtype=dtype, base=v.base or (v.shape, v.dtype))

    def access(self, v: Val, dims, order, extents) -> tuple[Val, bool]:
        """Operand read at loop dims `dims`, as a tensor over `order`.  (value, True) when it only covers a
        trailing part of `order` and so broadcasts along the leading dimensions."""
        if None in dims or len(set(dims)) != len(dims):
            raise NotMine("an operand access which is not a projected permutation")
        pos = {d: i for i, d in enumerate(order)}
        if any(d not in pos for d in dims):
            raise NotMine("an operand access outside the result dimensions")
        by = sorted(range(len(dims)), key=lambda i: pos[dims[i]])
        v = self.permute(v, by)
        have = [dims[i] for i in by]
        missing = [d for d in order if d not in have]
        if not missing:
            return v, False
        if v.const is not None:
            return replace(v, shape=tuple(extents[d] for d in order)), False
        core = [d for d in order if extents[d] != 1]
        lack = [d for d in core if d not in have]
        full = tuple(extents[d] for d in order)
        if not lack:
            return self.reshape(v, full), False
        if core[:len(lack)] == lack:
            return self.reshape(v, tuple(extents[d] for d in order if pos[d] > pos[lack[-1]])), True
        one = self.reshape(v, tuple(extents[d] if d in have else 1 for d in order))
        if one.form:
            one = self.mat(one)
        return self._through(one, ("repeat", tuple(1 if d in have else extents[d] for d in order)), full), False

    def broadcast(self, v: Val, shape) -> Val:
        return v if v.shape == tuple(shape) else self._through(self.mat(v) if v.form else v, ("broadcast",), shape)

    # ---- operations ----------------------------------------------------------------------------
    def value(self, v) -> Val:
        if v not in self.env:
            c = S.splat(v)
            if c is not None and c.type in INTEGERS:
                self.env[v] = Val(ir.shape(v.type), c.type, const=c.value)
            else:
                raise NotMine(f"value of {ir.op_name(v.owner) if hasattr(v.owner, 'results') else 'block'}")
        return self.env[v]

    def run(self) -> Program:
        for i, o in enumerate(ir.body_ops(self.func)):
            self.index = i
            n = ir.op_name(o)
            if n in ("arith.constant", "tensor.empty", "tensor.splat", "linalg.fill"):
                continue
            if n in ("tensor.collapse_shape", "tensor.expand_shape", "tensor.cast"):
                self.env[o.results[0]] = self.reshape(self.value(o.operands[0]), ir.shape(o.results[0].type))
                continue
            if n in ("tensor.extract", "tensor.from_elements") and prod(ir.shape(o.results[0].type)) == 1 == prod(ir.shape(o.operands[0].type)):
                self.env[o.results[0]] = self.reshape(self.value(o.operands[0]), ir.shape(o.results[0].type))
                continue            # the only element of a tensor, as a scalar and back
            g = S.structured(o)
            if g is None:
                raise NotMine(ir.describe(o))
            for j, r in enumerate(o.results):
                self.env[r] = self.operation(g, j)
        return self.finish()

    def finish(self) -> Program:
        names, public = [], result_names(self.func)
        for y, r in zip(public, ir.returned(self.func)):
            v = self.value(r)
            if v.dtype != ir.dtype(r.type):
                raise NotMine(f"result type {r.type}")
            t = self.p.tensors.get(v.name) if v.plain else None
            if t is not None and t.role == "intermediate" and v.name not in self.p.storage:
                self._rename(v.name, y)
            else:
                self.p.add(y, v.shape, v.dtype, "output")
                self.index = len(ir.body_ops(self.func)) - 1
                src = self.p.tensors.get(v.name)
                users = [o for o in self.p.ops if v.name in o.operands.values()]
                self.move(v, y)
                if (v.form == ("reshape",) and v.base[1] == v.dtype and src.role == "intermediate"
                        and v.name not in self.p.storage and len(users) == 1):
                    self.p.storage[v.name] = y      # the producer writes the result bytes directly
            names.append(y)
        self.p.outputs = names
        self._schedule()
        ts = self.p.tensors
        self.p.tensors = {n: t for n, t in ts.items() if n not in names} | {n: ts[n] for n in names}
        return self.p if self.exact else self._whole_program()

    def _schedule(self):
        """Order operations by result: the pointer ABI lists results in the order of the commands publishing them,
        then the results no publishing command writes."""
        p, made, order = self.p, {}, []
        for o in p.ops:
            made[o.dst] = o

        def visit(o):
            if any(o is x for x in order):
                return
            for k, n in o.operands.items():
                if k != "dst" and n in made and made[n] is not o:
                    visit(made[n])
            order.append(o)
        for y in p.outputs:
            visit(made[y])
        p.ops = order
        if self.exact:
            publish_in_order(p)

    def _whole_program(self):
        """The commands would saturate where the source wraps: state the program as one device kernel instead."""
        rets = ir.returned(self.func)
        if len(set(rets)) != len(rets) or any(r in self.func.body.block.args for r in rets):
            raise Decline("a wrapping int32 sum beside a repeated or directly returned value has no exact boundary",
                          "func.return")
        for t in self.p.tensors.values():
            if t.role == "intermediate":
                t.role = "scratch"          # module storage: neither a pointer nor a declared tensor
        for o in self.p.ops:
            o.persist = []
        return bind_single_task(self.p, self.func)

    def _rename(self, old, new):
        if new in self.p.tensors:
            raise ValueError(f"tensor {new} already exists")
        t = self.p.tensors.pop(old)
        t.name, t.role = new, "output"
        self.p.tensors[new] = t
        substitute(self.p, old, new)
        self.range[new] = self.range.pop(old, FULL.get(t.dtype))
        self.p.storage = {a: new if b == old else b for a, b in self.p.storage.items()}
        self.env = {k: replace(v, name=new) if v.name == old else v for k, v in self.env.items()}

    def operation(self, g: S.Struct, j: int) -> Val:
        e, out = g.yields[j], len(g.ins) + j
        shape, dtype = ir.shape(g.op.results[j].type), ir.dtype(g.op.results[j].type)
        if dtype == "i1" and e.op == "arg":
            e, dtype = E("arith.extui", "i8", (e,)), "i8"
        if dtype not in INTEGERS:
            raise NotMine(f"result type {dtype}")
        if 0 in shape:
            return Val(shape, dtype, const=0)       # no element to compute
        om = g.maps[out]
        if None in om or len(set(om)) != len(om):
            raise NotMine("a result map which is not a projected permutation")
        if any(x.op == "opaque" or not S.width(x.type) for x in e.leaves()):
            raise NotMine(str(e)[:200])
        if g.parallel:
            if e.op == "const":
                return Val(shape, dtype, const=e.value)
            if sorted(om) != list(range(len(g.iterators))):
                raise NotMine("a parallel dimension absent from the result")
            f, init = (self._accumulated(e, out), self.value(g.outs[j])) if out in g.used(e) else (e, None)
            if f is not None and f.op == "arith.muli" and dtype == "i32":
                f, args = self.operands(g, f)
                sides = [_byte_leaf(x) for x in f.args] if f.op == "arith.muli" else [None]
                if None not in sides and args[sides[0]][1] != args[sides[1]][1]:        # an outer product
                    r = self.contraction(args[sides[0]], args[sides[1]], om, g.extents, shape)
                    return self.add_init(r, init) if init else r
            e, args = self.operands(g, e)
            if e.op == "const":
                return Val(shape, dtype, const=e.value)
            return self.elementwise(e, args, om, g.extents, dtype)
        if any(n == 0 for n, i in zip(g.extents, g.iterators) if i == "reduction"):
            return self.value(g.outs[j])            # no iteration: the initial value is the result
        f = self._accumulated(e, out)
        if f is None:
            raise Decline(f"a reduction with scalar body {e} has no exact device form here"[:900], ir.op_name(g.op))
        init = self.value(g.outs[j])
        return self.reduction(g, f, om, shape, dtype, init)

    def read(self, g: S.Struct, i: int) -> tuple[Val, tuple]:
        """Operand i and its loop dims.  A unit axis read at constant index 0 names no loop and is dropped."""
        v, m = self.value((g.ins + g.outs)[i]), g.maps[i]
        if None not in m or not g.raw_maps:
            return v, m
        zero = lambda x: isinstance(x, AffineConstantExpr) and x.value == 0
        keep = [a for a, x in enumerate(g.raw_maps[i].results) if not (v.shape[a] == 1 and zero(x))]
        return self.reshape(v, tuple(v.shape[a] for a in keep)), tuple(m[a] for a in keep)

    def operands(self, g: S.Struct, e: E):
        """The body over what the operands really hold: uniform values fold, a pending widening moves into the body."""
        args = {i: self.read(g, i) for i in g.used(e)}
        for i, (v, m) in list(args.items()):
            leaf = next(x for x in e.leaves() if x.op == "arg" and x.value == i)
            if v.const is not None:
                e = _replace(e, leaf, E("const", leaf.type, value=v.const))
                del args[i]
            elif leaf.type == "i1":
                e = _from_byte(e, leaf)
            elif v.dtype == "i32" and v.base and v.base[1] == "i8":
                e = _replace(e, leaf, E("arith.extsi", "i32", (E("arg", "i8", value=i),)))
                args[i] = (replace(v, dtype="i8", base=v.base if v.form else None), m)
        return S.fold(e), args

    def _accumulated(self, e: E, out: int) -> E | None:
        """f when e == out + f and f does not read the accumulator."""
        if e.op != "arith.addi":
            return None
        a, b = e.args
        is_out = lambda x: x.op == "arg" and x.value == out
        reads = lambda x: any(is_out(y) for y in x.leaves())
        if is_out(a) and not reads(b):
            return b
        if is_out(b) and not reads(a):
            return a
        for x, y in ((a, b), (b, a)):           # (out + f1) + f2
            if not reads(y):
                f = self._accumulated(x, out)
                if f is not None:
                    return S.fold(E("arith.addi", e.type, (f, y)))
        return None

    def add_init(self, r: Val, init: Val) -> Val:
        if init.const == 0:
            return r
        if r.dtype != "i32":
            order = tuple(range(len(r.shape)))
            return self.combine([(1, "s", r, order), (1, "s", init, order)], 0, order, r.shape, r.shape, r.dtype)
        r = self.mat(r)
        if init.const is not None:
            return self.map([(1, r.name)], init.const, False, r.shape, "i32")
        return self.map([(1, r.name), (1, self.mat(init).name)], 0, False, r.shape, "i32")

    # ---- elementwise ---------------------------------------------------------------------------
    def elementwise(self, e: E, args: dict, om, extents, dtype) -> Val:
        shape = tuple(extents[d] for d in om)
        # One position per distinct operand access.
        canon, first = {}, {}
        for i in sorted(args):
            canon[i] = first.setdefault(args[i], i)
        if any(canon[i] != i for i in canon):
            e = _rename_args(e, canon)
        used = sorted({x.value for x in e.leaves() if x.op == "arg"})
        if any(x.op == "index" for x in e.leaves()):
            raise NotMine("payload computed from loop indices")
        wide = [i for i in used if args[i][0].dtype != "i8"]
        if dtype in ("i16", "i64") or any(args[i][0].dtype in ("i16", "i64") for i in used):
            return self.wide(e, args, om, extents, shape, dtype)
        if not wide and len(used) <= 2:
            fit = S.fit_i8(e, used, (-128, 127) if dtype == "i8" else None) if used else S.Fit((), e.value, False)
            if fit and max(map(abs, fit.weights), default=0) <= 381:
                return self.affine(fit, [args[i] for i in used], om, extents, shape, dtype)
        a = S.affine(e)
        try:
            if _over_args(a) and dtype == "i32":
                return self.chain(a, args, om, extents, shape)
            if _over_args(a) and dtype == "i8" and not wide:
                return self.wrapped(a, args, om, extents, shape)
        except Decline:
            return self.wide(e, args, om, extents, shape, dtype)
        # Evaluate one int8-valued subexpression first, then the rest over its result.
        for s in _subexpressions(e):
            pos = sorted({x.value for x in s.leaves() if x.op == "arg"})
            if len(pos) > 2 or any(args[i][0].dtype != "i8" for i in pos) or S.width(s.type) not in (8, 32):
                continue
            fit, linear = S.fit_i8(s, pos), S.affine(s)
            if fit is not None and _byte_range(s, pos):
                t = self.mat(self.affine(fit, [args[i] for i in pos], om, extents, shape, "i8"))
            elif s.type == "i8" and _over_args(linear):
                t = self.mat(self.wrapped(linear, args, om, extents, shape))
            else:
                continue
            new = max(args) + 1
            leaf = E("arg", "i8", value=new)
            rest = _replace(e, s, leaf if s.type == "i8" else E("arith.extsi", s.type, (leaf,)))
            return self.elementwise(S.fold(rest), {**args, new: (t, tuple(om))}, om, extents, dtype)
        return self.wide(e, args, om, extents, shape, dtype)

    def wide(self, e: E, args, om, extents, shape, dtype) -> Val:
        """A linear map modulo the result width over operands and subexpressions of any integer type."""
        f = S.linear_form(e)
        if f is None:
            used = sorted({x.value for x in e.leaves() if x.op == "arg"})
            fit = S.fit_i8(e, used) if used and all(args[i][0].dtype == "i8" for i in used) else None
            inner = _rectified(e) if fit is None else None
            if inner is not None:
                v = self.combine([(1, "s", *args[inner.value])], 0, om, extents, shape, dtype) if inner.op == "arg" else \
                    self.elementwise(inner, args, om, extents, dtype)
                if v.const is not None:
                    return replace(v, const=max(v.const, 0))
                return self.device("wide_relu", {"src": self.mat(v).name}, {}, shape, dtype)
            peak = 0 if fit is None else abs(fit.constant) + sum(128 * abs(w) for w in fit.weights)
            if fit is None or peak >= 1 << 23 or dtype == "i32" or max(map(abs, fit.weights)) > 381:
                raise Decline(f"elementwise body {e} has no proven integer map on this unit"[:900], "linalg.generic")
            r = self.affine(fit, [args[i] for i in used], om, extents, shape, "i32")
            return self.combine([(1, "s", r, om)], 0, om, extents, shape, dtype)
        terms = []
        for (x, ext), w in f.terms:
            if x.op == "arg":
                v, m = args[x.value]
            else:                               # another type's wrapping or a nonlinear step: evaluate it first
                v, m = self.elementwise(x, args, om, extents, x.type), om
            terms.append((w, ext, v, m))
        return self.combine(terms, f.const, om, extents, shape, dtype)

    def combine(self, terms, const, om, extents, shape, dtype) -> Val:
        """sum(weight * ext(value read at dims)) + const modulo 2^width, as one device map."""
        bits, keep = S.width(dtype), []
        for w, ext, v, m in terms:
            if v.const is not None:
                const += w * (v.const if ext == "s" else v.const & ((1 << S.width(v.dtype)) - 1))
            elif S.signed(w, bits):
                keep.append((w, ext, *self.access(v, m, om, extents)))
        const, shape = S.signed(const, bits), tuple(shape)
        if not keep:
            return Val(shape, dtype, const=const)
        keep.sort(key=lambda t: t[3])
        if keep[0][3]:
            keep[0] = (*keep[0][:2], self.broadcast(keep[0][2], shape), False)
        if len(keep) == 1 and S.signed(keep[0][0], bits) == 1 and not const and keep[0][2].dtype == dtype:
            return keep[0][2]
        return self.device("wide_linear", {f"src{i}": self.mat(t[2]).name for i, t in enumerate(keep)},
                        {"weights": [t[0] for t in keep], "exts": [t[1] for t in keep], "constant": const}, shape, dtype)

    def device(self, kind, operands, attrs, shape, dtype) -> Val:
        """A device operation no command states exactly: the program becomes one declared device kernel."""
        self.exact = False
        return self.result(kind, operands, attrs, shape, dtype)

    def affine(self, fit: S.Fit, operands, om, extents, shape, dtype) -> Val:
        keep = [(w, *self.access(v, m, om, extents)) for w, (v, m) in zip(fit.weights, operands) if w]
        const = fit.constant + sum(w * v.const for w, v, _ in keep if v.const is not None)
        keep = [k for k in keep if k[1].const is None]
        if not keep:
            c = max(const, 0) if fit.relu else const
            return Val(shape, dtype, const=max(-128, min(127, c)) if dtype == "i8" else c)
        if len(keep) == 1 and keep[0][0] == 1 and const == 0 and not fit.relu:
            v = keep[0][1]
            return self.widen(self.broadcast(v, shape), dtype)
        keep.sort(key=lambda k: k[2])              # the operand of full extent is x
        if keep[0][2]:
            keep[0] = (keep[0][0], self.broadcast(keep[0][1], shape), False)
        return self.map([(w, self.mat(v).name) for w, v, _ in keep], const, fit.relu, shape, dtype)

    def chain(self, a: S.Affine, args, om, extents, shape) -> Val:
        """A wrapping int32 sum over any number of int8 and int32 operands."""
        terms = []
        const = a.const
        for x, w in a.coefs:
            v, m = args[x.value]
            v, b = self.access(v, m, om, extents)
            if v.const is not None:
                const += w * v.const
                continue
            if v.dtype != "i8":
                if not 1 <= w <= 16:
                    raise Decline("a wide operand is only added, a few times at most", "linalg.generic")
                terms += [(1, v, b)] * w        # repeated accumulating loads
                continue
            if abs(w) > 381:
                raise Decline(f"coefficient {w} exceeds the affine map's admitted magnitude", "linalg.generic")
            terms.append((w, v, b))
        const = S.signed(const, 32)
        if not terms:
            return Val(shape, "i32", const=const)
        terms.sort(key=lambda t: (t[2], t[1].dtype != "i32"))
        if terms[0][2]:
            terms[0] = (terms[0][0], self.broadcast(terms[0][1], shape), False)
        return self.map([(w, self.mat(v).name) for w, v, _ in terms], const, False, shape, "i32")

    def wrapped(self, a: S.Affine, args, om, extents, shape) -> Val:
        """An int8 linear map modulo 256:  v - 256 * floor((v + 128) / 256), the quotient being one scaled readout."""
        terms, const = [], a.const
        for x, w in a.coefs:
            v, b = self.access(*args[x.value], om, extents)
            w = S.signed(w, 8)
            if v.const is not None:
                const += w * v.const
            elif w:
                terms.append((w, v, b))
        const = S.signed(const, 8)
        if not terms:
            return Val(shape, "i8", const=const)
        terms.sort(key=lambda t: t[2])
        if terms[0][2]:
            terms[0] = (terms[0][0], self.broadcast(terms[0][1], shape), False)
        if abs(const) + sum(128 * abs(w) for w, _, _ in terms) > 32639:
            raise Decline("the wrap count of this int8 map exceeds one readout", "linalg.generic")
        named = [(w, self.mat(v).name) for w, v, _ in terms]
        # (2v + 1) / 512 never ties, so half-even rounding is the floor of (v + 128) / 256.
        count = self.map([(2 * w, n) for w, n in named], 2 * const + 1, False, shape, "i8", 2.0 ** -9)
        return self.map(named + [(-256, count.name)], const, False, shape, "i8")

    # ---- reductions ----------------------------------------------------------------------------
    def reduction(self, g: S.Struct, f: E, om, shape, dtype, init) -> Val:
        f, args = self.operands(g, f)
        if any(x.op == "index" for x in f.leaves()):
            return self.prefix(g, f, args, om, shape, dtype, init)
        if f.op == "arith.muli" and len(args) in (1, 2) and dtype == "i32":
            sides = [_byte_leaf(x) for x in f.args]
            if None not in sides:
                return self.add_init(self.contraction(args[sides[0]], args[sides[1]], om, g.extents, shape), init)
        if len(args) == 1 and dtype == "i32":
            i, (v, m) = next(iter(args.items()))
            fit = S.fit_i8(f, [i]) if v.dtype == "i8" else None
            if fit and not fit.relu and -128 <= fit.weights[0] <= 127:
                return self.add_init(self.sum(v, m, fit.weights[0], fit.constant, om, g.extents, shape), init)
        return self.wide_sum(f, args, om, g.extents, shape, dtype, init)

    def wide_sum(self, f: E, args, om, extents, shape, dtype, init) -> Val:
        """init + sum of a linear body modulo the result width: one sum per operand, then one linear map."""
        form, every = S.linear_form(f), tuple(range(len(extents)))
        if form is None or None in extents:
            raise Decline(f"reduction body {f} is not a linear map of its operands"[:900], "linalg.generic")
        red, terms = [d for d in every if d not in om], []
        for (x, ext), w in form.terms:
            if x.op == "arg":
                v, m = args[x.value]
            else:
                v, m = self.elementwise(x, args, every, extents, x.type), every
            if None in m or len(set(m)) != len(m):
                raise NotMine("a sum over a non-projected access")
            w *= prod(extents[d] for d in red if d not in m)
            kept = tuple(d for d in om if d in m)
            if v.const is not None or len(kept) == len(m):
                times = prod(extents[d] for d in m if d in red)
                terms.append((w * times, ext, v if v.const is None else replace(v, shape=tuple(extents[d] for d in kept)), kept))
                continue
            count, out = prod(extents[d] for d in m if d in red), tuple(extents[d] for d in kept)
            if v.dtype == "i8" and ext == "s" and count <= I32[1] // 128:
                only = tuple(n if d in m else 1 for d, n in enumerate(extents))
                r = self.sum(v, m, 1, 0, kept, only, out)
            else:
                order = _order(m, kept)
                x = self.mat(self.permute(v, order))
                r = self.device("wide_sum", {"src": x.name}, {"dims": [i for i, j in enumerate(order) if m[j] in red], "ext": ext}, out, dtype)
                ext = "s"
            terms.append((w, ext, r, kept))
        const = form.const * prod(extents[d] for d in red)
        return self.combine(terms + [(1, "s", init, tuple(om))], const, om, extents, shape, dtype)

    def sum(self, v: Val, m, weight, const, om, extents, shape) -> Val:
        if None in m or len(set(m)) != len(m) or any(d not in m for d in om):
            raise NotMine("a sum over a non-projected access")
        times = prod(extents[d] for d in range(len(extents)) if d not in om)
        extra = prod(extents[d] for d in range(len(extents)) if d not in m)    # dims the operand does not read
        total = S.signed(const * times, 32)
        if v.const is not None or not weight:
            return Val(shape, "i32", const=S.signed((v.const or 0) * weight * times + total, 32))
        red = [d for d in m if d not in om]
        weight *= extra
        if not red:
            f = S.Fit((weight,), total, False)
            return self.affine(f, [(v, m)], om, extents, shape, "i32")
        if weight == 1:
            order = _order(m, om)
            dims = [m[i] for i in order]
            x = self.mat(self.permute(v, order))
            kept = tuple(1 if d in red else extents[d] for d in dims)
            r = self.result("window_sum", {"src": x.name},
                            {"mode": "reduce", "dims": [i for i, d in enumerate(dims) if d in red], "average": False,
                             "layout": "nchw", "readout_scale": 1.0, "output_dtype": "i32"}, kept, "i32")
            self.bounded(r.name, times * -128, times * 127)
            r = self.reshape(r, shape)
        else:
            if not -128 <= weight <= 127:
                raise Decline("a weighted sum outside the signed byte range", "linalg.generic")
            ones = Val(tuple(extents[d] for d in red), "i8", const=weight)
            r = self.contraction((v, m), (ones, tuple(red)), om, extents, shape)
        return self.add_init(r, Val(shape, "i32", const=total))

    def contraction(self, a, b, om, extents, shape) -> Val:
        (va, ma), (vb, mb) = a, b
        for m in (ma, mb):
            if None in m or len(set(m)) != len(m):
                raise NotMine("a contraction over a non-projected access")
        batch = [d for d in om if d in ma and d in mb]
        rows, cols = [d for d in om if d in ma and d not in mb], [d for d in om if d in mb and d not in ma]
        ks = [d for d in range(len(extents)) if d not in om]
        if any((d not in ma) or (d not in mb) for d in ks) or len(batch) + len(rows) + len(cols) != len(om):
            raise Decline("a contraction with a dimension summed over one operand only", "linalg.generic")
        ext = lambda ds: prod(extents[d] for d in ds)
        best = None
        for swap in (False, True):
            (x, mx, r), (y, my, c) = ((va, ma, rows), (vb, mb, cols)) if not swap else ((vb, mb, cols), (va, ma, rows))
            for kord in ([d for d in mx if d in ks], [d for d in my if d in ks]):
                want = batch + r + c
                cost = (_moves(mx, batch + r + kord, extents) * ext(mx) + _moves(my, batch + kord + c, extents) * ext(my)
                        + 4 * _moves(want, list(om), extents) * ext(om))
                if best is None or cost < best[0]:
                    best = (cost, x, mx, r, y, my, c, kord)
        _, x, mx, r, y, my, c, kord = best
        lead = (ext(batch),) if batch else ()
        M, K, N = ext(r), ext(kord), ext(c)
        x = self.mat(self.reshape(self.permute(x, [mx.index(d) for d in batch + r + kord]), (*lead, M, K)))
        y = self.mat(self.reshape(self.permute(y, [my.index(d) for d in batch + kord + c]), (*lead, K, N)))
        if batch:
            v = self.result("batched_matmul", {"a": x.name, "w": y.name}, {"output_dtype": "i32"}, (*lead, M, N), "i32")
        else:
            h = f"acc{sum(o.kind == 'matmul' for o in self.p.ops)}"
            while h in self.p.tensors:
                h += "_"
            self.emit("matmul", {"lhs": x.name, "rhs": y.name, "dst": h}, {})
            v = self.result("commit", {"src": h}, {"epilogue": [], "output_dtype": "i32"}, (M, N), "i32")
        self.bounded(v.name, K * -16256, K * 16384)
        got = batch + r + c
        v = self.reshape(v, tuple(extents[d] for d in got))
        return self.permute(v, [got.index(d) for d in om])

    def prefix(self, g, f: E, args, om, shape, dtype, init) -> Val:
        """sum over s of select(s <= r, x[.., s, ..], 0): the running sum along r's position."""
        gate = None
        if f.op == "arith.select" and f.args[0].op == "arith.cmpi":
            c, t, e = f.args
            if e.op == "const" and e.value == 0:
                gate, body = _gate(c, False, g.extents), t
            elif t.op == "const" and t.value == 0:
                gate, body = _gate(c, True, g.extents), e
        if gate is None or len(args) != 1:
            raise Decline(f"index-dependent reduction {f} is not a running sum"[:900], ir.op_name(g.op))
        s, r = gate                             # s <= r holds where the operand contributes
        reverse = s in om
        s, r = (r, s) if reverse else (s, r)
        i, (v, m) = next(iter(args.items()))
        form = S.linear_form(body)
        if form is None or form.const or len(form.terms) != 1 or form.terms[0][0][0].op != "arg" or None in m or s not in m or r in m or s in om or r not in om \
                or sorted([r if d == s else d for d in m]) != sorted(om) or g.extents[s] != g.extents[r]:
            raise Decline("a gated sum which is not one running sum along one dimension", ir.op_name(g.op))
        m = [r if d == s else d for d in m]
        if v.const is not None:
            raise Decline("a running sum of a uniform literal", ir.op_name(g.op))
        x, ax = self.permute(v, [m.index(d) for d in om]), om.index(r)
        ((_, ext), w), = form.terms
        x = self._flip(x, ax) if reverse else self.mat(x)
        if _byte_leaf(body) == i and dtype == "i32":
            y = self._prefix(x, ax)
        else:
            y, w0 = self.device("wide_scan", {"src": x.name}, {"axis": ax, "ext": ext}, x.shape, dtype), w
            y = y if w0 == 1 else self.combine([(w0, "s", y, om)], 0, om, g.extents, shape, dtype)
        return self.add_init(self._flip(y, ax) if reverse else y, init)

    def _flip(self, v: Val, ax: int) -> Val:
        n = v.shape[ax]
        return self.result("movement", {"src": self.mat(v).name},
                           {"form": "slice", "offsets": [n - 1 if i == ax else 0 for i in range(len(v.shape))],
                            "sizes": list(v.shape), "strides": [-1 if i == ax else 1 for i in range(len(v.shape))],
                            "output_dtype": v.dtype}, v.shape, v.dtype)

    def bounded(self, name, lo, hi):
        self.exact &= I32[0] <= lo and hi <= I32[1]
        self.range[name] = (max(lo, I32[0]), min(hi, I32[1]))

    def _prefix(self, x: Val, ax: int) -> Val:
        n = x.shape[ax]
        dst = self.temp(x.shape, "i32")
        self.bounded(dst, n * -128, n * 127)
        flat = (prod(x.shape[:ax]), n, prod(x.shape[ax + 1:]))
        # Exact ABI spelling: n-1 zeros in front, then the length-n window ending at every position.
        a, b, c = (self.temp(s, d, "scan") for s, d in ((flat, "i8"), ((flat[0], 2 * n - 1, flat[2]), "i8"), (flat, "i32")))
        rec = lambda op, o, at: {"opcode": op, "operands": o, "attributes": at}
        persist = [
            rec("MOVEMENT", {"src": x.name, "dst": a}, {"form": "reshape", "output_dtype": "i8"}),
            rec("MOVEMENT", {"src": a, "dst": b}, {"form": "pad", "low": [0, n - 1, 0], "high": [0, 0, 0], "mode": "constant",
                                                    "value_code": 0, "output_dtype": "i8"}),
            rec("WINDOW_SUM", {"src": b, "dst": c}, {"mode": "window", "kernel": [n], "stride": [1], "padding": [0],
                                                     "count_include_pad": True, "divisor_override": 1, "layout": "nhwc",
                                                     "readout_scale": 1.0, "output_dtype": "i32"}),
            rec("MOVEMENT", {"src": c, "dst": dst}, {"form": "reshape", "output_dtype": "i32"})]
        self.emit("prefix_sum", {"src": x.name, "dst": dst}, {"axis": ax}, persist=persist)
        return Val(x.shape, "i32", dst)


# The declared result names of multi-result source operations; every other program names results by ordinal.
ATEN_RESULTS = {"aten.convolution_backward.default": ("grad_input", "grad_weight", "grad_bias")}


def result_names(func) -> list[str]:
    n = len(ir.returned(func))
    tags = {getattr(ir.attr(o, "prov.aten"), "data", None) for o in ir.body_ops(func)} - {None}
    if len(tags) == 1:
        names = ATEN_RESULTS.get(tags.pop(), ())
        if len(names) == n:
            return list(names)
    return [f"Y{i}" for i in range(n)]


# ---- helpers ------------------------------------------------------------------------------------
def _order(m, om):
    """Positions of m with the retained dims in result order and the reduced ones where they are."""
    kept = iter([d for d in om if d in m])
    return [m.index(next(kept)) if d in om else i for i, d in enumerate(m)]


def _moves(src, dst, extents) -> bool:
    f = lambda ds: [d for d in ds if extents[d] != 1]
    return f(src) != f(dst)


def _byte_leaf(e: E):
    """Position of the int8 operand e widens exactly, else None."""
    if e.op == "arith.extsi" and e.args[0].op == "arg" and e.args[0].type == "i8":
        return e.args[0].value
    if e.op == "arith.muli":
        for x, y in (e.args, e.args[::-1]):
            if x.op == "const" and x.value == 1:
                return _byte_leaf(y)
    return None


def _rectified(e: E) -> E | None:
    """x when e == max(x, 0) in the signed order of its type, however the comparison is written."""
    zero = lambda x: x.op == "const" and x.value == 0
    if e.op == "arith.maxsi":
        return next((x for x, z in (e.args, e.args[::-1]) if zero(z)), None)
    if e.op != "arith.select" or e.args[0].op != "arith.cmpi":
        return None
    c, yes, no = e.args
    p, (x, z) = c.value, c.args
    if zero(x):
        p, x, z = {"slt": "sgt", "sle": "sge", "sgt": "slt", "sge": "sle"}.get(p), z, x
    below = {"slt": True, "sle": True, "sgt": False, "sge": False}.get(p)
    if below is None or not zero(z):
        return None
    dropped, kept = (yes, no) if below else (no, yes)
    return x if zero(dropped) and kept == x else None


def _rename_args(e: E, to: dict) -> E:
    if e.op == "arg":
        return replace(e, value=to.get(e.value, e.value))
    return replace(e, args=tuple(_rename_args(a, to) for a in e.args)) if e.args else e


def _replace(e: E, old: E, new: E) -> E:
    if e == old:
        return new
    return replace(e, args=tuple(_replace(a, old, new) for a in e.args)) if e.args else e


def _from_byte(e: E, bit: E) -> E:
    """e over the byte 0 or 1 which stores its i1 operand `bit`."""
    byte = replace(bit, type="i8")
    if e == bit:
        return E("arith.trunci", "i1", (byte,))
    if e.op in ("arith.extui", "arith.extsi") and e.args[0] == bit:
        x = byte if e.type == "i8" else E("arith.extsi", e.type, (byte,))
        return x if e.op == "arith.extui" else E("arith.subi", e.type, (E("const", e.type, value=0), x))
    return replace(e, args=tuple(_from_byte(a, bit) for a in e.args)) if e.args else e


def _subexpressions(e: E):
    """Proper non-leaf subexpressions other than bare widenings, outermost first."""
    level, seen = list(e.args), set()
    while level:
        nxt = []
        for x in level:
            if x.args and x not in seen:
                seen.add(x)
                if not (x.op == "arith.extsi" and x.args[0].op == "arg"):
                    yield x
                nxt += x.args
        level = nxt


def _over_args(a) -> bool:
    return a is not None and all(x.op == "arg" for x, _ in a.coefs)


def _byte_range(e: E, positions) -> bool:
    import numpy as np
    grid = np.meshgrid(*[np.arange(-128, 128, dtype=np.int64)] * len(positions), indexing="ij")
    t = S.evaluate(e, dict(zip(positions, grid)), {})
    return int(np.min(t)) >= -128 and int(np.max(t)) <= 127


def _gate(c: E, negate: bool, extents):
    """(p, q) when c (or its negation) means  p <= q  for two loop dimensions, on the whole loop domain."""
    a, b = S.affine(c.args[0]), S.affine(c.args[1])
    if a is None or b is None or not a.exact or not b.exact:
        return None
    d = {}
    for f, k in ((a, 1), (b, -1)):
        for x, w in f.coefs:
            if x.op != "index" or not 0 <= x.value < len(extents) or extents[x.value] is None:
                return None
            d[x.value] = d.get(x.value, 0) + k * w
        if c.value[0] == "u" and f.const + sum(min(0, w * (extents[x.value] - 1)) for x, w in f.coefs) < 0:
            return None                     # an unsigned order agrees with the signed one on nonnegative indices only
    d = {x: w for x, w in d.items() if w}
    if sorted(d.values()) != [-1, 1] or c.value in ("eq", "ne"):
        return None
    k = a.const - b.const
    up = next(x for x, w in d.items() if w == 1)
    dn = next(x for x, w in d.items() if w == -1)
    p = c.value[1:]                         # (up - dn + k) p 0
    if negate:
        p = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}[p]
    # Normalize to  up - dn <= t  or  up - dn >= t.
    if p in ("lt", "le"):
        t, sense = -k - (p == "lt"), "le"
    else:
        t, sense = -k + (p == "gt"), "ge"
    if t:
        return None
    return (up, dn) if sense == "le" else (dn, up)


def match(func, text):
    try:
        b = Builder(func, text)
        return b.run()
    except (NotMine, S.Unsupported):
        return None
