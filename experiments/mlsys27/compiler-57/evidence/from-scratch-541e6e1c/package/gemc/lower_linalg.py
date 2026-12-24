"""Lowering of linalg-on-tensors functions.

Every SSA tensor is a lazy value: an affine access into storage, a constant, or a deferred computation that
writes a dense tensor when asked. Views, slices, permutations and broadcasts only compose accesses, and a
returned value is computed directly into its caller buffer.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from importlib.util import find_spec
from math import prod

import numpy as np

from . import cmdbuf, parse, scalar, signature
from .ctx import Ctx, Tensor
from .errors import Decline, Refusal


@dataclass
class Splat:
    value: object         # storage integer, or a float for floating types
    shape: tuple
    dtype: str


@dataclass
class Undefined:
    shape: tuple
    dtype: str


@dataclass
class Access:
    """element(i) = tensor.flat[offset + sum(i * strides)]"""
    tensor: Tensor
    offset: int
    strides: tuple
    shape: tuple

    @property
    def dtype(self):
        return self.tensor.dtype


@dataclass
class Deferred:
    """A computation: emit(out) writes the dense result. perm-free; realized at most once."""
    shape: tuple
    dtype: str
    emit: object
    done: Tensor | None = field(default=None)
    widened: str | None = None   # name of the argument this value widens elementwise, unchanged in value


def dense_strides(shape):
    s, out = 1, []
    for d in reversed(shape):
        out.append(s)
        s *= d
    return tuple(reversed(out))


def _ttype(t):
    return tuple(t.get_shape()), str(t.element_type)


def _maps(op):
    """Per operand: a list of (constant, {dim: coefficient}) results."""
    from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineConstantExpr, AffineDimExpr

    def linear(e):
        if isinstance(e, AffineConstantExpr):
            return e.value, {}
        if isinstance(e, AffineDimExpr):
            return 0, {e.position: 1}
        if isinstance(e, AffineBinaryOpExpr):
            (ca, ta), (cb, tb) = linear(e.lhs), linear(e.rhs)
            if e.kind is AffineBinaryOpKind.Add:
                t = dict(ta)
                for k, v in tb.items():
                    t[k] = t.get(k, 0) + v
                return ca + cb, t
            if e.kind is AffineBinaryOpKind.Mul and (not ta or not tb):
                c, (k, t) = (ca, (cb, tb)) if not ta else (cb, (ca, ta))
                return c * k, {d: v * c for d, v in t.items()}
        raise Decline(f"no lowering for the indexing expression {e} of {op.name}")
    return [[linear(e) for e in m.data.results] for m in op.indexing_maps.data]


class Lowering:
    def __init__(self, func):
        self.func = func
        self.block = func.body.block
        self.ret = self.block.last_op
        taken = set()

        def name(v, default):  # the source's own SSA name when it has one, else a positional name
            n = v.name_hint if v.name_hint and v.name_hint not in taken else default
            taken.add(n)
            return n
        self.args = [(name(a, f"arg{i}"), *_ttype(a.type)) for i, a in enumerate(self.block.args)]
        self.results = [(name(v, f"out{i}"), *_ttype(v.type)) for i, v in enumerate(self.ret.operands)]
        self.env = {}
        self.contractions = 0
        self.origins = None
        # Beside integer contractions f32 arithmetic is an explicit IEEE host task; the declared quantized model is
        # the meaning of a program whose own subject is arithmetic on floating storage.
        from . import mixed
        self.host_float = mixed.contracts(func)
        # Values that carry data from floating storage: those reached from a floating argument. An f32 tensor computed
        # from integer arguments only is integer data and keeps native IEEE arithmetic.
        self.stored_float = {a for a in self.block.args if getattr(a.type, "element_type", a.type).name in _FLOATS}
        for op in self.block.ops:
            if any(v in self.stored_float for o in op.walk() for v in o.operands):
                self.stored_float.update(r for r in op.results if getattr(r.type, "element_type", r.type).name in _FLOATS)
        self.literals = {}   # tensor name -> numpy array of a dense literal

    def make_ctx(self):
        ctx = Ctx(len(self.args) + len(self.results))
        slots = [Tensor(n, s, d, ctx.k.arg(i)) for i, (n, s, d) in enumerate(self.args + self.results)]
        return ctx, slots[:len(self.args)], slots[len(self.args):]

    def fail(self, op, why=""):
        if self.origins is None:  # one scan of the function, not one for every operation that moves to the host
            self.origins = signature.origins(self.func)
        raise Decline(f"no lowering for [{self.origins}] {signature._op(op, {})}"
                      + (f" ({why})" if why else ""))

    # ---- values -------------------------------------------------------------------------------------------
    def whole(self, t: Tensor):
        return Access(t, 0, dense_strides(t.shape), t.shape)

    def store(self, v, out: Tensor):
        """Write value v into the dense tensor out."""
        if isinstance(v, Deferred) and v.done is None and not self.shared(v):
            v.emit(out)
            return
        if isinstance(v, Splat):
            if out.size:
                from . import movement
                movement.fill(self.ctx, out, self.storage(v))
        elif isinstance(v, (Access, Deferred)):
            a = self.access(v)
            if prod(a.shape):
                from . import movement
                movement.move(self.ctx, out, 0, dense_strides(out.shape), a.tensor, a.offset, a.strides, a.shape)
        else:
            raise Decline("no lowering for a returned undefined tensor")

    def shared(self, v):
        return self.uses.get(id(v), 0) > 1

    def storage(self, v: Splat):
        bits = {"f16": (np.float16, np.int16), "f32": (np.float32, np.int32), "f64": (np.float64, np.int64)}
        if v.dtype in bits:
            real, word = bits[v.dtype]
            return int(np.array(v.value, real).view(word))
        if not v.dtype.startswith("i"):
            raise Decline(f"no lowering for a constant of type {v.dtype}")
        return int(v.value) & 1 if v.dtype == "i1" else int(v.value)  # a stored boolean is the byte 0 or 1

    def access(self, v) -> Access:
        if isinstance(v, Access):
            return v
        if isinstance(v, Deferred):
            if v.done is None:
                t = self.ctx.temp(v.shape, v.dtype)
                v.emit(t)
                v.done = t
            return self.whole(v.done)
        t = self.ctx.temp(v.shape, v.dtype)
        self.store(v, t)
        return self.whole(t)

    def dense(self, v) -> Tensor:
        """A dense tensor holding v (its own storage when it already is dense)."""
        a = self.access(v)
        want = dense_strides(a.shape)
        if all(d == 1 or s == w for d, s, w in zip(a.shape, a.strides, want)):
            return Tensor(a.tensor.name, a.shape, a.dtype, a.tensor.base + a.offset * a.tensor.esize)
        t = self.ctx.temp(a.shape, a.dtype)
        self.store(a, t)
        return t

    def through(self, v, amap, extents):
        """The value seen from the iteration space: element(i) = v[amap(i)]."""
        if isinstance(v, Splat):
            return replace(v, shape=tuple(extents))
        a = self.access(v)
        off, strides = a.offset, [0] * len(extents)
        for (c, t), s, size in zip(amap, a.strides, a.shape):
            lo = c + sum(min(0, k * (extents[d] - 1)) for d, k in t.items())
            hi = c + sum(max(0, k * (extents[d] - 1)) for d, k in t.items())
            if prod(extents) and (lo < 0 or hi >= size):
                raise Decline(f"no lowering for an out-of-bounds access [{lo}, {hi}] of extent {size}")
            off += c * s
            for d, k in t.items():
                strides[d] += k * s
        return Access(a.tensor, off, tuple(strides), tuple(extents))

    def reshape(self, v, shape):
        shape = tuple(shape)
        if isinstance(v, (Splat, Undefined)):
            return replace(v, shape=shape)
        from . import linconv
        lazy = linconv.reshape(self, v, shape)  # a window view stays a view until something needs its storage
        if lazy is not None:
            return lazy
        if isinstance(v, Deferred) and v.done is None and not self.shared(v):
            inner = v.shape
            return Deferred(shape, v.dtype, lambda out: v.emit(replace(out, shape=inner)))
        return self.whole(replace(self.dense(v), shape=shape))

    # ---- driver -------------------------------------------------------------------------------------------
    def run(self):
        ctx = None
        if find_spec(__package__ + ".compose"):
            from . import compose
            try:
                ctx = compose.try_lower(self.func, self.make_ctx)
            except Decline as why:
                raise Refusal(str(why)) from None
        if ctx is not None:
            ctx.k.unroll(1024)  # the instruction audit of a chain reads every operand
            return ctx.k
        self.ctx, args, results = self.make_ctx()
        self.ctx.k.prologue()
        live = self._live()
        for a, t in zip(self.block.args, args):
            self.env[a] = self.whole(t)
        self.uses = {}
        for op in self.block.ops:
            if op in live and op is not self.ret:
                self.visit(op)
                for r in op.results:
                    if r in self.env:
                        n = sum(1 for u in r.uses if u.operation in live)
                        self.uses[id(self.env[r])] = max(self.uses.get(id(self.env[r]), 0), n)
        for v, out in zip(self.ret.operands, results):
            self.store(self.env[v], out)
        self.ctx.k.fence()
        return self.ctx.k

    def _live(self):
        live, todo = {self.ret}, [self.ret]
        while todo:
            op = todo.pop()
            captured = [o for inner in op.walk() for o in inner.operands]
            for v in captured:
                o = v.owner
                if hasattr(o, "operands") and o.parent_block() is self.block and o not in live:
                    live.add(o)
                    todo.append(o)
        return live

    def visit(self, op):
        name = (op.op_name.data if op.name == "builtin.unregistered" else op.name).replace(".", "_")
        if op.results and not self.host_float and str(op.results[0].type).endswith("f32>"):
            live = [v for v in op.operands if str(getattr(v.type, "element_type", "")) == "f32"
                    and not isinstance(self.env.get(v), (Splat, Undefined))]
            known = [v in self.stored_float for v in live]
            if known and all(known):  # arithmetic on several operands from floating storage
                from . import qfloat
                r = qfloat.lower(self, op)
                if r is not None:
                    self.env[op.results[0]] = r
                    return
        f = getattr(self, "op_" + name, None)
        if f is not None:
            r = f(op)
        else:
            from . import named
            r = named.lower(self, op)
            if r is None:
                self.fail(op)
        for res, v in zip(op.results, r if isinstance(r, list) else [r]):
            self.env[res] = v

    # ---- constants and shape operations ---------------------------------------------------------------------
    def op_arith_constant(self, op):
        v = op.value
        ty = op.results[0].type
        if not hasattr(ty, "get_shape"):
            return Splat(v.value.data, (), str(ty))
        shape, dt = _ttype(ty)
        vals = list(v.get_values())
        if len(set(map(repr, vals))) == 1:
            return Splat(vals[0], shape, dt)
        npt = {"i1": np.int8, "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64, "f16": np.float16,
               "f32": np.float32, "f64": np.float64}.get(dt)
        if npt is None:
            self.fail(op)
        a = (np.array(vals, npt) & 1 if dt == "i1" else np.array(vals, npt)).reshape(shape)
        t = self.ctx.literal(a, dt)
        self.literals[t.name] = a
        return self.whole(t)

    def op_tensor_empty(self, op):
        return Undefined(*_ttype(op.results[0].type))

    def op_tensor_splat(self, op):
        v = self.env[op.operands[0]]
        if not isinstance(v, Splat):
            self.fail(op)
        return Splat(v.value, *_ttype(op.results[0].type))

    def op_tensor_from_elements(self, op):
        if len(op.operands) != 1:
            self.fail(op)
        return self.reshape(self.env[op.operands[0]], op.results[0].type.get_shape())

    def op_tensor_extract(self, op):
        idx = [self.env[i] for i in op.operands[1:]]
        if not all(isinstance(i, Splat) for i in idx):
            self.fail(op)
        v = self.env[op.operands[0]]
        if isinstance(v, Splat):
            return Splat(v.value, (), v.dtype)
        if not idx:
            return v
        return self.through(v, [(int(i.value), {}) for i in idx], ())

    def op_tensor_cast(self, op):
        return self.env[op.operands[0]]

    def op_tensor_collapse_shape(self, op):
        return self.reshape(self.env[op.operands[0]], op.results[0].type.get_shape())

    op_tensor_expand_shape = op_tensor_collapse_shape

    @staticmethod
    def _static(op):
        return [tuple(getattr(op, f"static_{k}").get_values()) for k in ("offsets", "sizes", "strides")]

    def op_tensor_extract_slice(self, op):
        if len(op.operands) != 1:
            self.fail(op, "dynamic slice")
        off, size, stride = self._static(op)
        v = self.env[op.operands[0]]
        if isinstance(v, Splat):
            r = replace(v, shape=size)
        else:
            r = self.through(v, [(o, {i: s}) for i, (o, s) in enumerate(zip(off, stride))], size)
        shape = tuple(op.results[0].type.get_shape())
        return r if shape == size else self._drop(r, shape)

    def _drop(self, r, shape):
        """Rank reduction of unit extents."""
        if isinstance(r, Splat):
            return replace(r, shape=shape)
        kept = [(d, s) for d, s in zip(r.shape, r.strides) if d != 1]
        want, out = list(shape), []
        for d in want:
            out.append(kept.pop(0)[1] if d != 1 else 0)
        return Access(r.tensor, r.offset, tuple(out), shape)

    def op_tensor_insert_slice(self, op):
        from . import movement
        if len(op.operands) != 2:
            self.fail(op, "dynamic slice")
        off, size, stride = self._static(op)
        src, dst = self.env[op.operands[0]], self.env[op.operands[1]]
        shape, dt = _ttype(op.results[0].type)
        ds = dense_strides(shape)

        def emit(out):
            if not isinstance(dst, Undefined) and size != shape:
                self.store(dst, out)
                self.ctx.k.fence()
            base = sum(o * s for o, s in zip(off, ds))
            steps = tuple(a * b for a, b in zip(stride, ds))
            if isinstance(src, Splat):
                movement.fill(self.ctx, out, self.storage(src), base, steps, size)
                return
            a = self.access(src)
            strides = a.strides if len(a.shape) == len(size) else self._drop(Access(a.tensor, 0, a.strides, a.shape), size).strides
            movement.move(self.ctx, out, base, steps, a.tensor, a.offset, strides, size)
        return Deferred(shape, dt, emit)

    def op_tensor_concat(self, op):
        from . import movement
        axis = op.dim.value.data
        shape, dt = _ttype(op.results[0].type)
        ds = dense_strides(shape)
        srcs = [self.env[o] for o in op.operands]

        def emit(out):
            at = 0
            for s in srcs:
                if isinstance(s, Splat):
                    movement.fill(self.ctx, out, self.storage(s), at * ds[axis], ds, s.shape)
                elif prod(s.shape):
                    a = self.access(s)
                    movement.move(self.ctx, out, at * ds[axis], ds, a.tensor, a.offset, a.strides, a.shape)
                at += s.shape[axis]
        return Deferred(shape, dt, emit)

    def op_tensor_pad(self, op):
        from . import movement
        low, high = (tuple(getattr(op, f"static_{k}").get_values()) for k in ("low", "high"))
        body = op.regions[0].block.last_op.operands[0]
        val = self.env.get(body)
        if val is None and body.owner.name == "arith.constant":
            val = self.op_arith_constant(body.owner)
        if len(op.operands) != 1 or not isinstance(val, Splat) or min(low + high) < 0:
            self.fail(op)
        src = self.env[op.operands[0]]
        shape, dt = _ttype(op.results[0].type)
        ds = dense_strides(shape)

        def emit(out):
            movement.fill(self.ctx, out, self.storage(Splat(val.value, (), dt)))
            self.ctx.k.fence()
            a = self.access(src)
            movement.move(self.ctx, out, sum(o * s for o, s in zip(low, ds)), ds, a.tensor, a.offset, a.strides, a.shape)
        return Deferred(shape, dt, emit)

    # ---- quantization ---------------------------------------------------------------------------------------
    def _qparams(self, op):
        """(exact scale, zero point, attributes); the scale is the recorded rational, else its f32 rounding."""
        a = {**op.attributes, **op.properties}
        scale, zp = (self.env[o] for o in op.operands[1:3])
        if len(op.operands) != 3 or not isinstance(scale, Splat) or not isinstance(zp, Splat):
            self.fail(op, "live quantization parameters")
        num, den = (a.get(f"prov.quant.scale_{k}") for k in ("numerator", "denominator"))
        if num is not None and den is not None and len(num.data) == len(den.data) == 1:
            exact = Fraction(int(num.data[0].data), int(den.data[0].data))
        else:
            exact = Fraction(float(np.float32(scale.value)))
        return exact, int(zp.value), a

    def op_quant_ext_quantize_per_tensor(self, op):
        scale, zp, a = self._qparams(op)
        src = self.env[op.operands[0]]
        shape, dt = _ttype(op.results[0].type)
        if dt != "i8" or src.dtype != "f32" or isinstance(src, Splat):
            self.fail(op)
        lo, hi = (a[k].value.data for k in ("quant_min", "quant_max"))

        def emit(out):
            from . import quantops
            quantops.quantize(self.ctx, out, self.dense(src), scale, zp, lo, hi)
        return Deferred(shape, dt, emit)

    def op_quant_ext_dequantize_per_tensor(self, op):
        scale, zp, _ = self._qparams(op)
        src = self.env[op.operands[0]]
        shape, dt = _ttype(op.results[0].type)
        if dt != "f32" or src.dtype != "i8" or isinstance(src, Splat):
            self.fail(op)

        def emit(out):
            from . import quantops
            quantops.dequantize(self.ctx, out, self.dense(src), scale, zp)
        return Deferred(shape, dt, emit)

    # ---- structured operations ------------------------------------------------------------------------------
    def op_linalg_fill(self, op):
        v = self.env[op.operands[0]]
        if not isinstance(v, Splat):
            self.fail(op)
        return Splat(v.value, *_ttype(op.results[0].type))

    def op_linalg_transpose(self, op):
        perm = tuple(op.permutation.get_values())
        v = self.env[op.operands[0]]
        shape = tuple(op.results[0].type.get_shape())
        if isinstance(v, Splat):
            return replace(v, shape=shape)
        a = self.access(v)
        return Access(a.tensor, a.offset, tuple(a.strides[p] for p in perm), shape)

    def op_linalg_broadcast(self, op):
        new = set(op.dimensions.get_values())
        v = self.env[op.operands[0]]
        shape = tuple(op.results[0].type.get_shape())
        if isinstance(v, Splat):
            return replace(v, shape=shape)
        a = self.access(v)
        it = iter(a.strides)
        return Access(a.tensor, a.offset, tuple(0 if d in new else next(it) for d in range(len(shape))), shape)

    def op_linalg_reduce(self, op):
        dims = set(op.dimensions.get_values())
        if len(op.operands) != 2:
            self.fail(op)
        rank = len(op.operands[0].type.get_shape())
        ident = [(0, {d: 1}) for d in range(rank)]
        return self.generic(op, [ident, [m for d, m in enumerate(ident) if d not in dims]],
                            ["reduction" if d in dims else "parallel" for d in range(rank)], 1)

    def op_linalg_matmul(self, op):
        maps = _maps(op) if getattr(op, "indexing_maps", None) else [[(0, {0: 1}), (0, {2: 1})],
                                                                    [(0, {2: 1}), (0, {1: 1})], [(0, {0: 1}), (0, {1: 1})]]
        return self.generic(op, maps, ["parallel", "parallel", "reduction"], 2)

    def op_linalg_generic(self, op):
        its = [str(i.data.value if hasattr(i.data, "value") else i.data) for i in op.iterator_types.data]
        return self.generic(op, _maps(op), its, len(op.inputs))

    def generic(self, op, maps, its, nin):
        block = op.regions[0].block
        operands = [self.env[o] for o in op.operands]
        ext = [None] * len(its)
        for v, m in zip(operands, maps):
            for size, (c, t) in zip(v.shape, m):
                if c == 0 and len(t) == 1 and next(iter(t.values())) == 1:
                    d = next(iter(t))
                    ext[d] = size if ext[d] is None else min(ext[d], size)
        if None in ext or len(op.results) != 1:
            self.fail(op, "loop extents or several results")
        shape, dt = _ttype(op.results[0].type)
        moved = self.moved(op, block, operands, maps, its, ext, shape, dt)
        if moved is not None:
            return moved
        syms = []
        for i, (v, a) in enumerate(zip(operands, block.args)):
            ty = str(a.type)
            if ty.startswith("i") and ty != "index":
                w = int(ty[1:])
                syms.append(scalar.constant(int(v.value), w) if isinstance(v, Splat) else scalar.argument(i, w, w == 1))
            else:
                syms.append(None)

        def captured(v):
            x, ty = self.env.get(v), str(v.type)
            if isinstance(x, Splat) and ty == "index":
                return scalar.Index(int(x.value), ())
            return scalar.constant(int(x.value), int(ty[1:])) if isinstance(x, Splat) and ty.startswith("i") else None
        try:
            r, = scalar.evaluate(block, syms, captured)
        except scalar.NotPolynomial as why:
            return self.floating(op, operands, maps, ext, block, shape, dt, nin, str(why))
        views = [None if isinstance(v, (Splat, Undefined)) else (v, m) for v, m in zip(operands, maps)]
        parallel = all(i == "parallel" for i in its)
        if isinstance(r, scalar.Element) and parallel:
            return self.element(op, r, maps[-1], ext, shape)
        if isinstance(r, scalar.Relu) and parallel and {dt, operands[r.arg].dtype} <= {"i8", "i32"}:
            from . import intfn
            v, m = views[r.arg]
            order = self._order(op, maps[-1], ext)
            return Deferred(shape, dt, lambda out: intfn.relu(
                self.ctx, out, self.dense(self._permute(self.through(v, m, ext), order))))
        if isinstance(r, scalar.Prefix):
            return self.prefix(op, r, views, maps, ext, shape, dt)
        if not isinstance(r, scalar.Poly):
            if parallel:  # a comparison or selection: the general one-operand route
                return self.floating(op, operands, maps, ext, block, shape, dt, nin, "scalar body")
            self.fail(op, "scalar body")
        terms, init = r.d, len(operands) - 1
        if any(views[i] is None for m in terms for i in m):
            self.fail(op, "reads an undefined operand")
        if parallel:
            return self.pointwise(op, terms, views, maps[-1], ext, shape, dt)
        # reductions accumulate onto the initial value with coefficient one
        seed = operands[init]
        c = terms.pop((init,), 0)
        if isinstance(seed, Splat):
            c, k0 = 1, terms.pop((), 0)
            if k0 != int(seed.value) % (1 << r.width) and k0 != int(seed.value):
                self.fail(op, "reduction body")
        if c != 1 or any(init in m for m in terms) or () in terms:
            self.fail(op, "reduction body")
        if any(isinstance(seed, t) for t in (Undefined,)):
            self.fail(op, "undefined reduction initializer")
        return self.reduction(op, terms, views, seed, maps[-1], its, ext, shape, dt)

    @staticmethod
    def _order(op, omap, ext):
        """Loop dimension of every result dimension (a permutation of the parallel loops)."""
        dims = [next(iter(t)) if c == 0 and len(t) == 1 and next(iter(t.values())) == 1 else None for c, t in omap]
        if None in dims or len(set(dims)) != len(dims):
            raise Decline(f"no lowering for the result map {omap} of {op.name}")
        return dims

    @staticmethod
    def _permute(v, order):
        if isinstance(v, Splat):
            return replace(v, shape=tuple(v.shape[d] for d in order))
        return Access(v.tensor, v.offset, tuple(v.strides[d] for d in order), tuple(v.shape[d] for d in order))

    def moved(self, op, block, operands, maps, its, ext, shape, dt):
        """A parallel body that only yields an operand element or a constant moves storage bits of any type."""
        out = block.last_op.operands[0]
        if any(i != "parallel" for i in its):
            return None
        if out in block.args:
            v = operands[out.index]
            if isinstance(v, Undefined):
                self.fail(op, "yields an undefined operand")
            return self._permute(self.through(v, maps[out.index], ext), self._order(op, maps[-1], ext))
        c = self.env.get(out)
        if c is None and out.owner.name == "arith.constant":
            c = self.op_arith_constant(out.owner)
        return Splat(c.value, shape, dt) if isinstance(c, Splat) else None

    def element(self, op, r, omap, ext, shape):
        v = self.env[r.tensor]
        order = self._order(op, omap, ext)
        return self._permute(self.through(v, [(i.const, dict(i.dims)) for i in r.indices], ext), order)

    def join_seed(self, terms, views, omap, order, ext, dt):
        """A convolution plus one more view (its bias) and a constant: the bias becomes the accumulator's start."""
        from . import linconv
        one = [m[0] for m, c in terms.items() if len(m) == 1 and c == 1]
        if len(one) != 2 or len(terms) != 2 + (() in terms):
            return None
        for i, j in (one, one[::-1]):
            v, m = views[i]
            if isinstance(v, linconv.Windowed) and v.dtype == dt and m == omap:
                return linconv.absorb(self, v, self._permute(self.through(*views[j], ext), order), terms.get((), 0))
        return None

    def pointwise(self, op, terms, views, omap, ext, shape, dt):
        order = self._order(op, omap, ext)

        def seen(i):
            v, m = views[i]
            return self._permute(self.through(v, m, ext), order)
        if not terms or set(terms) == {()}:
            return Splat(terms.get((), 0), shape, dt)
        joined = self.join_seed(terms, views, omap, order, ext, dt)
        if joined is not None:
            return joined
        if all(len(m) <= 1 for m in terms):
            args = [(c, m[0]) for m, c in terms.items() if m]
            if args == [(1, args[0][1])] and () not in terms and views[args[0][1]][0].dtype == dt:
                return seen(args[0][1])
            const = terms.get((), 0)

            def emit(out):
                from . import words
                ops = [(c, self.bytes01(self.dense(seen(i)))) for c, i in args]
                words.linear_combination(self.ctx, out, ops, const)
            whole = views[args[0][1]][0]
            same = len(args) == 1 and args[0][0] == 1 and not const and isinstance(whole, Access) \
                and seen(args[0][1]) == self.whole(whole.tensor)
            return Deferred(shape, dt, emit, widened=whole.tensor.name if same else None)

        def emit(out):
            from . import named, words
            parts = []
            for m, c in terms.items():
                if len(m) == 2:  # elementwise product of two runtime operands, exact modulo the result width
                    t = self.ctx.temp(shape, dt)
                    named.product(self.ctx, t, *(self.bytes01(self.dense(seen(i))) for i in m))
                    parts.append((c, t))
                elif m:
                    parts.append((c, self.bytes01(self.dense(seen(m[0])))))
            words.linear_combination(self.ctx, out, parts, terms.get((), 0))
        if dt not in ("i8", "i32"):
            self.fail(op, "elementwise product")
        return Deferred(shape, dt, emit)

    @staticmethod
    def bytes01(t):
        """A stored boolean is the byte 0 or 1."""
        return replace(t, dtype="i8") if t.dtype == "i1" else t

    def reduction(self, op, terms, views, seed, omap, its, ext, shape, dt):
        from . import words
        order = self._order(op, omap, ext)
        reduced = [d for d, i in enumerate(its) if i == "reduction"]
        zero = isinstance(seed, Splat) and int(seed.value) == 0
        if len(terms) == 1 and len(next(iter(terms))) == 2:
            (i, j), coef = next(iter(terms.items()))
            return self.contraction(op, i, j, coef, views, seed, zero, order, reduced, ext, shape, dt)
        if all(len(m) == 1 for m in terms):
            # keep the loop order when the kept loops already appear in result order: no permutation is needed
            loops = list(range(len(ext))) if order == sorted(order) else order + reduced

            def emit(out):
                parts = []
                for (i,), c in terms.items():
                    v, m = views[i]
                    src = self.dense(self._permute(self.through(v, m, ext), loops))
                    t = out if len(terms) == 1 and c == 1 and zero else self.ctx.temp(shape, dt)
                    words.reduce_sum(self.ctx, t, src, [loops.index(d) for d in reduced])
                    parts.append((c, t))
                if parts[0][1] is not out:
                    if not zero and not isinstance(seed, Splat):
                        parts.append((1, self.dense(seed)))
                    words.linear_combination(self.ctx, out, parts, int(seed.value) if isinstance(seed, Splat) else 0)
            return Deferred(shape, dt, emit)
        self.fail(op, "reduction body")

    def contraction(self, op, i, j, coef, views, seed, zero, order, reduced, ext, shape, dt):
        """[batch, M, N] = seed + coef * A[batch, M, K] @ B[batch, K, N], axes derived from the maps."""
        self.contractions += 1
        from . import linconv
        direct = linconv.lower(self, views, i, j, coef, seed, zero, order, reduced, ext, shape, dt)
        if direct is not None:
            return direct
        from . import words
        a, b = (self.through(*views[x], ext) for x in (i, j))
        uses = [(a.strides[d] != 0, b.strides[d] != 0) for d in range(len(ext))]
        batch = [d for d in order if ext[d] > 1 and uses[d] == (True, True)]
        n = [d for d in order if d not in batch and uses[d][1] and ext[d] > 1]
        m = [d for d in order if d not in batch and d not in n]
        axes = batch + m + n
        B, M, N, K = (prod(ext[d] for d in g) for g in (batch, m, n, reduced))
        perm = [axes.index(d) for d in order]          # result dims in canonical order
        canon = tuple(ext[d] for d in axes)
        direct = axes == order or all(ext[d] == 1 for d in order if axes.index(d) != order.index(d))

        def pick(acc, dims):
            keep = Access(acc.tensor, acc.offset, tuple(acc.strides[d] for d in dims), tuple(ext[d] for d in dims))
            return self.dense(keep)

        def emit(out):
            A = replace(pick(a, batch + m + reduced), shape=(B, M, K))
            W = replace(pick(b, batch + reduced + n), shape=(B, K, N))
            t = replace(out, shape=(B, M, N)) if direct else self.ctx.temp((B, M, N), dt)
            s = None
            if not zero:
                s = self.dense(self._permute(self.through(seed, [(0, {d: 1}) for d in order], ext), axes))
            if B == 1:
                s = s and replace(s, shape=(M, N))
                words.matmul(self.ctx, replace(t, shape=(M, N)), [(replace(A, shape=(M, K)), replace(W, shape=(K, N)))],
                             s, coef)
            elif zero and coef == 1:
                words.batch_matmul(self.ctx, t, A, W)
            else:
                p = self.ctx.temp((B, M, N), dt)
                words.batch_matmul(self.ctx, p, A, W)
                words.linear_combination(self.ctx, t, [(coef, p)] + ([(1, replace(s, shape=t.shape))] if s else []))
            if not direct:
                whole = self.whole(replace(t, shape=canon))
                self.store(self._permute(whole, perm), out)
        return Deferred(shape, dt, emit)

    def prefix(self, op, r, views, maps, ext, shape, dt):
        """result[.. o ..] = sum over i <= o of x[.. i ..]: a running sum along the masked loop."""
        from . import words
        arg = scalar._bare(r.value)
        order = self._order(op, maps[-1], ext)
        if r.seed.terms or arg is None or views[arg] is None or r.outer not in order or ext[r.inner] != ext[r.outer] \
                or [d for d in range(len(ext)) if d not in order] != [r.inner]:
            self.fail(op, "masked reduction")
        a = self.through(*views[arg], ext)
        if a.strides[r.outer] and ext[r.outer] > 1:
            self.fail(op, "masked operand varies along the outer index")
        src = Access(a.tensor, a.offset, tuple(a.strides[r.inner if d == r.outer else d] for d in order), shape)
        return Deferred(shape, dt, lambda out: words.prefix_sum(self.ctx, out, self.dense(src), order.index(r.outer)))

    def floating(self, op, operands, maps, ext, block, shape, dt, nin, why):
        from . import scalarfn
        if len(maps[-1]) != len(ext):
            self.fail(op, why)  # a reduction whose body is not an integer sum
        inner = set(block.args) | {v for o in block.walk() for v in (
            *o.results, *(a for g in o.regions for b in g.blocks for a in b.args))}
        if any(v not in inner for o in block.walk() for v in o.operands):
            self.fail(op, "reads a runtime value from outside its body")
        order = self._order(op, maps[-1], ext)
        live = [i for i, v in enumerate(operands[:nin]) if not isinstance(v, (Splat, Undefined))]
        if dt.startswith("i") and len(live) == 1 and operands[live[0]].dtype.startswith("i"):
            from . import intfn
            i, = live
            lits = {j: v.value for j, v in enumerate(operands[:nin]) if j != i}
            return Deferred(shape, dt, lambda out: intfn.lower_body(
                self.ctx, out, self.dense(self._permute(self.through(operands[i], maps[i], ext), order)), block, i, lits))
        columns = {}
        if len(live) > 1:  # one literal per last result index: a scale vector, not a second live operand
            for j in list(live):
                v = operands[j]
                if isinstance(v, Access) and v.tensor.name in self.literals and v == self.whole(v.tensor) \
                        and maps[j] == [(0, {order[-1]: 1})]:
                    columns[j] = self.literals[v.tensor.name].tolist()
                    live.remove(j)
        if dt != "f32" or len(live) != 1 or any("i1" == v.dtype for v in operands[:nin]):
            self.fail(op, why)
        i = live[0]
        lits = {j: v.value for j, v in enumerate(operands[:nin]) if j != i and j not in columns}

        def emit(out):
            src = self.dense(self._permute(self.through(operands[i], maps[i], ext), order))
            if columns:
                from . import quantops
                quantops.lower_readout(self.ctx, out, src, block, i, lits, columns=columns)
            elif src.dtype in ("i8", "i32"):
                scalarfn.lower(self.ctx, out, src, scalarfn.from_body(block, i, lits, extents=ext, order=order))
            elif self.host_float:
                self.fail(op, "f32 arithmetic beside integer contractions is host work")
            elif op.operands[i] not in self.stored_float:
                scalarfn.lower_native(self.ctx, out, src, scalarfn.from_body(block, i, lits, extents=ext, order=order))
            else:
                scalarfn.lower_quantized(self.ctx, out, src, scalarfn.from_body(block, i, lits, extents=ext, order=order))
        return Deferred(shape, dt, emit)


_FLOATS = ("f16", "bf16", "f32", "f64")


def _sink_constants(func):
    """Give each scalar body its own copy of the scalar constants it takes from outside, the one form every body
    evaluator reads. The outer definitions stay, so source operation indices do not change."""
    for op in func.body.block.ops:
        for region in op.regions:
            if len(region.blocks) != 1:
                continue
            inner = {o for o in region.walk()}
            copies = {}
            for o in inner:
                for i, v in enumerate(o.operands):
                    d = v.owner
                    if getattr(d, "name", None) != "arith.constant" or d in inner or hasattr(v.type, "get_shape"):
                        continue
                    if v not in copies:
                        copies[v] = d.clone()
                        region.block.insert_op_before(copies[v], region.block.first_op)
                    o.operands[i] = copies[v].results[0]


def lower(raw):
    """Returns (kernel, command buffer)."""
    module = parse.parse_linalg(raw.decode("utf-8"))
    funcs = [o for o in module.walk() if o.name == "func.func"]
    if len(funcs) != 1 or len(funcs[0].body.blocks) != 1:
        raise Decline(f"no lowering for a module of {len(funcs)} functions")
    _sink_constants(funcs[0])
    low = Lowering(funcs[0])
    from . import arena, mixed
    if mixed.prefers(funcs[0]):
        try:
            return mixed.lower(funcs[0], raw)
        except Refusal:
            raise
        except Decline:
            pass  # the all-mesh route below may still take it
    try:
        try:
            kernel = low.run()
            kernel.unroll()
            arena.plan(kernel, insert=False)
        except Refusal:
            raise
        except Decline as why:  # a program with float islands beside device contractions
            try:
                return mixed.lower(funcs[0], raw)
            except Decline as second:
                raise Decline(f"{why} [as a mixed program: {str(second)[:300]}]") from None
    except ModuleNotFoundError as e:
        raise Decline(f"no lowering for [{signature.origins(funcs[0])}] ({e}) {signature.function_signature(funcs[0])}") from None
    if not low.args:
        # Without inputs there is no source-bound pointer to give a whole-program task; a constant result is
        # exactly the documented FILL command.
        fills = [low.env[v] for v in low.ret.operands]
        if all(isinstance(v, Splat) for v in fills):
            commands = [cmdbuf.command("FILL", {"dst": n}, {"value_code": low.storage(v), "output_dtype": d})
                        for v, (n, _, d) in zip(fills, low.results)]
            cb = cmdbuf.interface_buffer(commands, {n: ((s, d), "output") for n, s, d in low.results},
                                         [r[0] for r in low.results])
            cb["operand_naming"] = "positional"
            return kernel, cb
    if len(low.args) == len(low.results) == 1 and low.args[0][2] == "i1":
        # Command buffers have no boolean format: a stored boolean is the byte 0 or 1, and widening it is the
        # documented identity MOVEMENT.
        v = low.env[low.ret.operands[0]]
        if isinstance(v, Deferred) and v.widened == low.args[0][0]:
            (src, shape, _), (dst, _, dt) = low.args[0], low.results[0]
            cb = cmdbuf.interface_buffer(
                [cmdbuf.command("MOVEMENT", {"src": src, "dst": dst}, {"form": "identity", "output_dtype": dt})],
                {src: ((shape, "i8"), "input"), dst: ((shape, dt), "output")}, [dst])
            cb["operand_naming"] = "positional"
            return kernel, cb
    return kernel, cmdbuf.whole_program_buffer(raw, funcs[0], low.args, low.results, kernel)
