"""Typed linalg-on-tensors operations -> scalar host LLVM operations (declared host tasks only).

Values live in dense buffers seen through strided views; splats, transposes and reshapes cost nothing.
The scalar bodies keep every source operation, width and rounding in order.
"""
from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import AffineMapAttr, DenseIntOrFPElementsAttr, FloatAttr, IntegerAttr
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineConstantExpr, AffineDimExpr

from . import hostmath
from .linalg import ir
from .program import Decline, prod, row_major

_FM = "<{fastmathFlags = #llvm.fastmath<none>}>"
_OF = "<{overflowFlags = #llvm.overflow<none>}>"
_BIN = {"arith.addi": ("add", _OF), "arith.subi": ("sub", _OF), "arith.muli": ("mul", _OF), "arith.shli": ("shl", _OF),
        "arith.shrui": ("lshr", ""), "arith.shrsi": ("ashr", ""), "arith.andi": ("and", ""), "arith.ori": ("or", ""),
        "arith.xori": ("xor", ""), "arith.divsi": ("sdiv", ""), "arith.divui": ("udiv", ""), "arith.remsi": ("srem", ""),
        "arith.remui": ("urem", ""), "arith.addf": ("fadd", _FM), "arith.subf": ("fsub", _FM), "arith.mulf": ("fmul", _FM),
        "arith.divf": ("fdiv", _FM), "arith.maxsi": ("intr.smax", ""), "arith.minsi": ("intr.smin", ""),
        "arith.maxui": ("intr.umax", ""), "arith.minui": ("intr.umin", ""), "arith.maximumf": ("intr.maximum", _FM),
        "arith.minimumf": ("intr.minimum", _FM), "arith.maxnumf": ("intr.maxnum", _FM), "arith.minnumf": ("intr.minnum", _FM),
        "math.copysign": ("intr.copysign", _FM)}
_UN = {"math.sqrt": "intr.sqrt", "math.absf": "intr.fabs", "math.roundeven": "intr.roundeven", "math.floor": "intr.floor",
       "math.ceil": "intr.ceil", "math.trunc": "intr.trunc", "arith.negf": "fneg"}
_CAST = {"arith.extsi": "sext", "arith.extui": "zext", "arith.trunci": "trunc", "arith.sitofp": "sitofp",
         "arith.uitofp": "uitofp", "arith.fptosi": "fptosi", "arith.fptoui": "fptoui", "arith.extf": "fpext",
         "arith.truncf": "fptrunc", "arith.bitcast": "bitcast", "arith.index_cast": None, "arith.index_castui": None}
SCALAR_OPS = {*hostmath.FUNCTIONS, *_BIN, *_UN, *_CAST, "math.fma", "arith.cmpi", "arith.cmpf", "arith.select", "arith.constant",
              "linalg.index", "tensor.extract", "scf.for", "scf.if"}


def _named_elementwise():
    """Named structured operations whose region is a scalar body over identically indexed operands."""
    return {"linalg." + n for n in ("add", "sub", "mul", "div", "max", "min", "exp", "log", "abs", "ceil", "floor", "negf",
                                    "sqrt", "rsqrt", "square", "tanh", "erf", "reciprocal", "div_unsigned", "select")}


TENSOR_OPS = {"arith.constant", "tensor.empty", "tensor.splat", "linalg.fill", "linalg.generic", "linalg.reduce",
              "linalg.transpose", "tensor.expand_shape", "tensor.collapse_shape", "quant_ext.quantize_per_tensor",
              "quant_ext.dequantize_per_tensor", "tensor.extract_slice", "tensor.insert_slice", "tensor.concat",
              "tensor.pad", "tensor.cast", "linalg.broadcast", "linalg.copy", "linalg.map", *_named_elementwise()}


def ty(t) -> str:
    s = ir.dtype(t)
    return "i64" if s == "index" else s


@dataclass
class View:
    buf: object          # devir.Buf
    dtype: str
    shape: tuple
    strides: tuple       # elements
    offset: int = 0

    @property
    def dense(self) -> bool:
        return self.offset == 0 and list(self.strides) == row_major(self.shape)


@dataclass
class Splat:
    value: object        # IntegerAttr / FloatAttr
    dtype: str
    shape: tuple


def supported(op) -> str | None:
    """None when this module can compute `op`, else the name of the first unsupported operation."""
    n = ir.op_name(op)
    if n not in TENSOR_OPS:
        return n
    for r in op.regions:
        for o in r.walk():
            if ir.op_name(o) not in SCALAR_OPS and ir.op_name(o) not in ("linalg.yield", "scf.yield", "tensor.yield"):
                return ir.op_name(o)
    return None


class Host:
    """Emits one operation at a time through the module emitter `e`; `env` maps tensor SSA values to storage."""

    def __init__(self, e, env):
        self.e, self.env = e, env

    # ---- primitives ----------------------------------------------------------------------------
    def g(self, name, args, types, res, props="") -> str:
        r = self.e.new()
        if props == _OF:      # custom syntax: the readers disagree on the generic overflow attribute
            self.e.op(f"{r} = llvm.{name} {args[0]}, {args[1]} : {types[0]}")
            return r
        self.e.op(f'{r} = "llvm.{name}"({", ".join(args)}) {props}{" " if props else ""}: ({", ".join(types)}) -> {res}')
        return r

    def const(self, attr) -> str:
        t = ty(attr.type)
        if isinstance(attr, FloatAttr):
            text = "0x" + attr.type.pack([attr.value.data])[::-1].hex().upper()
        else:
            v = attr.value.data
            w = int(t[1:])
            text = str(v if w == 1 or v < 1 << (w - 1) else v - (1 << w))
            if w == 1:
                text = "true" if v else "false"
        if t == "i1":
            return self.e.hoisted(("k", t, text), lambda r: f'{r} = "llvm.mlir.constant"() <{{value = {text}}}> : () -> i1')
        return self.e.hoisted(("k", t, text), lambda r: f'{r} = "llvm.mlir.constant"() <{{value = {text} : {t}}}> : () -> {t}')

    def index(self, v: int) -> str:
        return self.e.const(v)

    def add(self, a, b):
        return self.g("add", [a, b], ["i64", "i64"], "i64", _OF)

    def mul(self, a, c: int):
        return a if c == 1 else self.g("mul", [a, self.index(c)], ["i64", "i64"], "i64", _OF)

    def loop(self, lo: str, hi: str, step: str, inits, types, body, may_skip=False):
        """for iv = lo; iv < hi; iv += step carrying `inits`; body(iv, values) -> next values."""
        e = self.e
        e.nblock += 1
        n = e.nblock
        head, done = f"^bb{n}", f"^bb{n}_done"
        out = [e.new() for _ in inits]
        sig = lambda names: ", ".join(f"{a}: {t}" for a, t in zip(names, types))
        pack = lambda vs, ts: f"({', '.join(vs)} : {', '.join(ts)})" if vs else ""
        if may_skip:
            c = self.g("icmp", [lo, hi], ["i64", "i64"], "i1", "<{predicate = 2 : i64}>")
            e.op(f"llvm.cond_br {c}, {head}{pack([lo, *inits], ['i64', *types])}, {done}{pack(inits, types)}")
        else:
            e.op(f"llvm.br {head}{pack([lo, *inits], ['i64', *types])}")
        iv, vals = e.new(), [e.new() for _ in inits]
        e.lines.append(f"  {head}({iv}: i64{', ' if inits else ''}{sig(vals)}):")
        e.scopes.append({})
        nxt_vals = body(iv, vals) or []
        nxt = self.add(iv, step)
        c = self.g("icmp", [nxt, hi], ["i64", "i64"], "i1", "<{predicate = 2 : i64}>")
        e.op(f"llvm.cond_br {c}, {head}{pack([nxt, *nxt_vals], ['i64', *types])}, {done}{pack(nxt_vals, types)}")
        e.scopes.pop()
        e.lines.append(f"  {done}({sig(out)}):" if inits else f"  {done}:")
        return out

    def nest(self, extents, body):
        ivs = []

        def go(d):
            if d == len(extents):
                body(ivs)
            elif extents[d] == 1:
                ivs.append(self.index(0))
                go(d + 1)
                ivs.pop()
            else:
                def step(iv, _):
                    ivs.append(iv)
                    go(d + 1)
                    ivs.pop()
                self.loop(self.index(0), self.index(extents[d]), self.index(1), [], [], step)
        go(0)

    # ---- memory --------------------------------------------------------------------------------
    def ptr(self, v: View, idx) -> str:
        e, off = self.e, None
        for i, s, d in zip(idx, v.strides, v.shape):
            if d == 1 or s == 0:
                continue
            t = self.mul(i, s)
            off = t if off is None else self.add(off, t)
        if v.offset:
            off = self.index(v.offset) if off is None else self.add(off, self.index(v.offset))
        base = self.base(v.buf)
        if off is None:
            return base
        r = e.new()
        e.op(f"{r} = llvm.getelementptr {base}[{off}] : (!llvm.ptr, i64) -> !llvm.ptr, {v.dtype}")
        return r

    def base(self, b) -> str:
        if b.kind == "arg":
            return f"%arg{[a.name for a in self.e.k.args].index(b.name)}"
        return self.e.hoisted(("g", b.name), lambda r: f"{r} = llvm.mlir.addressof @{b.name} : !llvm.ptr")

    def load(self, v, idx) -> str:
        if isinstance(v, Splat):
            return self.const(v.value)
        p, r = self.ptr(v, idx), self.e.new()
        self.e.op(f"{r} = llvm.load {p} : !llvm.ptr -> {v.dtype}")
        return r

    def store(self, x, v: View, idx):
        self.e.op(f"llvm.store {x}, {self.ptr(v, idx)} : {v.dtype}, !llvm.ptr")

    # ---- scalar bodies -------------------------------------------------------------------------
    def body(self, block, env: dict, ivs) -> list[str]:
        """Emit a region block; returns the yielded scalars."""
        for op in block.ops:
            n = ir.op_name(op)
            a = [env[x] if x in env else self._captured(x) for x in op.operands]
            t = [ty(x.type) for x in op.operands]
            r = ty(op.results[0].type) if op.results else None
            if n in ("linalg.yield", "scf.yield", "tensor.yield"):
                return a
            if n == "arith.constant":
                env[op.results[0]] = self.const(ir.attr(op, "value"))
            elif n in _BIN:
                name, props = _BIN[n]
                env[op.results[0]] = self.g(name, a, t, r, props)
            elif n in _UN:
                env[op.results[0]] = self.g(_UN[n], a, t, r, _FM)
            elif n in hostmath.FUNCTIONS:
                if r not in ("f32", "f64"):
                    raise Decline(f"{n} on {r}", n)
                env[op.results[0]] = hostmath.emit(self, n, a, r)
            elif n == "math.fma":
                env[op.results[0]] = self.g("intr.fma", a, t, r, _FM)
            elif n in _CAST:
                name = _CAST[n]
                if name is None:
                    w0, w1 = int(t[0][1:]), int(r[1:])
                    name = "trunc" if w1 < w0 else ("sext" if n == "arith.index_cast" else "zext")
                    if w0 == w1:
                        env[op.results[0]] = a[0]
                        continue
                env[op.results[0]] = a[0] if name == "bitcast" and t[0] == r else self.g(name, a, t, r)
            elif n in ("arith.cmpi", "arith.cmpf"):
                p = ir.attr(op, "predicate").value.data
                extra = "" if n == "arith.cmpi" else ", fastmathFlags = #llvm.fastmath<none>"
                env[op.results[0]] = self.g("icmp" if n == "arith.cmpi" else "fcmp", a, t, "i1", f"<{{predicate = {p} : i64{extra}}}>")
            elif n == "arith.select":
                env[op.results[0]] = self.g("select", a, t, r, _FM)
            elif n == "linalg.index":
                env[op.results[0]] = ivs[ir.attr(op, "dim").value.data]
            elif n == "tensor.extract":
                env[op.results[0]] = self.load(self.env[op.operands[0]], a[1:])
            elif n == "scf.for":
                inner = op.regions[0].block

                def step(iv, vals, inner=inner):
                    env[inner.args[0]] = iv
                    env.update(zip(inner.args[1:], vals))
                    return self.body(inner, env, ivs)
                env.update(zip(op.results, self.loop(a[0], a[1], a[2], a[3:], t[3:], step, may_skip=True)))
            elif n == "scf.if":
                self.branch(op, a[0], env, ivs)
            else:
                raise Decline(f"no scalar host form for {n}", n)
        return []

    def _captured(self, x):
        """A scalar constant defined outside the body, or None for a tensor operand (read by its own operation)."""
        v = self.env.get(x)
        return self.const(v) if isinstance(v, (IntegerAttr, FloatAttr)) else None

    def branch(self, op, cond, env, ivs):
        e = self.e
        e.nblock += 1
        n, types = e.nblock, [ty(x.type) for x in op.results]
        els = op.regions[1].blocks if len(op.regions) > 1 else []
        e.op(f"llvm.cond_br {cond}, ^bb{n}_then, ^bb{n}_{'else' if els else 'done'}")
        for label, blocks in (("then", op.regions[0].blocks), ("else", els)):
            if not blocks:
                continue
            e.lines.append(f"  ^bb{n}_{label}:")
            e.scopes.append({})
            vals = self.body(blocks[0], env, ivs)
            e.op(f"llvm.br ^bb{n}_done" + (f"({', '.join(vals)} : {', '.join(types)})" if vals else ""))
            e.scopes.pop()
        out = [e.new() for _ in types]
        e.lines.append(f"  ^bb{n}_done" + (f"({', '.join(f'{a}: {t}' for a, t in zip(out, types))}):" if out else ":"))
        env.update(zip(op.results, out))

    def affine(self, x, ivs):
        if isinstance(x, AffineDimExpr):
            return ivs[x.position]
        if isinstance(x, AffineConstantExpr):
            return self.index(x.value)
        assert isinstance(x, AffineBinaryOpExpr)
        a, b = self.affine(x.lhs, ivs), self.affine(x.rhs, ivs)
        name = {AffineBinaryOpKind.Add: "add", AffineBinaryOpKind.Mul: "mul", AffineBinaryOpKind.Mod: "urem",
                AffineBinaryOpKind.FloorDiv: "udiv"}.get(x.kind)
        if name is None:
            raise Decline(f"affine expression {x} has no host form", "linalg.generic")
        return self.g(name, [a, b], ["i64", "i64"], "i64", _OF if name in ("add", "mul") else "")

    # ---- tensor operations ---------------------------------------------------------------------
    def generic(self, op, outs: list[View]):
        nin = len(op.operands) - len(op.results)
        srcs = [self.env.get(x) for x in op.operands]
        maps = [m.data for m in ir.attr(op, "indexing_maps").data]
        kinds = [k.data.value for k in ir.attr(op, "iterator_types").data]
        extents = [None] * len(kinds)
        for m, x in zip(maps, op.operands):
            for e, d in zip(m.results, ir.shape(x.type)):
                if isinstance(e, AffineDimExpr):
                    extents[e.position] = d
        if None in extents:
            raise Decline("loop extent is not given by an operand dimension", "linalg.generic")
        block = op.regions[0].block
        self._copy_inits(srcs[nin:], outs, [block.args[nin + i].uses for i in range(len(outs))])

        def inner(ivs):
            env = {}
            for i, (m, b) in enumerate(zip(maps, block.args)):
                if b.uses:
                    v = srcs[i] if i < nin else outs[i - nin]
                    env[b] = self.load(v, [self.affine(e, ivs) for e in m.results])
            for y, v, m in zip(self.body(block, env, ivs), outs, maps[nin:]):
                self.store(y, v, [self.affine(e, ivs) for e in m.results])
        self.nest(extents, inner)

    def _copy_inits(self, inits, outs, used):
        for v, o, u in zip(inits, outs, used):
            if not u:
                continue
            if v is None:
                raise Decline("reads an uninitialized destination", "linalg.generic")
            if v is not o:
                self.nest(o.shape, lambda ivs: self.store(self.load(v, ivs), o, ivs))

    def copy(self, src, dst: View):
        """Every element of dst from the identically indexed element of a view or splat."""
        if src is None:
            raise Decline("reads an uninitialized tensor", "tensor.empty")
        self.nest(dst.shape, lambda ivs: self.store(self.load(src, ivs), dst, ivs))

    def elementwise(self, op, outs, nin):
        """linalg.map (inputs only in the body) and named elementwise operations (destination last)."""
        block = op.regions[0].block
        srcs = [self.env[x] for x in op.operands]

        def inner(ivs):
            env = {b: self.load(outs[i - nin] if i >= nin else srcs[i], ivs) for i, b in enumerate(block.args) if b.uses}
            for y, o in zip(self.body(block, env, ivs), outs):
                self.store(y, o, ivs)
        self._copy_inits(srcs[nin:], outs, [len(block.args) > nin and bool(block.args[nin].uses)])
        self.nest(outs[0].shape, inner)

    def place(self, op, out):
        """insert_slice, concat and pad: whole pieces copied into a dense destination."""
        n, srcs = ir.op_name(op), [self.env[x] for x in op.operands]
        sub = lambda offs, shape, strides=None: View(out.buf, out.dtype, tuple(shape), tuple(
            s * t for s, t in zip(out.strides, strides or [1] * len(shape))), out.offset + sum(o * s for o, s in zip(offs, out.strides)))
        if n == "tensor.insert_slice":
            offs, sizes, strides = slice_geometry(op)
            if srcs[1] is not None:
                self.copy(srcs[1], out)
            full = sub(offs, sizes, strides)
            self.copy(srcs[0], drop_units(full, ir.shape(op.operands[0].type)))
        elif n == "tensor.concat":
            d, at = ir.attr(op, "dim").value.data, 0
            for x, v in zip(op.operands, srcs):
                sh = ir.shape(x.type)
                self.copy(v, sub([at if i == d else 0 for i in range(len(sh))], sh))
                at += sh[d]
        else:
            low = [int(v) for v in ir.attr(op, "static_low").get_values()]
            block, sh = op.regions[0].block, ir.shape(op.operands[0].type)
            if len(op.operands) != 1 or min(low) < 0 or any(l + a > b for l, a, b in zip(low, sh, out.shape)):
                raise Decline("dynamic or negative padding", n)
            self.nest(out.shape, lambda ivs: self.store(self.body(block, dict(zip(block.args, ivs)), ivs)[0], out, ivs))
            self.copy(srcs[0], sub(low, sh))

    def reduce(self, op, outs):
        dims = list(ir.attr(op, "dimensions").get_values())
        half = len(op.operands) // 2
        srcs = [self.env[x] for x in op.operands]
        shape = ir.shape(op.operands[0].type)
        block = op.regions[0].block
        self._copy_inits(srcs[half:], outs, [True] * half)

        def inner(ivs):
            keep = [v for d, v in enumerate(ivs) if d not in dims]
            env = {b: self.load(s, ivs) for b, s in zip(block.args, srcs[:half])}
            env.update({b: self.load(o, keep) for b, o in zip(block.args[half:], outs)})
            for y, o in zip(self.body(block, env, ivs), outs):
                self.store(y, o, keep)
        self.nest(shape, inner)

    def _qparams(self, op):
        s, z = self.env[op.operands[1]], self.env[op.operands[2]]
        if not (isinstance(s, Splat) and isinstance(z, Splat)):
            raise Decline("quantization parameters are not constant", ir.op_name(op))
        return float(s.value.value.data), int(z.value.value.data)

    def quantize(self, op, out):
        """clamp(roundeven(x * f32(1/scale)) + zp); NaN stores zero, infinities saturate."""
        from xdsl.dialects.builtin import Float32Type, IntegerType
        scale, zp = self._qparams(op)
        src = self.env[op.operands[0]]
        if src.dtype != "f32" or out.dtype != "i8":
            raise Decline(f"quantize {src.dtype} to {out.dtype} on the host", ir.op_name(op))
        lo, hi = (ir.attr(op, k).value.data for k in ("quant_min", "quant_max"))
        inv, i32 = self.const(FloatAttr(1.0 / scale, Float32Type())), IntegerType(32)
        k = lambda v: self.const(IntegerAttr(v, i32))

        def inner(ivs):
            p = self.g("fmul", [self.load(src, ivs), inv], ["f32", "f32"], "f32", _FM)
            q = self.g("intr.roundeven", [p], ["f32"], "f32", _FM)
            for name, b in (("intr.maxnum", lo - zp), ("intr.minnum", hi - zp)):
                q = self.g(name, [q, self.const(FloatAttr(float(b), Float32Type()))], ["f32", "f32"], "f32", _FM)
            real = self.g("fcmp", [p, p], ["f32", "f32"], "i1", "<{predicate = 7 : i64, fastmathFlags = #llvm.fastmath<none>}>")
            q = self.g("select", [real, self.g("fptosi", [q], ["f32"], "i32"), k(0)], ["i1", "i32", "i32"], "i32", _FM)
            if zp:
                q = self.g("add", [q, k(zp)], ["i32", "i32"], "i32", _OF)
            self.store(self.g("trunc", [q], ["i32"], "i8"), out, ivs)
        self.nest(out.shape, inner)

    def dequantize(self, op, out):
        from xdsl.dialects.builtin import Float32Type, IntegerType
        scale, zp = self._qparams(op)
        src = self.env[op.operands[0]]
        if src.dtype != "i8" or out.dtype != "f32":
            raise Decline(f"dequantize {src.dtype} to {out.dtype} on the host", ir.op_name(op))
        s = self.const(FloatAttr(scale, Float32Type()))

        def inner(ivs):
            q = self.g("sext", [self.load(src, ivs)], ["i8"], "i32")
            if zp:
                q = self.g("sub", [q, self.const(IntegerAttr(zp, IntegerType(32)))], ["i32", "i32"], "i32", _OF)
            self.store(self.g("fmul", [self.g("sitofp", [q], ["i32"], "f32"), s], ["f32", "f32"], "f32", _FM), out, ivs)
        self.nest(out.shape, inner)

    def compute(self, op, outs, materialize=None):
        """`materialize`: storage-free value (view, splat) which this operation must write out."""
        n = ir.op_name(op)
        if materialize is not None:
            self.copy(materialize, outs[0])
            return
        if n == "linalg.generic":
            self.generic(op, outs)
        elif n == "linalg.reduce":
            self.reduce(op, outs)
        elif n == "quant_ext.quantize_per_tensor":
            self.quantize(op, outs[0])
        elif n == "quant_ext.dequantize_per_tensor":
            self.dequantize(op, outs[0])
        elif n in ("tensor.insert_slice", "tensor.concat", "tensor.pad"):
            self.place(op, outs[0])
        elif n in ("tensor.expand_shape", "tensor.collapse_shape"):   # of a view that is not dense
            src = self.env[op.operands[0]]
            self.copy(src, View(outs[0].buf, src.dtype, src.shape, tuple(row_major(src.shape)), 0))
        elif n == "linalg.map" or n in TENSOR_OPS and n.startswith("linalg.") and op.regions:
            self.elementwise(op, outs, len(op.operands) - len(op.results))
        else:
            raise Decline(f"no host form for {n}", n)


def slice_geometry(op):
    """Static (offsets, sizes, strides) of a slice operation."""
    g = [[int(v) for v in ir.attr(op, k).get_values()] for k in ("static_offsets", "static_sizes", "static_strides")]
    if any(v == -(1 << 63) for part in g for v in part):
        raise Decline("dynamic slice", ir.op_name(op))
    return g


def drop_units(v: View, shape) -> View:
    """The rank-reduced form of a view: unit dimensions absent from `shape` disappear."""
    keep, j = [], 0
    for i, d in enumerate(v.shape):
        if j < len(shape) and d == shape[j]:
            keep.append(i)
            j += 1
        elif d != 1:
            raise Decline("rank reduction of a non-unit dimension", "tensor.extract_slice")
    if j != len(shape):
        raise Decline("rank reduction of a non-unit dimension", "tensor.extract_slice")
    return View(v.buf, v.dtype, tuple(shape), tuple(v.strides[i] for i in keep), v.offset)


def virtual(op, env, literal=None) -> bool:
    """Bind results that need no computation: constants, splats, empties, transposes, reshapes, slices,
    broadcasts and casts.  `literal(attr, dtype)` returns read-only storage for a nonuniform dense constant."""
    n = ir.op_name(op)
    if n not in TENSOR_OPS or n.startswith("quant_ext") or n in ("linalg.generic", "linalg.reduce", "linalg.map",
                                                                   "tensor.insert_slice", "tensor.concat", "tensor.pad"):
        return False
    if n in _named_elementwise():
        return False
    r = op.results[0]
    shape, dt = ir.shape(r.type), ty(r.type)
    if n == "arith.constant":
        v = ir.attr(op, "value")
        if isinstance(v, (IntegerAttr, FloatAttr)):
            env[r] = v
        elif isinstance(v, DenseIntOrFPElementsAttr) and v.is_splat():
            t = v.get_element_type()
            x = v.get_values()[0]
            env[r] = Splat(IntegerAttr(x, t) if ty(t)[0] == "i" else FloatAttr(x, t), dt, shape)
        elif isinstance(v, DenseIntOrFPElementsAttr) and literal is not None:
            env[r] = View(literal(v, dt), dt, shape, tuple(row_major(shape)), 0)
        else:
            raise Decline("unsupported dense literal in a host island", n)
    elif n == "tensor.empty":
        env[r] = None
    elif n in ("tensor.splat", "linalg.fill"):
        x = env.get(op.operands[0])
        if not isinstance(x, (IntegerAttr, FloatAttr)):
            raise Decline("fill by a run-time scalar", n)
        env[r] = Splat(x, dt, shape)
    else:
        v = env[op.operands[0]]
        if v is None:
            env[r] = None
        elif isinstance(v, Splat):
            env[r] = Splat(v.value, v.dtype, shape)
        elif n == "linalg.transpose":
            p = list(ir.attr(op, "permutation").get_values())
            env[r] = View(v.buf, v.dtype, tuple(v.shape[i] for i in p), tuple(v.strides[i] for i in p), v.offset)
        elif n in ("tensor.cast", "linalg.copy"):
            if v.shape != shape:
                raise Decline("cast to a dynamic shape", n)
            env[r] = v
        elif n == "linalg.broadcast":
            new = set(ir.attr(op, "dimensions").get_values())
            it = iter(v.strides)
            env[r] = View(v.buf, v.dtype, shape, tuple(0 if d in new else next(it) for d in range(len(shape))), v.offset)
        elif n == "tensor.extract_slice":
            offs, sizes, strides = slice_geometry(op)
            w = View(v.buf, v.dtype, tuple(sizes), tuple(s * t for s, t in zip(v.strides, strides)),
                     v.offset + sum(o * s for o, s in zip(offs, v.strides)))
            env[r] = drop_units(w, shape)
        elif v.dense and prod(v.shape) == prod(shape):
            env[r] = View(v.buf, v.dtype, shape, tuple(row_major(shape)), 0)
        else:
            return False       # a reshape of a strided view is computed
    return True


__all__ = ["Host", "Splat", "View", "supported", "virtual", "ty", "AffineMapAttr"]
