"""Convolutions, sum and average pooling: sliding-window reductions in any layout.

A generic is a sliding window when one int8 input is read at  s*o + d*k + c  (o a result dimension, k a reduced
one).  With a second int8 input it is a convolution; the indexing maps alone give the role of every dimension:

    in image, weight, result   group            in image, result    batch         in image, weight   channel in
    in weight, result          channel out      in the subscript    space / kernel

A scatter (the subscript s*h + d*k + c on the result) is the transposed convolution: the gather form over the
zero-dilated image and the reversed kernel.  A preceding zero tensor.pad (or a slice of one, or an insertion into
zeros) becomes window padding.

Operands may be centred, (a - za) * (w - zw), signed or through a zero extension.  The product sum expands to
    sum a * [w | -zw]  -  za * sum [w | -zw]:
the constant weights are extra input channels reading the same image, the second term is a per-channel bias.

Every use of the int32 result is followed forward: per-channel biases and binary32 readouts (relu, multiplier,
round-half-even, saturate) become exits of the convolution or window sum; the raw result is an exit when anything
else reads it.  Operations are then evaluated on demand from the returned values by the integer component builder.

Named convolutions and poolings are rewritten to these generics when the source is read.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from xdsl.builder import Builder as RegionBuilder
from xdsl.dialects import arith
from xdsl.dialects.builtin import AffineMapAttr, IntegerType, TensorType
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, BlockArgument
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineConstantExpr, AffineDimExpr, AffineMap

from .. import exact_scale
from ..lower.depthwise import direct_cost
from ..program import Decline, Program, prod, row_major
from . import ir, named
from . import scalar as S
from .components import Builder, NotMine, Val, _byte_leaf
from .compositions import _readout_body
from .scalar import E
from .match_util import body_expr, scalar_literal, tensor_literal

PRIORITY = 55     # before the component builder this one extends, and before the whole-model fallback


# ---- named operations -------------------------------------------------------------------------------
_CONVS = ("1d:w,w 2d:hw,hw 3d:dhw,dhw 1d_nwc_wcf 1d_ncw_fcw 2d_nhwc_hwcf 2d_nhwc_fhwc 2d_nchw_fchw 2d_ngchw_fgchw "
          "2d_ngchw_gfchw 2d_nhwgc_gfhwc 3d_ndhwc_dhwcf 3d_ncdhw_fcdhw").split()
_DEPTHWISE = "1d_nwc_wc 1d_ncw_cw 1d_nwc_wcm 2d_nhwc_hwc 2d_nchw_chw 2d_nhwc_hwcm 3d_ndhwc_dhwc 3d_ncdhw_cdhw 3d_ndhwc_dhwcm".split()
_QUANTIZED = "2d_nhwc_hwcf 2d_nhwc_fhwc 2d_nchw_fchw 2d_nhwgc_gfhwc 2d_ngchw_gfchw 2d_nhwc_hwc 2d_nhwc_hwcm".split()
_POOLS = "nwc ncw nhwc nchw ndhwc ncdhw".split()


def _layouts(tag, depthwise):
    img, w = tag.split(":")[1].split(",") if ":" in tag else tag.split("_")[1:]
    if depthwise:
        out = img + ("m" if "m" in w else "")
    else:
        out = img.replace("c", "f")
    return img, w, out


def _window_generic(img, w, out, body, operands, results, attrs):
    """Letters name dimensions; a space letter of `img` which `w` also has is read at stride*o + dilation*k."""
    space = [c for c in img if c in "dhw" and c in w]

    def steps(key):
        a = attrs.get(key)
        v = [1] if a is None else [int(x) for x in a.get_values()]
        v = v * len(space) if len(v) == 1 else v
        if len(v) != len(space) or min(v) < 1:
            raise ValueError(f"{key} must hold {len(space)} positive entries")
        return dict(zip(space, v))
    s, d = steps("strides"), steps("dilations")
    loops = [("o", c) for c in out] + [("k", c) for c in space] + [("r", c) for c in img if c not in out]
    pos = {x: i for i, x in enumerate(loops)}
    at = lambda c: AffineDimExpr(pos.get(("o", c), pos.get(("r", c), -1)))
    window = lambda c: AffineDimExpr(pos["o", c]) * s[c] + AffineDimExpr(pos["k", c]) * d[c]
    maps = [[window(c) if c in space else at(c) for c in img],
            [AffineDimExpr(pos["k", c]) if c in space else at(c) for c in w], *([] for _ in operands[3:]), [at(c) for c in out]]
    for m, x in zip(maps, operands, strict=True):
        if len(m) != len(ir.shape(x.type)):
            raise ValueError("operand ranks do not match the named operation")
    if len(results) != 1 or results[0] != operands[-1].type:
        raise ValueError("the result type differs from the initial value")
    its = [IteratorTypeAttr.parallel() if k == "o" else IteratorTypeAttr.reduction() for k, _ in loops]
    g = GenericOp(operands[:-1], operands[-1:], body, [AffineMapAttr(AffineMap(len(loops), 0, tuple(m))) for m in maps], its, results)
    g.attributes.update({k: v for k, v in attrs.items() if k not in named._DROP + ("strides", "dilations")})
    return g


def _region(types, combine, unsigned=False):
    out = types[-1]

    @RegionBuilder.implicit_region(types)
    def body(args):
        def cast(x):
            if x.type == out:
                return x
            if not (isinstance(x.type, IntegerType) and isinstance(out, IntegerType) and x.type.width.data < out.width.data):
                raise ValueError(f"no implicit cast from {x.type} to {out}")
            return (arith.ExtUIOp if unsigned else arith.ExtSIOp)(x, out).results[0]
        YieldOp(combine(args, cast, isinstance(out, IntegerType)))
    return body


def _named(name, operands, results, attrs):
    quantized = name.endswith("_q")
    if len(operands) != 3 + 2 * quantized or not all(isinstance(x.type, TensorType) for x in (*operands[:2], operands[-1])):
        raise ValueError(f"linalg.{name} takes two tensor inputs{', two zero points' * quantized} and one tensor initial value")
    types = [getattr(x.type, "element_type", x.type) for x in operands]
    pool = re.fullmatch(r"pooling_([a-z]+)_(sum|max|min|max_unsigned|min_unsigned)", name)
    if pool:
        img, kind = pool.groups()
        ops = {"sum": (arith.AddiOp, arith.AddfOp), "max": (arith.MaxSIOp, arith.MaximumfOp),
               "min": (arith.MinSIOp, arith.MinimumfOp), "max_unsigned": (arith.MaxUIOp, None),
               "min_unsigned": (arith.MinUIOp, None)}[kind]

        def combine(args, cast, integer):
            op = ops[0 if integer else 1]
            if op is None:
                raise ValueError(f"linalg.{name} needs integer elements")
            return op(args[2], cast(args[0])).results[0]
        return _window_generic(img, "".join(c for c in img if c in "dhw"), img,
                               _region(types, combine, kind.endswith("unsigned")), operands, results, attrs)
    img, w, out = _NAMED[name]

    def combine(args, cast, integer):
        mul, add, sub = (arith.MuliOp, arith.AddiOp, arith.SubiOp) if integer else (arith.MulfOp, arith.AddfOp, arith.SubfOp)
        a, b = cast(args[0]), cast(args[1])
        if quantized:
            a, b = sub(a, cast(args[2])).results[0], sub(b, cast(args[3])).results[0]
        return add(args[-1], mul(a, b).results[0]).results[0]
    return _window_generic(img, w, out, _region(types, combine), operands, results, attrs)


_NAMED = {f"conv_{t.split(':')[0]}": _layouts(t, False) for t in _CONVS}
_NAMED |= {f"depthwise_conv_{t}": _layouts(t, True) for t in _DEPTHWISE}
_NAMED |= {n + "_q": v for n, v in _NAMED.items() if n.split("conv_")[1] in _QUANTIZED}
named.EXTRA.update({n: _named for n in _NAMED})
named.EXTRA.update({f"pooling_{i}_{k}": _named for i in _POOLS for k in ("sum", "max", "min")})
named.EXTRA.update({f"pooling_{i}_{k}_unsigned": _named for i in ("nhwc", "nwc") for k in ("max", "min")})


# ---- subscripts ------------------------------------------------------------------------------------
def _linear(e):
    """({dim: coefficient}, constant) of an affine expression, or None."""
    if isinstance(e, AffineDimExpr):
        return {e.position: 1}, 0
    if isinstance(e, AffineConstantExpr):
        return {}, e.value
    if not isinstance(e, AffineBinaryOpExpr):
        return None
    a, b = _linear(e.lhs), _linear(e.rhs)
    if a is None or b is None:
        return None
    if e.kind == AffineBinaryOpKind.Add:
        d = dict(a[0])
        for k, v in b[0].items():
            d[k] = d.get(k, 0) + v
        return {k: v for k, v in d.items() if v}, a[1] + b[1]
    if e.kind == AffineBinaryOpKind.Mul:
        if b[0]:
            a, b = b, a
        return None if b[0] else ({k: v * b[1] for k, v in a[0].items() if v * b[1]}, a[1] * b[1])
    return None


@dataclass
class Space:
    """One windowed axis: source index s*o + d*k + c over n outputs and `size` taps."""
    axis: int
    o: int | None
    k: int | None
    s: int
    d: int
    c: int
    n: int
    size: int
    crop: tuple = (0, 0)
    pad: tuple = (0, 0)

    @property
    def reach(self):
        return self.s * (self.n - 1) + self.d * (self.size - 1) + 1


@dataclass(frozen=True)
class State:
    """How an SSA value derives from a layer's int32 result."""
    ch: object                                  # channel label of every element
    expr: tuple = ("arg", 0, "i32")             # scalar expression over the accumulator, up to a readout
    gain: object = None                         # multiplier operand of expr: f32 per channel, or a Live
    views: tuple = ()                           # ("reshape", shape) | ("permute", perm) since the result
    shapes: tuple = ()                          # shapes[i]: before views[i]
    bias: tuple = ()                            # added i32 Vals of [channels]
    full: tuple = ()                            # added i32 Vals with the result's own shape
    relu: bool = False
    gains: object = None                        # a finished readout: list of f32 per channel, or a Live

    @property
    def raw(self):
        return self.expr == ("arg", 0, "i32")


@dataclass(frozen=True)
class Live:
    """Run-time multipliers: an f32 argument holding one value, or one per channel."""
    value: object
    by_channel: bool


@dataclass(frozen=True)
class Layer:
    """Loop nest of one window operation after normalization."""
    op: object
    ext: tuple                                  # loop extents
    om: tuple                                   # loop dims of the result
    plain: dict                                 # loop dim -> image axis
    spaces: list
    init: object                                # Val of the initial value
    init_value: object                          # and its SSA value


def digits(c: int) -> list[int]:
    """Additive int8 weights: sum(d) == c, |d| <= 127."""
    sign, c, out = (1 if c > 0 else -1), abs(c), []
    while c:
        out.append(sign * min(c, 127))
        c -= min(c, 127)
    return out


def _substitute(e, i, by):
    if e[0] in ("arg", "lit"):
        return by if e[:2] == ("arg", i) else e
    return e[:2] + tuple(_substitute(x, i, by) for x in e[2:])


class ConvBuilder(Builder):
    def __init__(self, func, text):
        self.func, self.p, self.env = func, Program("linalg", source_text=text), {}
        self.range, self.exact, self.index = {}, True, 0
        for a in func.body.block.args:
            n, shape, dtype = ir.arg_name(a), ir.shape(a.type), ir.dtype(a.type)
            if dtype not in ("i8", "i32", "f32") or not isinstance(a.type, TensorType) or not shape and dtype != "f32":
                raise NotMine(f"argument {n}: {a.type}")
            self.p.add(n, shape, dtype, "input")
            if dtype != "f32":                  # run-time multipliers are configuration, never payload
                self.env[a] = Val(shape, dtype, n)
        self.ops = ir.body_ops(func)
        self.position = {o: i for i, o in enumerate(self.ops)}
        self.lazy: dict = {}          # SSA value -> (kind, source value, ...) of a pad or slice not yet materialized
        self.done: set = set()
        self.packed: dict = {}

    # ---- values --------------------------------------------------------------------------------
    def value(self, v) -> Val:
        if v in self.env:
            return self.env[v]
        if v in self.lazy:
            self.env[v] = self._lazy(v, *self.lazy[v])
            return self.env[v]
        lit = S.dense(v)
        if lit is not None and S.splat(v) is None and lit[1] in ("i8", "i32"):
            shape, dtype, vals = lit
            n = self.p.fresh("literal")
            self.p.add(n, shape, dtype, "weight", struct.pack(f"<{len(vals)}{'b' if dtype == 'i8' else 'i'}", *vals))
            self.exact = False                  # no command states literal contents: one whole device kernel
            self.env[v] = Val(shape, dtype, n)
            return self.env[v]
        if v.owner in self.position and v.owner not in self.done:
            self.process(v.owner)               # a later operand of an absorbed operation
            if v in self.env or v in self.lazy:
                return self.value(v)
        return super().value(v)

    def _lazy(self, v, kind, src, *how) -> Val:
        x, shape = self.value(src), ir.shape(v.type)
        if kind == "pad":
            low, high, code = how
            if x.const == code:
                return Val(shape, x.dtype, const=code)
            return self.result("movement", {"src": self.mat(x).name},
                               {"form": "pad", "low": list(low), "high": list(high), "mode": "constant", "value_code": code,
                                "output_dtype": x.dtype}, shape, x.dtype)
        offsets, sizes, strides = how
        return self.reshape(self.slice(x, offsets, sizes, strides), shape)

    def slice(self, x: Val, offsets, sizes, strides=None) -> Val:
        strides = list(strides or [1] * len(sizes))
        if tuple(sizes) == x.shape and not any(offsets) and all(t == 1 or n == 1 for t, n in zip(strides, sizes)):
            return x
        if x.const is not None:
            return Val(tuple(sizes), x.dtype, const=x.const)
        strides = [1 if n == 1 else t for t, n in zip(strides, sizes)]
        return self.result("movement", {"src": self.mat(x).name},
                           {"form": "slice", "offsets": list(offsets), "sizes": list(sizes), "strides": strides,
                            "output_dtype": x.dtype}, sizes, x.dtype)

    def padded(self, v):
        """(value, low, high): v is `value` surrounded by zeros (entries may be negative: a unit-stride slice)."""
        rank = len(ir.shape(v.type))
        low, high = [0] * rank, [0] * rank
        while v in self.lazy and v not in self.env:
            kind, src, *how = self.lazy[v]
            if len(ir.shape(src.type)) != rank:
                break
            if kind == "pad" and how[2] == 0 and min(low + high) >= 0:
                low, high = [a + b for a, b in zip(low, how[0])], [a + b for a, b in zip(high, how[1])]
            elif kind == "slice" and set(how[2]) <= {1} and not any(low + high) and src in self.lazy:
                _, inner, *pad = self.lazy[src]
                if self.lazy[src][0] != "pad" or pad[2] != 0:
                    break
                low = [p - o for p, o in zip(pad[0], how[0])]
                high = [n - i - l for n, i, l in zip(how[1], ir.shape(inner.type), low)]
                v = inner
                continue
            else:
                break
            v = src
        return v, low, high

    # ---- operations ----------------------------------------------------------------------------
    def run(self):
        for o in self.ops:
            if is_window(o):
                self.process(o)
        # Everything the results still need, in source order.
        need, todo = set(), list(ir.returned(self.func))
        while todo:
            v = todo.pop()
            if v not in self.env and v.owner in self.position and v.owner not in need:
                need.add(v.owner)
                todo += v.owner.operands
        for o in self.ops:
            if o in need and any(r not in self.env for r in o.results):
                self.process(o)
        self.index = len(self.ops) - 1
        p = self.finish()
        named_by = {n for o in p.ops for rec in [o.operands] + [c["operands"] for c in o.persist or []] for n in rec.values()}
        p.tensors = {n: t for n, t in p.tensors.items() if n in named_by or t.role not in ("intermediate", "scratch")}
        return p

    def process(self, o):
        if o in self.done:
            return
        self.done.add(o)
        before, self.index = self.index, self.position[o]
        self._process(o)
        self.index = before

    def _process(self, o):
        n = ir.op_name(o)
        if n in ("arith.constant", "tensor.empty", "tensor.splat", "linalg.fill"):
            return
        r = o.results[0]
        if n in ("tensor.collapse_shape", "tensor.expand_shape", "tensor.cast"):
            self.env[r] = self.reshape(self.value(o.operands[0]), ir.shape(r.type))
        elif n == "tensor.pad":
            low, high = _static(o, "static_low"), _static(o, "static_high")
            code = scalar_literal(o.regions[0].block.last_op.operands[0]) if len(o.regions[0].blocks) == 1 else None
            if code is None or len(o.operands) != 1:
                raise NotMine("padding by a computed value or extent")
            self.lazy[r] = ("pad", o.operands[0], low, high, code)
        elif n == "tensor.extract_slice":
            if len(o.operands) != 1:
                raise NotMine("a slice at a run-time position")
            self.lazy[r] = ("slice", o.operands[0], *(_static(o, f"static_{k}") for k in ("offsets", "sizes", "strides")))
        elif n == "tensor.insert_slice":
            offs, sizes, strides = (_static(o, f"static_{k}") for k in ("offsets", "sizes", "strides"))
            src, dest = o.operands[:2]
            if len(o.operands) != 2:
                raise NotMine("an insertion at a run-time position")
            base, shape = S.splat(dest), ir.shape(r.type)
            if base is not None and set(strides) <= {1} and ir.shape(src.type) == tuple(sizes):
                self.lazy[r] = ("pad", src, offs, [n - a - b for n, a, b in zip(shape, offs, sizes)], base.value)
            else:
                x, d = self.mat(self.reshape(self.value(src), sizes)), self.mat(self.value(dest))
                self.env[r] = self.result("insert_slice", {"dest": d.name, "src": x.name},
                                          {"offsets": offs, "strides": strides, "output_dtype": x.dtype}, shape, x.dtype)
        else:
            g = S.structured(o)
            if g is None:
                raise NotMine(ir.describe(o))
            if len(o.results) == 1 and is_window(o):
                self.window(g)
                return
            if len(o.results) == 1 and (v := self._strided(g)) is not None:
                self.env[r] = v
                return
            for j, r in enumerate(o.results):
                self.env[r] = self.operation(g, j)

    def _strided(self, g) -> Val | None:
        """A pure read at s*d + c (either direction) per axis: a slice."""
        e, om = g.yields[0], g.maps[-1]
        if not g.parallel or e.op != "arg" or e.value >= len(g.ins) or None not in g.maps[e.value] or \
                sorted(om, key=str) != list(range(len(g.iterators))):
            return None
        subs = [_linear(x) for x in g.raw_maps[e.value].results]
        if any(x is None or len(x[0]) > 1 for x in subs):
            return None
        dims = [next(iter(x[0]), None) for x in subs]
        if sorted(d for d in dims if d is not None) != sorted(om):
            return None
        x = self.slice(self.value(g.ins[e.value]), [c for _, c in subs], [1 if d is None else g.extents[d] for d in dims],
                       [1 if d is None else q[0][d] for d, q in zip(dims, subs)])
        x = self.reshape(x, [g.extents[d] for d in dims if d is not None])
        dims = [d for d in dims if d is not None]
        return self.permute(x, [dims.index(d) for d in om])

    # ---- forward fusion ------------------------------------------------------------------------
    def _labels(self, v: Val):
        """Flat position in tensor v.name read by every element of v (the view only, not the widening)."""
        shape = v.base[0] if v.base else v.shape
        a = np.arange(prod(shape), dtype=np.int64).reshape(shape)
        if v.form is None or v.form[0] == "reshape":
            return a.reshape(v.shape)
        if v.form[0] == "permute":
            return a.transpose(v.form[1])
        if v.form[0] == "broadcast":
            return np.broadcast_to(a, v.shape)
        return np.tile(a, v.form[1])

    def _spread(self, a, dims, om, extents):
        """Array over operand dims `dims`, as an array over the result dims `om`."""
        if None in dims or len(set(dims)) != len(dims) or not set(dims) <= set(om):
            return None
        a = a.transpose([dims.index(d) for d in om if d in dims])
        a = a.reshape([extents[d] if d in dims else 1 for d in om])
        return np.broadcast_to(a, [extents[d] for d in om])

    def _channel_bias(self, v, dims, om, extents, ch, channels):
        """Val [channels] when SSA value v adds one int32 per channel; None otherwise."""
        while v.owner in self.position and ir.op_name(v.owner) in ("linalg.generic", "linalg.broadcast", "linalg.transpose"):
            b = S.structured(v.owner)                           # look through a broadcast of the bias
            e = b.yields[v.index]
            if not b.parallel or e.op != "arg" or e.value >= len(b.ins) or e.type != "i32" or \
                    sorted(b.maps[-1], key=str) != list(range(len(b.iterators))) or None in b.maps[e.value]:
                break
            dims = tuple(dims[b.maps[-1].index(d)] for d in b.maps[e.value])
            v = b.ins[e.value]
        x = self.value(v)
        if x.dtype != "i32" or (x.base and x.base[1] != "i32"):
            return None
        if x.const is not None:
            return Val((channels,), "i32", const=x.const)
        at = self._spread(self._labels(x), dims, om, extents)
        t = self.p.tensors[x.name]
        if at is None or t.size != channels or not np.array_equal(at, ch):
            return None
        return self.reshape(Val(t.shape, "i32", x.name), (channels,))

    def _after(self, v, op) -> bool:
        """True when SSA value v is computed from op."""
        todo, seen = [v], set()
        while todo:
            o = todo.pop().owner
            if o is op:
                return True
            if not isinstance(o, Block) and o not in seen:
                seen.add(o)
                todo += o.operands
        return False

    def exits(self, op, cur, st: State, channels):
        """[(SSA value, State)] of the exits which serve every use of `cur`, None when they need `cur` itself and it
        is not an accumulator value."""
        out, whole = [], True
        for use in cur.uses:
            nxt = self.advance(op, cur, st, use, channels)
            if nxt is None:
                whole = False
            elif nxt[1].gains is not None:
                out.append(nxt)
            else:
                sub = self.exits(op, *nxt, channels)
                if sub is None:
                    whole = False
                else:
                    out += sub
        if not whole or not out:
            if not st.raw:
                return None
            out.append((cur, st))
        return out

    def advance(self, op, cur, st: State, use, channels):
        """The value one absorbed operation makes of `cur`, or None."""
        u, i = use.operation, use.index
        if u not in self.position or len(u.results) != 1:
            return None
        name, shape, res = ir.op_name(u), ir.shape(cur.type), u.results[0]
        ch, views = st.ch, list(st.views)

        def step(ch, views, **kw):
            shapes = st.shapes + (shape,) * (len(views) - len(st.views))
            return res, replace(st, ch=ch, views=tuple(views), shapes=shapes, **kw)
        if name in ("tensor.collapse_shape", "tensor.expand_shape"):
            to = ir.shape(res.type)
            return step(ch.reshape(to), views + [("reshape", to)])
        if name == "linalg.transpose" and i == 0:
            perm = tuple(int(x) for x in ir.attr(u, "permutation").get_values())
            return step(ch.transpose(perm), views + [("permute", perm)])
        if name != "linalg.generic":
            return None
        g = S.structured(u)
        om = g.maps[-1]
        if not g.parallel or i >= len(g.ins) or None in om or sorted(om) != list(range(len(g.iterators))):
            return None
        m = g.maps[i]
        if None in m or sorted(m) != sorted(om) or len(g.ins) in g.used():
            return None
        perm = tuple(m.index(d) for d in om)
        ch = ch.transpose(perm)
        if perm != tuple(range(len(perm))):
            views.append(("permute", perm))
        e = g.yields[0]
        if st.raw and e.op == "arith.addi" and e.type == "i32":             # an int32 addition before the readout
            mine = [x.op == "arg" and x.value == i for x in e.args]
            if sum(mine) != 1:
                return None
            j = e.args[mine.index(False)]
            if j.op == "const":
                return step(ch, views, bias=st.bias + (Val((channels,), "i32", const=j.value),))
            if j.op != "arg" or j.type != "i32" or self._after(g.ins[j.value], op):
                return None
            v, dims = g.ins[j.value], g.maps[j.value]
            b = self._channel_bias(v, dims, om, g.extents, ch, channels)
            if b is not None:
                return step(ch, views, bias=st.bias + (b,))
            if None in dims or sorted(dims) != sorted(om):
                return None
            b = self.permute(self.value(v), [dims.index(d) for d in om])
            if b.dtype != "i32" or b.base and b.base[1] != "i32":
                return None
            before = st.shapes + (shape,) * (len(views) - len(st.views))
            for (kind, how), old in zip(views[::-1], before[::-1]):
                b = self.reshape(b, old) if kind == "reshape" else self.permute(b, np.argsort(how).tolist())
            return step(ch, views, full=st.full + (b,))
        b, gain = body_expr(u), st.gain
        if b is None:
            return None
        others = sorted(_positions(b) - {i})                                # uniform operands included
        if len(others) > 1 or any(j >= len(g.ins) for j in others):
            return None
        if others:
            v = g.ins[others[0]]
            if gain is not None or ir.dtype(v.type) != "f32":
                return None
            gain = self._multiplier(v, g, others[0], om, ch, channels)
            if gain is None:
                return None
        expr = _substitute(_rename(b, {i: -1, **{j: 1 for j in others}}), -1, st.expr)
        body = _readout_body(expr, "i32")
        if body is None:                                                    # maybe completed by the next operation
            return step(ch, views, expr=expr, gain=gain) if ir.dtype(res.type) in ("f32", "i32") else None
        relu, _, lit = body
        gains = gain if lit is None else [lit] * channels
        if not isinstance(gains, Live):
            gains = [float(x) for x in gains]
            if not all(math.isfinite(x) for x in gains):
                raise Decline("readout multiplier is not a finite f32", "linalg.generic")
            if relu and min(gains) < 0:
                raise Decline("activation before scale requires a nonnegative multiplier", "linalg.generic")
        return step(ch, views, expr=expr, gain=gain, relu=relu, gains=gains)

    def _multiplier(self, v, g, j, om, ch, channels):
        """Per-channel f32 values of operand j, a Live for a run-time one, None when it varies otherwise."""
        shape, vals = ir.shape(v.type), tensor_literal(v)
        n = prod(shape)
        if n == 1:
            # Declared domain of a run-time multiplier: finite and nonnegative, so relu commutes with it.
            return Live(v, False) if isinstance(v, BlockArgument) else None if vals is None else np.full(channels, vals[0], np.float32)
        if vals is None and (not isinstance(v, BlockArgument) or n != channels):
            return None
        a = self._spread(np.arange(n).reshape(shape), g.maps[j], om, g.extents)
        if a is None:
            return None
        if vals is None:
            return Live(v, True) if np.array_equal(a, ch) else None
        a, gain = np.array(vals, np.float32)[a], np.zeros(channels, np.float32)
        gain[ch.ravel()] = a.ravel()
        return gain if np.array_equal(gain[ch], a) else None

    def settle(self, value, st: State, v: Val):
        """Give one exit's SSA value its tensor."""
        for kind, how in st.views:
            v = self.reshape(v, how) if kind == "reshape" else self.permute(v, how)
        self.env[value] = v

    # ---- windows -------------------------------------------------------------------------------
    def _centred(self, e, i):
        """(alpha, beta, unsigned): e == alpha * x + beta for the int8 operand i read signed, or for
        x = (its unsigned value) - 128; proven on all codes. None otherwise."""
        codes = np.arange(-128, 128, dtype=np.int64)
        f = np.broadcast_to(S.evaluate(e, {i: codes}, {}), codes.shape)
        for unsigned in (False, True):
            x = codes if not unsigned else (codes & 255) - 128
            a = int(f[np.flatnonzero(x == 1)[0]] - f[np.flatnonzero(x == 0)[0]])
            b = int(f[np.flatnonzero(x == 0)[0]])
            if np.array_equal(f, a * x + b):
                return a, b, unsigned
        return None

    def _signed(self, v: Val) -> Val:
        """The unsigned bytes of v minus 128, as int8."""
        if v.const is not None:
            return replace(v, const=(v.const & 255) - 128)
        dims = tuple(range(len(v.shape)))
        return self.elementwise(E("arith.addi", "i8", (E("arg", "i8", value=0), E("const", "i8", value=-128))),
                                {0: (v, dims)}, dims, v.shape, "i8")

    def window(self, g: S.Struct):
        out, op = len(g.ins), g.op
        res = op.results[0]
        f = self._accumulated(g.yields[0], out)
        if f is None or ir.dtype(res.type) != "i32":
            raise NotMine("a window reduction other than an int32 sum")
        used = sorted(g.used(f))
        if any(x.type != "i8" for x in f.leaves() if x.op == "arg") or any(x.op == "index" for x in f.leaves()):
            raise NotMine("a windowed operand which is not int8")
        if None in g.maps[-1]:
            self.scatter(g, f, used)
            return
        om = g.maps[-1]
        images = [i for i in used if None in g.maps[i]]
        if len(images) != 1 or None in g.extents or len(set(om)) != len(om):
            raise NotMine("not one int8 image under a sliding window")
        img, others = images[0], [i for i in used if i != images[0]]
        fi, fw = self._factors(f, img, others, op)
        v = g.ins[img]
        base, low, high = (v, *([0] * len(ir.shape(v.type)) for _ in "lh")) if fi[2] else self.padded(v)
        shape = ir.shape(base.type)
        plain, spaces = self._subscripts(g, img, om, shape, low, high)
        init = self.value(g.outs[0])
        if any(sum(s.crop) >= shape[s.axis] for s in spaces):   # only padding is ever read
            if not fi[1]:
                zero = Val(ir.shape(res.type), "i32", const=0)
                self.env[res] = self.add_init(self.mat(zero), init) if init.const != 0 else zero
                return
            base, low, high = v, [0] * len(shape), [0] * len(shape)
            shape = ir.shape(base.type)
            plain, spaces = self._subscripts(g, img, om, shape, low, high)
        x = self.value(base)
        if fi[2]:
            x = self._signed(x)
        if any(any(s.crop) for s in spaces):
            crop = {s.axis: s.crop for s in spaces}
            x = self.slice(x, [crop.get(i, (0, 0))[0] for i in range(len(shape))],
                           [n - sum(crop.get(i, (0, 0))) for i, n in enumerate(shape)])
        layer = Layer(op, g.extents, om, plain, spaces, init, g.outs[0])
        if others:
            w = self.value(g.ins[others[0]])
            self.convolution(layer, x, self._signed(w) if fw[2] else w, g.maps[others[0]], fi[1], fw[1])
        else:
            self.pool(layer, x, fi[0], fi[1])

    def _factors(self, f, img, others, op):
        """Centring of the image and of the weight operand of the windowed body."""
        if len(others) > 1:
            raise Decline("a windowed product of three operands", ir.op_name(op))
        if not others:
            c = self._centred(f, img)
            if c is None:
                raise Decline(f"window body {f} is not linear in its int8 operand"[:900], ir.op_name(op))
            return c, None
        got = {}
        for a in f.args if f.op == "arith.muli" else ():
            at = {x.value for x in a.leaves() if x.op == "arg"}
            if len(at) == 1:
                got[at.pop()] = self._centred(a, next(x.value for x in a.leaves() if x.op == "arg"))
        fi, fw = got.get(img), got.get(others[0])
        if fi is None or fw is None or fi[0] != 1 or fw[0] != 1 or max(abs(fi[1]), abs(fw[1])) > 512:
            raise Decline(f"windowed reduction body {f} is not a product of two centred int8 operands"[:900], ir.op_name(op))
        return fi, fw

    def _subscripts(self, g, img, om, shape, low, high):
        plain, spaces = {}, []
        for axis, e in enumerate(g.raw_maps[img].results):
            sub = _linear(e)
            if sub is None or any(v < 1 for v in sub[0].values()):
                raise NotMine("a subscript outside s*o + d*k + c")
            o, k = [d for d in sub[0] if d in om], [d for d in sub[0] if d not in om]
            if len(o) > 1 or len(k) > 1:
                raise NotMine("a subscript with two result or two reduced dimensions")
            if sub == ({(o + k + [None])[0]: 1}, 0) and not low[axis] and not high[axis]:
                plain[(o + k)[0]] = axis
                continue
            o, k = o[0] if o else None, k[0] if k else None
            spaces.append(Space(axis, o, k, sub[0].get(o, 1), sub[0].get(k, 1), sub[1],
                                1 if o is None else g.extents[o], 1 if k is None else g.extents[k]))
        dims = [*plain, *(d for s in spaces for d in (s.o, s.k) if d is not None)]
        if len(set(dims)) != len(dims):
            raise NotMine("a dimension read by two image subscripts")
        for s in spaces:
            if s.c < 0 or s.c + s.reach > shape[s.axis] + low[s.axis] + high[s.axis]:
                raise Decline("a window reads outside its image", ir.op_name(g.op))
            self._margins(s, shape[s.axis], low[s.axis] - s.c)
        return plain, spaces

    @staticmethod
    def _margins(s: Space, size, lo):
        """Padding and cropping of an image of `size` whose first element lies `lo` after the first tap."""
        hi = s.reach - size - lo
        # A shorter unread margin than one stride does not change the output extent.
        s.crop, s.pad = (max(0, -lo), -hi if hi <= -s.s else 0), (max(0, lo), max(0, hi))

    def scatter(self, g, f, used):
        """Y[s*h + d*k + c, ..] += X[h, ..] * W[k, ..]  as the gather  Y[y] = sum over k of X'[y + d*k] * W[K-1-k],
        X' being X spread s apart behind d*(K-1) + c zeros (or zero points)."""
        op = g.op
        subs = [_linear(e) for e in g.raw_maps[-1].results]
        if any(x is None or not 1 <= len(x[0]) <= 2 or min(x[0].values()) < 1 or x[1] < 0 for x in subs):
            raise NotMine("a result subscript outside s*h + d*k + c")
        dims = [d for x in subs for d in x[0]]
        if len(set(dims)) != len(dims) or None in g.extents or any(None in g.maps[i] for i in used) or not 1 <= len(used) <= 2:
            raise NotMine("a scatter of other than one image through one kernel")
        img, others = used[0], used[1:]                         # the roles are symmetric; by convention the image is first
        fi, fw = self._factors(f, img, others, op)
        im = g.maps[img]
        if others:
            w, wm = self.value(g.ins[others[0]]), g.maps[others[0]]
            w = self._signed(w) if fw[2] else w
        else:                                                   # a sum spread over its window: unit weights
            (alpha, extra), fw = fi[:2], (1, 0, False)
            wm = tuple(d for d in range(len(g.extents)) if d not in im)
            w, fi = Val(tuple(g.extents[d] for d in wm), "i8", const=alpha), (1, 0, fi[2])
            if extra or not -128 <= alpha <= 127:
                raise Decline("a spread sum with a constant term", ir.op_name(op))
        x = self.value(g.ins[img])
        x = self._signed(x) if fi[2] else x
        fill = -fi[1]
        if not -128 <= fill <= 127:
            raise Decline(f"zero point {fill} outside the image's own type", ir.op_name(op))
        ext, om, spaces = list(g.extents), [], []
        offs, sizes, steps, flips = [0] * len(im), list(x.shape), [1] * len(im), set()
        shape = ir.shape(op.results[0].type)
        for axis, (co, c) in enumerate(subs):
            if len(co) == 1:
                (d, s), = co.items()
                if s == 1 and c == 0:
                    om.append(d)
                    continue
            hs, ks = [d for d in co if d in im], [d for d in co if d not in im]
            if len(hs) > 1 or len(ks) > 1 or ks and ks[0] not in wm or hs and hs[0] in wm:
                raise NotMine("a scatter subscript which does not pair the image with the kernel")
            y = len(ext)
            ext.append(shape[axis])
            om.append(y)
            if not hs:
                raise NotMine("a kernel dimension scattered without an image dimension")
            h, k = hs[0], ks[0] if ks else None
            s, d, K = co[h], co.get(k, 1), 1 if k is None else ext[k]
            a = im.index(h)
            lo, reach = d * (K - 1) + c, shape[axis] + d * (K - 1)
            if c + s * (x.shape[a] - 1) + d * (K - 1) >= shape[axis]:
                raise Decline("a scatter outside its result", ir.op_name(op))
            sp = Space(a, y, k, 1, d, 0, shape[axis], K)
            steps[a] = s
            if fill:                                            # the whole canvas holds the zero point
                offs[a], sizes[a] = lo, reach
            else:
                sizes[a] = s * (x.shape[a] - 1) + 1
                self._margins(sp, sizes[a], lo)
            spaces.append(sp)
            if k is not None:
                flips.add(k)
        if tuple(sizes) != x.shape:
            if x.const is not None:
                x = self.mat(x)
            x = self.result("insert_slice", {"dest": self.mat(Val(tuple(sizes), "i8", const=fill)).name, "src": self.mat(x).name},
                            {"offsets": offs, "strides": steps, "output_dtype": "i8"}, sizes, "i8")
        if w.const is None:
            back = [d in flips and ext[d] > 1 for d in wm]
            w = self.slice(w, [n - 1 if b else 0 for b, n in zip(back, w.shape)], w.shape, [-1 if b else 1 for b in back])
        plain = {d: a for a, d in enumerate(im) if all(a != s.axis for s in spaces)}
        layer = Layer(op, tuple(ext), tuple(om), plain, spaces, self.value(g.outs[0]), g.outs[0])
        self.convolution(layer, x, w, wm, fi[1], fw[1])

    def _weight_sums(self, y: Val, extents, om, factor, channels) -> list:
        """factor * (sum of y over all but the output channels), as Vals of [channels]."""
        out = []
        for d in digits(factor):
            r = self.sum(y, tuple(range(len(extents))), d, 0, om, extents, tuple(extents[i] for i in om))
            out.append(self.reshape(r if r.const is not None else self.mat(r), (channels,)))
        return out

    def convolution(self, layer: Layer, x, w, wm, beta_x=0, beta_w=0, tap_const=0):
        """Exits of  init + sum over taps of (x + beta_x) * (w + beta_w) + tap_const."""
        op, om, plain, spaces, init = layer.op, layer.om, layer.plain, layer.spaces, layer.init
        ext = lambda ds: [layer.ext[d] for d in ds]
        ks = [s.k for s in spaces if s.k is not None]
        if None in wm or len(set(wm)) != len(wm) or any(k not in wm for k in ks):
            raise Decline("a kernel which is not read at its own window position", ir.op_name(op))
        group = [d for d in plain if d in wm and d in om]
        batch = [d for d in plain if d not in wm and d in om]
        ci = [d for d in plain if d in wm and d not in om]
        co = [d for d in om if d in wm and d not in plain]
        if any(d not in wm and d not in om for d in plain) or any(d not in om and d not in ci + ks for d in wm) or \
                any(d not in batch + group + co and all(d != s.o for s in spaces) for d in om):
            raise Decline("a convolution dimension summed over one operand only", ir.op_name(op))
        if any(s.o in wm for s in spaces) or len(spaces) > 3:
            raise Decline("a kernel which varies over the image, or more than three windowed dimensions", ir.op_name(op))
        if prod(ext(group)) == 1:                               # unit groups: ordinary channels
            co, group = [d for d in om if d in group or d in co], []
            plain = {d: a for d, a in plain.items() if d not in co}
        G, N, Ci, Co = (prod(ext(d)) for d in (group, batch, ci, co))
        # Two-dimensional form: a missing height is 1, a depth is unrolled into channels.
        depth = spaces[0] if len(spaces) == 3 else None
        plane = spaces[-2:] if len(spaces) > 1 else [None, *spaces] if spaces else [None, None]
        size = lambda s: 1 if s is None else x.shape[s.axis]
        H, W = map(size, plane)
        deep = size(depth)
        kernel, stride, dilation, pads = zip(*((1, 1, 1, (0, 0)) if s is None else (s.size, s.s, s.d, s.pad) for s in plane))
        Ho, Wo = (1 if s is None else s.n for s in plane)
        axes = lambda ds: [plain[d] for d in ds]
        gone = [a for a in range(len(x.shape)) if a not in axes(group + batch + ci) + [s.axis for s in spaces]]
        x = self.permute(x, gone + axes(group + batch) + [s.axis for s in spaces] + axes(ci))
        if depth is not None:
            D, C = deep + sum(depth.pad), Ci
            x = self.reshape(x, (G * N, deep, H, W, C))
            if any(depth.pad):
                x = self.result("movement", {"src": self.mat(x).name},
                                {"form": "pad", "low": [0, depth.pad[0], 0, 0, 0], "high": [0, depth.pad[1], 0, 0, 0],
                                 "mode": "constant", "value_code": 0, "output_dtype": "i8"}, (G * N, D, H, W, C), "i8")
            if (depth.size, depth.s, depth.n) != (1, 1, D):
                step = row_major((G * N, D, H, W, C))
                x = self.result("movement", {"src": self.mat(x).name},
                                {"form": "as_strided", "sizes": [G * N, depth.n, H, W, depth.size, C],
                                 "strides": [step[0], depth.s * step[1], step[2], step[3], depth.d * step[1], 1],
                                 "storage_offset": 0, "output_dtype": "i8"}, (G * N, depth.n, H, W, depth.size, C), "i8")
            N, Ci = N * depth.n, Ci * depth.size
        kd = [s.k for s in (*plane, depth) if s is not None and s.k is not None]
        taps = kernel[0] * kernel[1] * Ci
        x, parts = self.reshape(x, (G, N, H, W, Ci)), digits(beta_w)
        wide = lambda v, axis: v                                # v with the constant weights as further input channels
        if parts:
            x = self.mat(x)
            n = 1 + len(parts)
            x = self.result("concat", {f"src{i}": x.name for i in range(n)}, {"axis": 4, "output_dtype": "i8"},
                            (G, N, H, W, Ci * n), "i8")

            def wide(v, axis):
                shape = v.shape
                srcs = [self.mat(v)] + [self.mat(Val(shape, "i8", const=d)) for d in parts]
                return self.result("concat", {f"src{i}": s.name for i, s in enumerate(srcs)}, {"axis": axis, "output_dtype": "i8"},
                                   (*shape[:axis], shape[axis] * n, *shape[axis + 1:]), "i8")
        Cw = Ci * (1 + len(parts))
        K = kernel[0] * kernel[1] * Cw
        pad = [pads[0][0], pads[1][0], pads[0][1], pads[1][1]]
        geometry = {"stride": list(stride), "padding": pad, "dilation": list(dilation), "output_dtype": "i32"}
        os = [s.o for s in spaces if s.o is not None]
        wperm = lambda ds: self.permute(w, [wm.index(d) for d in ds])

        direct = False
        if group:
            a, b = direct_cost(kernel, stride, dilation, Cw, Co, Ho, Wo)
            direct = a is not None and (Cw * Co == 1 or a <= b)
        channels = G * Co
        if direct:                                              # planes stay contiguous: [N, G*Ci, H, W]
            kind, got = "depthwise_conv2d", batch + ([depth.o] if depth is not None and depth.o is not None else [])
            shape = (N, channels, Ho, Wo)
            got = got + group + co + [s.o for s in plane if s is not None and s.o is not None]
            x = self.mat(self.reshape(self.permute(x, (1, 0, 4, 2, 3)), (N, G * Cw, H, W)))
            y = self.mat(wide(self.reshape(wperm(group + co + [d for d in kd if depth and d == depth.k] + ci
                                                 + [d for d in kd if not depth or d != depth.k]), (channels, Ci, *kernel)), 1))
            operands = {"src": x.name, "weight": y.name}
            attrs = {"kernel": list(kernel), **geometry}
            channel = np.broadcast_to(np.arange(channels).reshape(1, -1, 1, 1), shape)
            sums = lambda f: self._weight_sums(y, y.shape, (0,), f, channels)
        else:
            y = self.reshape(wperm(group + kd + ci + co), (G, kernel[0] * kernel[1], Ci, Co))
            y = self.reshape(wide(y, 2), (G, K, Co) if group else (K, Co))
            y = self.mat(y)
            if group:
                kind, got, shape = "grouped_conv2d", group + batch + os + co, (G, N * Ho * Wo, Co)
                x = self.mat(x)
                operands = {"ifm": x.name, "weight": y.name}
                attrs = {"kernel": [*kernel, Cw, Co], **geometry}
                channel = np.broadcast_to(np.arange(channels).reshape(G, 1, Co), shape)
                sums = lambda f: self._weight_sums(y, y.shape, (0, 2), f, channels)
            else:
                kind, got, shape = "conv2d", batch + os + co, (N * Ho * Wo, Co)
                x = self.mat(self.reshape(x, (N, H, W, Cw)))
                operands = {"ifm": x.name, "weight": None}
                attrs = {"kernel": [*kernel, Cw, Co], **geometry, "layout": "nhwc", "epilogue": []}
                channel = np.broadcast_to(np.arange(Co).reshape(1, Co), shape)
                sums = lambda f: self._weight_sums(y, y.shape, (1,), f, channels)
        if self.p.tensors[y.name].role == "input" and y.name != x.name:
            self.p.tensors[y.name].role = "weight"
        ch = channel.reshape(ext(got)).transpose([got.index(d) for d in om])

        # Constant terms of the centring, and the initial value.
        rows = sums(beta_x) if beta_x else []
        const = S.signed(tap_const * taps + sum(v.const for v in rows if v.const is not None), 32)
        rows = tuple(v for v in rows if v.const is None) + ((Val((channels,), "i32", const=const),) if const else ())
        fused_raw = kind == "conv2d" or bool(rows)              # raw exits which may carry a bias
        full = ()
        if init.const != 0:
            b = self._channel_bias(layer.init_value, om, om, layer.ext, ch, channels)
            rows, full = (rows + (b,), full) if b is not None else (rows, (init,))
        own = 0 if init.const == 0 or full else 1               # the last of `rows` is the initial value
        root = State(ch)
        res = op.results[0]
        found = self.exits(op, res, root, channels) or [(res, root)]

        # Raw exits: at most one accumulator value, the most reduced one the uses agree on.
        raws = [(v, st) for v, st in found if st.gains is None]
        ident = lambda st: (tuple(map(id, st.bias)), tuple(map(id, st.full)))
        late = False                                            # add the initial value by a separate operation
        if raws:
            keep = len({ident(st) for _, st in raws}) == 1 and not raws[0][1].full and \
                not (raws[0][1].bias and (full or kind != "conv2d" and not fused_raw))
            if not keep:
                raws = [(res, root)]
            late = bool(full or own and not fused_raw)
        jobs = [(st, [(v, st)]) for v, st in found if st.gains is not None]
        jobs = ([(raws[0][1], raws)] if raws else []) + jobs
        shared = kind == "conv2d" and (len(jobs) > 1 or any(isinstance(st.gains, Live) for st, _ in jobs))
        if kind == "conv2d":
            operands["weight"] = self._pack(y.name)
            kind = "conv2d_shared" if shared else kind
        lo, hi = K * -16384, K * 16384
        seeds: dict = {}
        for st, values in jobs:
            raw = st.gains is None
            r, f = rows + st.bias, full + st.full
            if raw and late:
                r, f = (rows[:-1] if own else rows) + (() if not fused_raw else st.bias), ()
            at, use, dtype = dict(attrs), dict(operands), "i32"
            bound = (lo, hi)
            if r or f:
                b = self._seed(seeds, r, f, om, got, shape, kind, G, Co)
                use["bias"] = at["bias"] = b.name
                at["epilogue"] = ["bias_add"]
                q = self.range.get(b.name, (-(1 << 31), (1 << 31) - 1))
                bound = lo + q[0], hi + q[1]
            if not raw:
                dtype = at["output_dtype"] = "i8"
                at["epilogue"] = at.get("epilogue", []) + ["relu"] * st.relu
                if isinstance(st.gains, Live):
                    use["gain"], at["gain_by_channel"] = ir.arg_name(st.gains.value), st.gains.by_channel
                else:
                    at["epilogue"].append("acc_scale")
                    if len(set(st.gains)) == 1:
                        at["acc_scale"] = st.gains[0]
                    else:
                        at["acc_scale_by_column"] = st.gains
            n = use["dst"] = self.temp(shape, dtype)
            if raw:
                self.range[n] = (max(bound[0], -(1 << 31)), min(bound[1], (1 << 31) - 1))
            self.emit(kind, use, at, persist=self._spelled(kind, use, at, x, y, n, Ho, Wo))
            v = self.permute(self.reshape(Val(shape, dtype, n), ext(got)), [got.index(d) for d in om])
            if raw and late:
                v = self.add_init(v, init)
            for value, s in values:
                self.settle(value, s, v)

    def _seed(self, cache, rows, full, om, got, shape, kind, G, Co) -> Val:
        """One i32 tensor holding the sum of per-channel rows, or of the result's own layout with `full`."""
        key = (tuple(map(id, rows)), tuple(map(id, full)))
        if key in cache:
            return cache[key]
        const = S.signed(sum(b.const for b in rows if b.const is not None), 32)
        rows = [self.mat(b) for b in rows if b.const is None]
        if full:
            self.exact = False                                  # commands state a bias per channel only
            full = [self.mat(self.reshape(self.permute(b, [om.index(d) for d in got]), shape)) for b in full]
            at = {"depthwise_conv2d": (1, G * Co, 1, 1), "grouped_conv2d": (G, 1, Co)}.get(kind, (1, Co))
            rows = full + [self.mat(self._through(self.mat(self.reshape(b, at)), ("repeat", tuple(n // m for n, m in zip(shape, at))), shape))
                           for b in rows]
        if not rows:
            b = self.mat(Val((G * Co,), "i32", const=const))
        elif len(rows) == 1 and not const:
            b = rows[0]
        else:
            b = self.map([(1, b.name) for b in rows], const, False, rows[0].shape, "i32")
        if self.p.tensors[b.name].role in ("input", "weight"):
            self.p.tensors[b.name].role = "bias"
        cache[key] = b
        return b

    def _pack(self, w) -> str:
        if w not in self.packed:
            h = w + "_res"
            while h in self.p.tensors or h in self.packed.values():
                h += "_"
            self.emit("res_pack", {"src": w, "dst": h}, {"layout": "packed_rhs"})
            self.packed[w] = h
        return self.packed[w]

    def _spelled(self, kind, operands, attrs, x, y, dst, Ho, Wo):
        """Commands stating an internal kind: None when the operation is its own command."""
        if kind == "conv2d":
            return None
        if kind == "conv2d_shared" and "gain" not in operands:
            return [{"opcode": "CONV2D", "operands": dict(operands), "attributes": dict(attrs)}]
        if kind == "conv2d_shared":
            self.exact = False                  # no command takes a run-time multiplier
            return []
        if attrs.get("epilogue") or "gain" in operands:
            self.exact = False                  # these commands have no fused readout; state the whole kernel
            return []
        if kind == "depthwise_conv2d" and self.p.tensors[y.name].shape[1] == 1 and \
                self.p.tensors[y.name].shape[0] == self.p.tensors[x.name].shape[1]:
            return None
        # Batched contraction of the explicit image-to-column gather.
        recs = []

        def rec(opcode, ops, shape, dtype, out=None, **at):
            n = out or self.temp(shape, dtype, "gather")
            recs.append({"opcode": opcode, "operands": {**ops, "dst": n}, "attributes": {**at, "output_dtype": dtype}})
            return n
        (kh, kw), (sh, sw), (dh, dw), (pt, pl, pb, pr) = attrs["kernel"][:2], attrs["stride"], attrs["dilation"], attrs["padding"]
        ts, src, wt = self.p.tensors, x.name, y.name
        if kind == "depthwise_conv2d":
            (N, planes, H, W), (outs, Ci, _, _) = ts[src].shape, ts[wt].shape
            G = planes // Ci
            Co = outs // G
            src = rec("MOVEMENT", {"src": src}, (N, G, Ci, H, W), "i8", form="reshape")
            src = rec("MOVEMENT", {"src": src}, (G, N, H, W, Ci), "i8", form="permute", perm=[1, 0, 3, 4, 2])
            wt = rec("MOVEMENT", {"src": wt}, (G, Co, Ci, kh * kw), "i8", form="reshape")
            wt = rec("MOVEMENT", {"src": wt}, (G, kh * kw, Ci, Co), "i8", form="permute", perm=[0, 3, 2, 1])
            wt = rec("MOVEMENT", {"src": wt}, (G, kh * kw * Ci, Co), "i8", form="reshape")
        else:
            (G, N, H, W, Ci), Co = ts[src].shape, ts[wt].shape[2]
        if any(attrs["padding"]):
            H, W = H + pt + pb, W + pl + pr
            src = rec("MOVEMENT", {"src": src}, (G, N, H, W, Ci), "i8", form="pad", low=[0, 0, pt, pl, 0],
                      high=[0, 0, pb, pr, 0], mode="constant", value_code=0)
        st = row_major((G, N, H, W, Ci))
        sizes = [G, N, Ho, Wo, kh, kw, Ci]
        src = rec("MOVEMENT", {"src": src}, sizes, "i8", form="as_strided", sizes=sizes, storage_offset=0,
                  strides=[st[0], st[1], sh * st[2], sw * st[3], dh * st[2], dw * st[3], 1])
        P = N * Ho * Wo
        src = rec("MOVEMENT", {"src": src}, (G, P, kh * kw * Ci), "i8", form="reshape")
        if kind == "grouped_conv2d":
            rec("BATCHED_MATMUL", {"a": src, "w": wt}, None, "i32", dst)
            return recs
        y = rec("BATCHED_MATMUL", {"a": src, "w": wt}, (G, P, Co), "i32")
        y = rec("MOVEMENT", {"src": y}, (G, N, Ho, Wo, Co), "i32", form="reshape")
        y = rec("MOVEMENT", {"src": y}, (N, G, Co, Ho, Wo), "i32", form="permute", perm=[1, 0, 4, 2, 3])
        rec("MOVEMENT", {"src": y}, None, "i32", dst, form="reshape")
        return recs

    # ---- pooling -------------------------------------------------------------------------------
    def pool(self, layer: Layer, x, weight, beta):
        """Exits of  init + sum over the window of weight * x + beta."""
        op, om, plain, spaces, init = layer.op, layer.om, layer.plain, layer.spaces, layer.init
        extents = layer.ext
        lacks = [d for d in om if d not in plain and all(d != s.o for s in spaces)]
        unread = [d for d in range(len(extents)) if d not in om and d not in plain and all(d != s.k for s in spaces)]
        times_all = prod(extents[d] for d in range(len(extents)) if d not in om)
        res = op.results[0]
        size = [extents[d] for d in om]
        simple = lambda st: not st.full and all(b.const is not None for b in st.bias) and \
            (st.gains is None or isinstance(st.gains, Live) and not st.gains.by_channel or
             not isinstance(st.gains, Live) and len(set(st.gains)) == 1)
        root = State(np.zeros(size, np.int64))
        found = self.exits(op, res, root, 1) or [(res, root)]
        count = lambda q: sum(st.gains is not None for _, st in q)
        best = None
        if weight and -128 <= weight <= 127 and not unread and len(spaces) <= 3:
            if lacks:
                best = lacks
            elif init.const is None or not all(simple(st) for _, st in found):
                best = []
            for d in [d for d in om if d in plain]:             # a dimension with its own bias or multiplier
                labels = self._spread(np.arange(extents[d]), (d,), om, extents)
                q = self.exits(op, res, State(labels), extents[d])
                if q and count(q) > count(found) or best == [] and count(q or []):
                    found, best = q, [d]
        if best is not None and (lacks or count(found)):
            # A depthwise convolution with constant weights has per-channel exits.
            wm = tuple(best) + tuple(d for d in plain if d not in om) + tuple(s.k for s in spaces if s.k is not None)
            self.convolution(layer, x, Val(tuple(extents[d] for d in wm), "i8", const=weight), wm, 0, 0, beta)
            return
        if lacks:
            raise Decline("a window sum repeated along a dimension its image lacks", ir.op_name(op))
        axis_dim = {a: d for d, a in plain.items()}
        windowed = {s.axis: s for s in spaces}
        for d, a in plain.items():
            if d not in om:                                     # a dimension summed completely
                windowed[a] = Space(a, None, d, 1, 1, 0, 1, extents[d])
        times = prod(s.size for s in windowed.values())
        weight *= times_all // times                            # loops the image does not read repeat the sum
        rank = len(x.shape)
        # The window form pads both sides alike and by at most half a kernel; other margins are materialized.
        low, high = [0] * rank, [0] * rank
        for a, s in windowed.items():
            p = s.pad[0]
            n = x.shape[a] + 2 * p - s.d * (s.size - 1) - 1
            if s.pad[1] > p or 2 * p > s.size or n < 0 or n // s.s + 1 != s.n:
                low[a], high[a] = s.pad
                s.pad = (0, 0)
        if any(low + high):
            x = self.result("movement", {"src": self.mat(x).name},
                            {"form": "pad", "low": low, "high": high, "mode": "constant", "value_code": 0, "output_dtype": "i8"},
                            [a + b + c for a, b, c in zip(x.shape, low, high)], "i8")
        kept = [a for a in range(rank) if a not in windowed]
        slid = sorted(windowed)
        if rank >= 3 and kept == [0, rank - 1]:
            layout, order, lead = "nhwc", list(range(rank)), None
        else:
            layout, order = "nchw", kept + slid
            lead = kept if len(kept) == 2 else None
        x = self.permute(x, order)
        if layout == "nchw" and lead is None:                   # exactly [N, C, *spatial]
            x = self.reshape(x, (1, prod(x.shape[:len(kept)]), *x.shape[len(kept):]))
        ss = [windowed[a] for a in slid]
        middle = tuple(s.n for s in ss)
        shape = (x.shape[0], *middle, x.shape[-1]) if layout == "nhwc" else (*x.shape[:2], *middle)
        got = [axis_dim[a] if a not in windowed else windowed[a].o for a in order]
        got = [d for d in got if d is not None]
        ext = [extents[d] for d in got]
        total = S.signed(beta * times_all, 32)
        base = {"mode": "window", "kernel": [s.size for s in ss], "stride": [s.s for s in ss], "padding": [s.pad[0] for s in ss],
                "count_include_pad": True, "divisor_override": 1, "layout": layout, "readout_scale": 1.0,
                "output_dtype": "i32"}
        x = self.mat(x)
        finals = [(v, st) for v, st in found if st.gains is not None and weight == 1 and init.const is not None and simple(st)]
        raw = len(finals) < len(found)
        for v, st in ([(res, root)] if raw else []) + finals:
            attrs, operands, dtype = dict(base), {"src": x.name}, "i32"
            if st.gains is not None:
                dtype = attrs["output_dtype"] = "i8"
                seed = S.signed(total + init.const + sum(b.const for b in st.bias), 32)
                if isinstance(st.gains, Live):
                    operands["gain"] = attrs["live_scale"] = ir.arg_name(st.gains.value)
                    attrs.update(relu=st.relu, seed=seed)
                    self.exact = False
                else:
                    self._pool_readout(attrs, st.gains[0], st.relu, times, seed)
            n = operands["dst"] = self.temp(shape, dtype)
            persist = None if "live_scale" not in attrs and "f32_scale" not in attrs else []
            if any(s.d > 1 for s in ss):
                persist = self._gathered(x, n, ss, layout, attrs) if persist is None else []
                attrs["dilation"] = [s.d for s in ss]
            self.emit("window_sum", operands, attrs, persist=persist)
            if dtype == "i32":
                self.bounded(n, times * -128, times * 127)
            r = self.permute(self.reshape(Val(shape, dtype, n), ext), [got.index(d) for d in om])
            if st.gains is None:
                if weight != 1 or total:
                    r = self._scaled(r, weight, total)
                if init.const != 0:
                    r = self.add_init(r, init)
            self.settle(v, st, r)

    def _scaled(self, r: Val, weight, const) -> Val:
        if not weight:
            return Val(r.shape, "i32", const=const)
        if abs(weight) > 1 << 20:
            raise Decline(f"window weight {weight}", "linalg.generic")
        return self.map([(weight, self.mat(r).name)], const, False, r.shape, "i32")

    def _pool_readout(self, attrs, gain, relu, times, seed):
        """The source multiplies in binary32; the command rounds the exact product.  Prove them equal, or keep the
        binary32 readout and state the program as one kernel."""
        m = np.arange(-128 * times, 127 * times + 1) if times <= 1 << 14 else None
        if gain > 0 and m is not None and seed == 0:
            q = Fraction(gain)
            source = exact_scale.device_output(m, np.float32(gain), relu)
            exact = exact_scale.source_output(m, q.numerator, q.denominator, 0, 0 if relu else -128, 127)
            if np.array_equal(source, exact):
                attrs["readout_scale"] = gain
                if relu:
                    attrs["quant_min"] = 0
                return
        attrs.update(f32_scale=gain, relu=relu, seed=seed)
        self.exact = False

    def _gathered(self, x, dst, ss, layout, attrs):
        """A dilated window as an explicit gather and a sum over its taps."""
        shape, step = x.shape, row_major(x.shape)
        first = 1 if layout == "nhwc" else 2
        pads = [s.pad[0] for s in ss]
        recs, src = [], x.name

        def rec(opcode, shape, dtype, out=None, **at):
            n = out or self.temp(shape, dtype, "gather")
            recs.append({"opcode": opcode, "operands": {"src": src, "dst": n}, "attributes": {**at, "output_dtype": dtype}})
            return n
        if any(pads):
            full = [0] * len(shape)
            full[first:first + len(ss)] = pads
            shape = tuple(a + 2 * b for a, b in zip(shape, full))
            src = rec("MOVEMENT", shape, "i8", form="pad", low=full, high=full, mode="constant", value_code=0)
            step = row_major(shape)
        lead, sizes, strides = list(range(first)), [], []
        for a in range(len(shape)):
            s = ss[a - first] if first <= a < first + len(ss) else None
            sizes.append(shape[a] if s is None else s.n)
            strides.append(step[a] if s is None else step[a] * s.s)
        sizes += [s.size for s in ss]
        strides += [step[first + i] * s.d for i, s in enumerate(ss)]
        src = rec("MOVEMENT", sizes, "i8", form="as_strided", sizes=sizes, strides=strides, storage_offset=0)
        dims = list(range(len(shape), len(sizes)))
        at = {k: attrs[k] for k in ("readout_scale", "quant_min") if k in attrs}
        kept = tuple(sizes[:len(shape)]) + (1,) * len(ss)
        out = attrs["output_dtype"]
        src = rec("WINDOW_SUM", kept, out, mode="reduce", dims=dims, average=False, layout="nchw", **at)
        rec("MOVEMENT", None, out, dst, form="reshape")
        return recs


def _positions(e) -> set:
    return {e[1]} if e[0] == "arg" else set() if e[0] == "lit" else {p for x in e[2:] for p in _positions(x)}


def _rename(e, to):
    if e[0] == "arg":
        return ("arg", to.get(e[1], e[1]), e[2])
    if e[0] == "lit":
        return e
    return e[:2] + tuple(_rename(x, to) for x in e[2:])


def _static(op, key):
    a = ir.attr(op, key)
    v = [] if a is None else [int(x) for x in a.get_values()]
    if any(x <= -(1 << 62) for x in v):
        raise NotMine(f"{ir.op_name(op)} with a run-time extent")
    return v


def is_window(op) -> bool:
    """A reduction with a composite subscript: on an input (gather) or on its result (scatter)."""
    if ir.op_name(op) != "linalg.generic" or not any("reduction" in str(i.data) for i in op.iterator_types.data):
        return False
    return any(not isinstance(e, (AffineDimExpr, AffineConstantExpr))
               for m in op.indexing_maps.data for e in m.data.results)


def match(func, text):
    if not any(is_window(o) for o in ir.body_ops(func)):
        return None
    try:
        return ConvBuilder(func, text).run()
    except (NotMine, S.Unsupported):
        return None
