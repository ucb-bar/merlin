"""One integer contraction whose operands, result or zero points int8 x int8 -> int32 cannot state.

    out + (ext(a) + a0) * (ext(b) + b0)     summed over any index set, modulo the result width

The scalar body is evaluated as an exact integer expression with intervals: a source operation which can wrap in
a type narrower than the result, and whose wrapped value is then widened, is not this form.  Everything else
(plain int8 -> int32 products, chains, exits) is left to the other matchers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from xdsl.dialects import arith
from xdsl.dialects.builtin import AffineMapAttr, IntegerType, TensorType
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.builder import Builder
from xdsl.ir import Block
from xdsl.ir.affine import AffineDimExpr, AffineMap

from ..program import Op, Program
from ..wholeprog import bind_single_task
from . import ir, named
from . import scalar as S

PRIORITY = 58
_TYPES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8}


# ---- linalg.quantized_matmul and quantized_batch_matmul ---------------------------------------------
def _quantized(name, operands, results, attrs):
    """out + (sext(a) - a_zp) * (sext(b) - b_zp); the zero points are the scalar operands 2 and 3."""
    if len(operands) != 5 or len(results) != 1 or not all(isinstance(operands[i].type, TensorType) for i in (0, 1, 4)):
        raise ValueError(f"linalg.{name} takes two tensors, two zero points and one tensor initial value")
    dims = named.MAPS["batch_matmul" if "batch" in name else "matmul"]
    rank = 1 + max(d for m in dims for d in m)
    if any(len(operands[i].type.get_shape()) != len(m) for i, m in zip((0, 1, 4), dims)) or results[0] != operands[4].type:
        raise ValueError(f"linalg.{name}: operand ranks or result type")
    maps = [AffineMap(rank, 0, tuple(AffineDimExpr(i) for i in m)) for m in (dims[0], dims[1], (), (), dims[2])]
    types = [x.type.element_type if isinstance(x.type, TensorType) else x.type for x in operands]
    out = types[4]
    if not all(isinstance(t, IntegerType) and t.width.data <= out.width.data for t in types):
        raise ValueError(f"linalg.{name}: integer element types no wider than the result")

    @Builder.implicit_region(types)
    def body(args):
        cast = lambda x: x if x.type == out else arith.ExtSIOp(x, out).results[0]
        a, b = (arith.SubiOp(cast(args[i]), cast(args[i + 2])).results[0] for i in (0, 1))
        YieldOp(arith.AddiOp(args[4], arith.MuliOp(a, b).results[0]).results[0])
    kept = set(dims[2])
    iters = [IteratorTypeAttr.parallel() if d in kept else IteratorTypeAttr.reduction() for d in range(rank)]
    g = GenericOp(operands[:4], operands[4:], body, [AffineMapAttr(m) for m in maps], iters, results)
    g.attributes.update({k: v for k, v in attrs.items() if k not in named._DROP})
    return g


for _n in ("quantized_matmul", "quantized_batch_matmul"):
    named.EXTRA.setdefault(_n, _quantized)


# ---- scalar body ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class V:
    """An integer value: `exact`, or congruent to the actual one modulo 2^mod.  factors: () for a constant, one
    (argument, signed, offset) for a widened operand plus constant, two for a product."""
    factors: tuple
    lo: int
    hi: int
    mod: int | None = None


class _No(Exception):
    pass


def _fit(v: V, w: int) -> V:
    if v.mod is None and -(1 << w - 1) <= v.lo and v.hi < 1 << w - 1:
        return v
    return replace(v, mod=min(w, v.mod or w))


def _value(e) -> V:
    w = S.width(e.type)
    if e.op == "const":
        return V((), int(e.value), int(e.value))
    if e.op == "arg" and isinstance(e.value, int):
        return V(((e.value, True, 0),), -(1 << w - 1), (1 << w - 1) - 1)
    if e.op not in ("arith.extsi", "arith.extui", "arith.trunci", "arith.addi", "arith.subi", "arith.muli"):
        raise _No
    x = [_value(a) for a in e.args]
    a = x[0]
    if e.op == "arith.trunci":
        return _fit(a, w)
    if e.op in ("arith.extsi", "arith.extui"):
        if a.mod is not None:
            raise _No
        if e.op == "arith.extsi" or a.lo >= 0:
            return a
        if e.args[0].op != "arg":
            raise _No
        return V(((a.factors[0][0], False, 0),), 0, (1 << S.width(e.args[0].type)) - 1)
    b = x[1]
    mod = min((v.mod for v in x if v.mod is not None), default=None)
    if e.op == "arith.muli":
        if len(a.factors) != 1 or len(b.factors) != 1:
            raise _No
        ends = [p * q for p in (a.lo, a.hi) for q in (b.lo, b.hi)]
        return _fit(V(a.factors + b.factors, min(ends), max(ends), mod), w)
    if e.op == "arith.addi" and not a.factors:
        a, b = b, a
    if b.factors or len(a.factors) != 1 or b.mod is not None:
        raise _No
    c = b.lo if e.op == "arith.addi" else -b.lo
    i, sign, offset = a.factors[0]
    return _fit(V(((i, sign, offset + c),), a.lo + c, a.hi + c, mod), w)


def _product(g: S.Struct, bits: int):
    """The two factors of  out + factor * factor."""
    e, out = g.yields[0], len(g.ins)
    if e.op != "arith.addi" or len(e.args) != 2:
        return None
    own = [a.op == "arg" and a.value == out for a in e.args]
    if own.count(True) != 1:
        return None
    try:
        v = _value(e.args[own.index(False)])
    except _No:
        return None
    if len(v.factors) != 2 or v.mod is not None and v.mod < bits:
        return None
    if v.factors[0][0] == v.factors[1][0] or any(f[0] >= out for f in v.factors):
        return None
    return v.factors


def _unbound(op):
    """structured(op) with splat tensor operands kept as operands."""
    g = S.structured(op)
    if g is None or ir.op_name(op) != "linalg.generic" or len(g.outs) != 1:
        return None
    bound = {}
    for i, a in enumerate(op.regions[0].blocks[0].args):
        s = None if i >= len(g.ins) or isinstance(g.ins[i].type, TensorType) and g.maps[i] else S.splat(g.ins[i])
        bound[a] = s if s is not None else S.E("arg", str(a.type), value=i)
    return replace(g, yields=S._body(op.regions[0].blocks[0], bound))


def _literal(v):
    """(numpy array in signed stored values) of a constant tensor, else None"""
    d, e = ir.dtype(v.type), S.splat(v)
    if e is not None and e.op == "const":
        return np.full(ir.shape(v.type), int(e.value), np.int64)
    lit = S.dense(v)
    if lit is None:
        return None
    w = 8 * _TYPES[d]
    return np.array([S.signed(int(x), w) for x in lit[2]], np.int64).reshape(lit[0])


def match(func, text):
    ops = [o for o in ir.body_ops(func) if ir.op_name(o) not in ("arith.constant", "tensor.empty", "linalg.fill", "tensor.splat")]
    rets = ir.returned(func)
    if len(ops) != 1 or len(rets) != 1 or rets[0].owner is not ops[0]:
        return None
    g = _unbound(ops[0])
    if g is None or ir.dtype(rets[0].type) not in _TYPES:
        return None
    bits = 8 * _TYPES[ir.dtype(rets[0].type)]
    factors = _product(g, bits)
    if factors is None:
        return None
    use = [(g.ins[i], g.maps[i], ir.dtype(g.ins[i].type), sign, offset) for i, sign, offset in factors]
    if any(t not in _TYPES for _, _, t, _, _ in use):
        return None
    if bits == 32 and all(t == "i8" and sign and not offset for _, _, t, sign, offset in use):
        return None                                                 # the ordinary device contraction
    om = g.maps[len(g.ins)]
    maps = [use[0][1], use[1][1], om]
    if any(None in m or len(set(m)) != len(m) for m in maps):
        return None
    ma, mb, mo = map(set, maps)
    for d in range(len(g.extents)):
        reads = (d in ma) + (d in mb)
        if g.extents[d] < 1 or g.iterators[d] != ("parallel" if d in mo else "reduction") or not reads or \
                (d not in mo and reads == 1 and g.extents[d] != 1):
            return None
    dims = (tuple(d for d in om if d in ma and d in mb), tuple(d for d in om if d in ma and d not in mb),
            tuple(d for d in om if d in mb and d not in ma), tuple(d for d in maps[0] if d not in mo))
    if any(d not in mo and d not in ma for d in mb):                # a unit dimension summed over b alone
        dims = (*dims[:3], dims[3] + tuple(d for d in maps[1] if d not in mo and d not in ma))
    extents = tuple(g.extents)

    p = Program("linalg", source_text=text)
    names = {}
    for a in func.body.block.args:
        if ir.dtype(a.type) not in _TYPES:
            return None
        names[a] = ir.arg_name(a)
        p.add(names[a], ir.shape(a.type), ir.dtype(a.type), "input")
    operands, attrs = {}, {"extents": extents, "dims": dims, "out_dims": tuple(om), "bits": bits, "init": 0, "init_dims": ()}
    for key, (v, m, t, sign, offset) in zip("ab", use):
        data = None if isinstance(v.owner, Block) else _literal(v)
        if isinstance(v.owner, Block):
            operands[key] = names[v]
        elif data is None:
            return None
        attrs[key] = {"dims": _own(m, dims, key), "bytes": _TYPES[t], "signed": sign, "offset": offset, "data": data}
    start = g.outs[0]
    if isinstance(start.owner, Block):
        operands["init"], attrs["init_dims"] = names[start], tuple(om)
    else:
        lit = _literal(start) if not S.is_empty(start) else None
        if lit is None:
            return None                                             # an undefined or computed initial value
        if (lit == lit.flat[0]).all():
            attrs["init"] = int(lit.flat[0])
        else:
            attrs["init"], attrs["init_dims"] = lit.astype(f"<i{bits // 8}").tobytes(), tuple(om)
    dst = rets[0].name_hint or "Y0"
    while dst in p.tensors:
        dst += "_"
    p.add(dst, ir.shape(rets[0].type), ir.dtype(rets[0].type), "output")
    p.outputs.append(dst)
    p.ops.append(Op("wide_contraction", {**operands, "dst": dst}, attrs, (), []))
    return bind_single_task(p, func)


def _own(m, dims, key):
    """The stored axes; a unit loop dimension the operand does not read is appended (stride irrelevant)."""
    want = (*dims[0], *dims[1 if key == "a" else 2], *dims[3])
    return (*m, *(d for d in want if d not in m))
