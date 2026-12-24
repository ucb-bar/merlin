"""Native binary32 arithmetic on one integer tensor -> one `promoted_map` operation (promote.py).

Admitted: parallel elementwise operations, fused, whose only live operand is one int8 or i32 function argument in
row-major order, all else being literals.  int8: any body with a determined f32 word on each of the 256 codes.  i32:
the RNE conversion followed by exact scalings and additions of dyadic literals.  A choice by element position is
admitted when both arms are the same function (vector body and scalar tail of one source loop).
"""
from __future__ import annotations

import numpy as np
from xdsl.ir import Block

from .. import promote
from ..program import Op, Program
from ..wholeprog import bind_single_task
from . import ir
from . import native_float as nf
from . import scalar as S

PRIORITY = 90            # integer arithmetic which leaves in f32 belongs to no other device matcher
_VIEWS = ("tensor.expand_shape", "tensor.collapse_shape", "tensor.cast")
_LIVE = {"i8": lambda: nf.Known("i8", np.arange(-128, 128)), "i32": nf.LiveInt}


def _value(v, func, live: list):
    """Element value of a tensor in the row-major order of the result; the live argument is appended to `live`."""
    while not isinstance(v.owner, Block) and ir.op_name(v.owner) in _VIEWS:
        v = v.owner.operands[0]
    if isinstance(v.owner, Block):
        t = ir.dtype(v.type)
        if v not in func.body.block.args or t not in _LIVE or (live and live[0] is not v):
            return nf.UNUSABLE
        live[:] = [v]
        return _LIVE[t]()
    s = S.splat(v)
    if s is not None:
        return nf.evaluate(s, {})
    g = S.structured(v.owner)
    if g is None or not g.parallel or not g.yields:
        return nf.UNUSABLE
    ident, leaves = tuple(range(len(g.iterators))), {}
    which = v.owner.results.index(v)
    if tuple(g.extents) != ir.shape(v.type) or g.maps[len(g.ins) + which] != ident:
        return nf.UNUSABLE
    e = g.yields[which]
    for i in g.used(e):
        if not isinstance(i, int) or g.maps[i] != ident:
            return nf.UNUSABLE
        leaves[i] = _value((*g.ins, *g.outs)[i], func, live)
    return nf.evaluate(e, leaves)


def match(func, text):
    rets = ir.returned(func)
    if len(rets) != 1 or ir.dtype(rets[0].type) != "f32" or isinstance(rets[0].owner, Block):
        return None
    live: list = []
    value = _value(rets[0], func, live)
    if not live:
        return None
    if isinstance(value, nf.Chain):
        made = promote.chain_circuit(value.stages)
    elif isinstance(value, nf.Known) and value.type == "f32" and value.data.shape == (256,) and not value.vague.any():
        made = promote.table_circuit(value.data)
    else:
        return None
    if made is None:
        return None
    p = Program("linalg", source_text=text)
    names = {a: ir.arg_name(a) for a in func.body.block.args}
    for a, name in names.items():
        p.add(name, ir.shape(a.type), ir.dtype(a.type), "input")
    dst = rets[0].name_hint or "Y0"
    while dst in p.tensors:
        dst += "_"
    p.add(dst, ir.shape(rets[0].type), "f32", "output")
    p.outputs.append(dst)
    p.ops.append(Op("promoted_map", {"src": names[live[0]], "dst": dst}, {"circuit": made[0], "planes": made[1]}, (), []))
    return bind_single_task(p, func)
