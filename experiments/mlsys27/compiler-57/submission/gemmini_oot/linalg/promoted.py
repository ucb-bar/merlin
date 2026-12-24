"""Native binary32 arithmetic on one integer tensor -> one `promoted_map` operation (promote.py).

Admitted: parallel elementwise operations, fused, whose only live operand is one i1, int8 or i32 function argument in
row-major order, all else being literals.  int8: any body with a determined f32 word on each of the 256 codes; an i1 is
stored as the byte 0 or 1.  i32:
the RNE conversion of a x + b, then additions of, and products and quotients by, any literals.  The function may
depend on the element's position (vector body and scalar tail of one source loop).  A result which can be a NaN of
arithmetic declines: the source leaves its word open.
"""
from __future__ import annotations

import numpy as np
from xdsl.ir import Block

from .. import promote
from ..planes import Circuit
from ..program import DTYPE_BYTES, Op, Program
from ..wholeprog import bind_single_task
from . import ir
from . import native_float as nf
from . import scalar as S

PRIORITY = 90            # integer arithmetic which leaves in f32 belongs to no other device matcher
_VIEWS = ("tensor.expand_shape", "tensor.collapse_shape", "tensor.cast")
_LIVE = {"i1": nf.Known("i1", np.arange(-128, 128) & 1), "i8": nf.Known("i8", np.arange(-128, 128)), "i32": nf.LiveInt()}


def element(v, func, live: list, leaves: dict, evaluate):
    """Element value of a tensor in the row-major order of the result, or nf.UNUSABLE.

    The live argument is appended to `live`; leaves: its value by dtype; evaluate(body, operand values, extents)."""
    while not isinstance(v.owner, Block) and ir.op_name(v.owner) in _VIEWS:
        v = v.owner.operands[0]
    if isinstance(v.owner, Block):
        t = ir.dtype(v.type)
        if v not in func.body.block.args or t not in leaves or (live and live[0] is not v):
            return nf.UNUSABLE
        live[:] = [v]
        return leaves[t]
    s = S.splat(v)
    if s is not None:
        return evaluate(s, {}, ())
    g = S.structured(v.owner)
    if g is None or not g.parallel or not g.yields:
        return nf.UNUSABLE
    ident, args = tuple(range(len(g.iterators))), {}
    which = v.owner.results.index(v)
    if tuple(g.extents) != ir.shape(v.type) or g.maps[len(g.ins) + which] != ident:
        return nf.UNUSABLE
    e = g.yields[which]
    for i in g.used(e):
        if not isinstance(i, int) or g.maps[i] != ident:
            return nf.UNUSABLE
        args[i] = element((*g.ins, *g.outs)[i], func, live, leaves, evaluate)
        if isinstance(args[i], nf.At):            # its shape is another operation's
            return nf.UNUSABLE
    return evaluate(e, args, tuple(g.extents))


def program(func, text, live, kind, src, attrs) -> Program:
    """One operation from the live argument, its operand `src`, to the result."""
    p = Program("linalg", source_text=text)
    for a in func.body.block.args:
        t = ir.dtype(a.type)
        p.add(ir.arg_name(a), ir.shape(a.type), "i8" if t == "i1" else t, "input")    # command buffers have no i1
    out = ir.returned(func)[0]
    dst = out.name_hint or "Y0"
    while dst in p.tensors:
        dst += "_"
    p.add(dst, ir.shape(out.type), ir.dtype(out.type), "output")
    p.outputs.append(dst)
    p.ops.append(Op(kind, {src: ir.arg_name(live[0]), "dst": dst}, attrs, (), []))
    return bind_single_task(p, func)


def _planes(c, value):
    if isinstance(value, nf.Chain):
        return promote.chain(c, value)
    if not isinstance(value, nf.Known) or value.type != "f32" or value.vague.any():
        return None
    if not value.data.ndim:
        return [int(nf.S.signed(value.data >> 8 * i, 8)) for i in range(4)]
    return promote.table(c, value.data)


def match(func, text):
    rets = ir.returned(func)
    if len(rets) != 1 or ir.dtype(rets[0].type) != "f32" or isinstance(rets[0].owner, Block):
        return None
    live: list = []
    value = element(rets[0], func, live, _LIVE, nf.evaluate)
    if not live:
        return None
    c, cases, arms = Circuit(), nf.cases(value), []
    for _ in range(DTYPE_BYTES[ir.dtype(live[0].type)]):
        c.input()
    for _, v in cases:
        arms.append(_planes(c, v))
        if arms[-1] is None:
            return None
    which = None if len(cases) == 1 else np.argmax([mask for mask, _ in cases], axis=0)
    return program(func, text, live, "promoted_map", "src", {"circuit": c, "arms": arms, "which": which})
