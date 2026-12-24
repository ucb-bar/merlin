"""`wide_contraction`: an integer contraction outside int8 x int8 -> int32, see wide_mesh.py."""
from __future__ import annotations

from ..registry import lowers
from ..wide_mesh import Operand, emit_wide


@lowers("wide_contraction")
def _wide_contraction(cx, op):
    at = op.attrs

    def operand(key):
        o = at[key]
        name = op.operands.get(key)
        return Operand(o["dims"], o["bytes"], o["signed"], o["offset"], cx.buf(name) if name else None, o["data"])
    init = at["init"]
    if "init" in op.operands:
        init = cx.buf(op.operands["init"])
    elif isinstance(init, bytes):
        init = cx.k.const(init, "start")
    emit_wide(cx, operand("a"), operand("b"), at["extents"], at["dims"], at["out_dims"], at["bits"], cx.buf(op.dst),
              init, at["init_dims"])
