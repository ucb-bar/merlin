"""Typed signatures of source operations, used as the reason of a decline.

A decline names what had no lowering: operation, operand/result types, indexing maps, iterator kinds,
scalar body and scalar literals. Payload tensors are described by type and length only.
"""
from __future__ import annotations

from xdsl.dialects.builtin import DenseIntOrFPElementsAttr
from xdsl.ir import Operation

_SKIP = ("prov.", "m2m.", "operandSegmentSizes")


def _attr(value) -> str:
    if isinstance(value, DenseIntOrFPElementsAttr) and value.type.get_shape() and len(value) > 4:
        return f"dense<{len(value)} values> : {value.type}"
    return str(value)


def _op(op: Operation, names: dict) -> str:
    for r in op.results:
        names[r] = f"%{len(names)}"
    attrs = {**op.properties, **op.attributes}
    shown = ", ".join(f"{k}={_attr(v)}" for k, v in attrs.items() if not k.startswith(_SKIP))
    kind = op.name if op.name != "builtin.unregistered" else op.op_name.data
    text = " ".join(names[r] for r in op.results) + ("=" if op.results else "") + kind
    text += "(" + ",".join(names.get(o, "?") for o in op.operands) + ")"
    if shown:
        text += "{" + shown + "}"
    if op.results:
        text += ":" + ",".join(str(r.type) for r in op.results)
    for region in op.regions:
        for block in region.blocks:
            for a in block.args:
                names[a] = f"%{len(names)}"
            text += "[" + ",".join(f"{names[a]}:{a.type}" for a in block.args) + "| "
            text += "; ".join(_op(o, names) for o in block.ops) + "]"
    return text


def function_signature(func) -> str:
    names: dict = {}
    block = func.body.block
    for a in block.args:
        names[a] = f"%{len(names)}"
    head = ",".join(f"{names[a]}:{a.type}" for a in block.args)
    return f"({head}) " + "; ".join(_op(o, names) for o in block.ops)


def origins(func) -> str:
    seen = []
    for op in func.walk():
        v = op.attributes.get("prov.aten")
        if v is not None and str(v) not in seen:
            seen.append(str(v))
    return ",".join(seen)
