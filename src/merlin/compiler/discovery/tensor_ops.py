"""Structural MLIR checks shared by indexed discovery and packing legality."""

from xdsl.dialects.builtin import NoneAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir


def generic(op, maps, loops):
    return (
        isinstance(op, GenericOp)
        and len(op.outputs) == len(op.results) == 1
        and len(op.inputs) + 1 == len(maps)
        and op.outputs[0].type == op.results[0].type
        and all(
            isinstance(v.type, TensorType) and isinstance(v.type.encoding, NoneAttr)
            for v in [*op.inputs, *op.outputs]
        )
        and [a.type for a in op.body.block.args] == [v.type.element_type for v in [*op.inputs, *op.outputs]]
        and [m.data for m in op.indexing_maps] == maps
        and [i.data.value for i in op.iterator_types] == loops
    )


def signed_extension(value):
    owner = value.owner
    if not isinstance(value.type, TensorType):
        return None
    rank = len(value.type.get_shape())
    identity = AffineMap.identity(rank)
    if not generic(owner, [identity, identity], ["parallel"] * rank):
        return None
    source = owner.inputs[0]
    if (
        ir.element_type(value.type) != "i32"
        or ir.element_type(source.type) != "i8"
        or value.type.get_shape() != source.type.get_shape()
    ):
        return None
    block = owner.body.block
    body = list(block.ops)
    if (
        [op.name for op in body] == ["arith.extsi", "linalg.yield"]
        and list(body[0].operands) == [block.args[0]]
        and list(body[1].operands) == list(body[0].results)
    ):
        return source
    return None
