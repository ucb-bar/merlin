"""Pool in the integer type a program widened its values from.

A frontend without a byte pool captures ``trunc(max_pool(extend(x)))``. Sign extension keeps order, so the pool of
``x`` picks the same elements while it reads and writes a quarter of the bytes.
"""

from __future__ import annotations

from typing import Any

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import IntegerAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter


def _casts(op, kind) -> bool:
    """Whether ``op`` applies only the scalar cast ``kind`` to each element."""
    if not isinstance(op, GenericOp) or len(op.inputs) != 1 or len(op.body.block.ops) != 2:
        return False
    cast, end = op.body.block.ops
    return (isinstance(cast, kind) and cast.operands[0] is op.body.block.args[0]
            and list(end.operands) == list(cast.results)
            and all(attr.data == AffineMap.identity(len(op.iterator_types)) for attr in op.indexing_maps))


def narrow_max_pools(function: Any) -> int:
    from merlin.compiler.discovery.convolution_window import max_pool

    count = 0
    for cast in tuple(function.body.block.ops):
        if not _casts(cast, arith.TruncIOp):
            continue
        pool, narrow = cast.inputs[0].owner, cast.results[0].type.element_type
        lowest = -(1 << narrow.width.data - 1)
        extend = found[0].owner if (found := max_pool(pool, lowest)) else None
        if not _casts(extend, arith.ExtSIOp) or extend.inputs[0].type.element_type != narrow:
            continue
        low = arith.ConstantOp(IntegerAttr(lowest, narrow))
        start = tensor.SplatOp(low.result, [], cast.results[0].type)
        ops, source = [low, start], extend.inputs[0]
        if isinstance(pad := pool.inputs[0].owner, tensor.InsertSliceOp):
            around = tensor.SplatOp(low.result, [], TensorType(narrow, pad.dest.type.get_shape()))
            pad = tensor.InsertSliceOp.from_static_parameters(source, around.result, pad.static_offsets.get_values(),
                                                              pad.static_sizes.get_values())
            ops, source = [*ops, around, pad], pad.result
        body = Block(arg_types=[narrow, pool.body.block.args[1].type, narrow])
        body.add_ops([best := arith.MaxSIOp(body.args[0], body.args[2]), pool.body.block.last_op.clone(
            {pool.body.block.last_op.operands[0]: best.result})])
        ops.append(GenericOp([source, pool.inputs[1]], [start.result], Region(body), pool.indexing_maps,
                             pool.iterator_types, [cast.results[0].type]))
        ops[-1].attributes.update(pool.attributes)
        Rewriter.insert_op(ops, InsertPoint.before(cast))
        cast.results[0].replace_all_uses_with(ops[-1].results[0])
        count += 1
    return count
