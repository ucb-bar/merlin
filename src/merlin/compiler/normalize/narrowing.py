"""Compute in the narrow type a program widened its values from.

A frontend without a byte pool captures ``trunc(max_pool(extend(x)))``. Sign extension keeps order, so the pool of
``x`` picks the same elements while it reads and writes a quarter of the bytes. In the same way, a matmul that the backend
takes gets ``extend(transpose(w))`` for ``transpose(extend(w))``. Both keep every number.

:func:`round_before_bias` changes numbers, so the pipeline calls it before normalization.
"""

from __future__ import annotations

from typing import Any

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import FloatAttr, IntegerAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface.moves import cast_loop, casts, copies, is_move
from merlin.compiler.interface.tiles import product_formats
from merlin.compiler.normalize.canonical import eliminate_dead


def narrow_max_pools(function: Any) -> int:
    from merlin.compiler.discovery.convolution_window import max_pool

    count = 0
    for cast in tuple(function.body.block.ops):
        if not casts(cast, arith.TruncIOp):
            continue
        pool, narrow = cast.inputs[0].owner, cast.results[0].type.element_type
        lowest = -(1 << narrow.width.data - 1)
        extend = found[0].owner if (found := max_pool(pool, lowest)) else None
        if not casts(extend, arith.ExtSIOp) or extend.inputs[0].type.element_type != narrow:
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


def _sources(move):
    """The tensors that a move reads. One with a body also has an output, which only gives the shape of its result."""
    return move.operands[:1] if move.regions else move.operands


def _moved(move, sources):
    """The same move of numbers in another format."""
    kind, new, regions = TensorType(sources[0].type.element_type, move.results[0].type.get_shape()), [], []
    if move.regions:
        new, block = [tensor.EmptyOp([], kind)], Block(arg_types=[kind.element_type] * 2)
        block.add_op(YieldOp(block.args[0]))
        regions = [Region(block)]
    return [*new, type(move).create(operands=[*sources, *(op.tensor for op in new)], result_types=[kind], regions=regions,
                                    properties=dict(move.properties), attributes=dict(move.attributes))]


def _narrowed(value, element, point, made):
    """The same numbers as a tensor of ``element``, or None if the program did not widen them from it."""
    if value.type.element_type == element:
        return value
    if (value, element) in made:
        return made[value, element]
    op, new = value.owner, []
    result = None
    if ir.is_zero_splat(value):
        zero = arith.ConstantOp(FloatAttr(0.0, element))
        new = [zero, tensor.SplatOp(zero.result, [], TensorType(element, value.type.get_shape()))]
    elif casts(op, arith.ExtFOp) or (copies(op) and op.inputs[0].type == value.type and len(set(op.indexing_maps)) == 1):
        result = _narrowed(op.inputs[0], element, point, made)
    elif isinstance(op, Operation) and is_move(op):
        sources = [_narrowed(source, element, point, made) for source in _sources(op)]
        new = [] if None in sources else _moved(op, sources)
    Rewriter.insert_op(new, point)
    made[value, element] = new[-1].results[0] if new else result
    return made[value, element]


def _round_first(root, element):
    """Round the sums before the moves that read them."""
    value, moves = root.results[0], []
    while len(uses := list(value.uses)) == 1:
        user = uses[0].operation
        if casts(user, arith.TruncFOp):
            if not moves or user.results[0].type.element_type != element:
                return False
            Rewriter.insert_op(new := cast_loop(root.results[0], arith.TruncFOp, element, user.attributes), InsertPoint.after(root))
            for move in moves:
                Rewriter.insert_op(new := _moved(move, [new[-1].results[0]]), InsertPoint.before(move))
            user.results[0].replace_all_uses_with(new[-1].results[0])
            return True
        if not is_move(user) or list(_sources(user)) != [value]:
            return False
        moves.append(user)
        value = user.results[0]
    return False


def _adds(use):
    """Whether a loop reads a value once for each element, and only adds to it."""
    op = use.operation
    body = tuple(op.body.block.ops) if isinstance(op, GenericOp) else ()
    return (all(isinstance(inner, (arith.ExtFOp, arith.AddfOp, YieldOp)) for inner in body)
            and [isinstance(inner, arith.AddfOp) for inner in body].count(True) == 1
            and use.index < len(op.inputs)
            and op.indexing_maps.data[use.index].data == AffineMap.identity(len(op.iterator_types)))


def _round_before_bias(root, element):
    """Round the sums before a bias is added to them, if the program rounds them after it."""
    sums, uses = root.results[0], list(root.results[0].uses)
    if sums.type.element_type == element or len(uses) != 1 or not _adds(uses[0]):
        return False
    after = [use.operation for use in uses[0].operation.results[0].uses]
    if len(after) != 1 or not casts(after[0], arith.TruncFOp) or after[0].results[0].type.element_type != element:
        return False
    rounded = cast_loop(sums, arith.TruncFOp, element, after[0].attributes)
    widened = cast_loop(rounded[-1].results[0], arith.ExtFOp, sums.type.element_type, after[0].attributes)
    Rewriter.insert_op([*rounded, *widened], InsertPoint.after(root))
    uses[0].operation.operands[uses[0].index] = widened[-1].results[0]
    return True


def _products(function, designs, supports_region, made):
    """The products that a float matmul mapping takes and the backend accepts, with their narrow factors and the result format."""
    declared = [(name, *formats) for design in designs for name, formats in product_formats(design).items()]
    for root in tuple(function.body.block.ops) if declared else ():
        for mapping, operand, result in declared if ir.float_product(root) else ():
            shape = root.results[0].type.get_shape()
            region = {"mapping": mapping, "exit": str(result), "parameters": {"batch": shape[0]} if len(shape) == 3 else {}}
            if supports_region is not None and not supports_region(region):
                continue
            narrow = [_narrowed(value, operand, InsertPoint.before(root), made) for value in root.inputs]
            if None not in narrow:
                yield root, narrow, result
                break


def round_before_bias(function: Any, designs, supports_region=None) -> int:
    """Round the sums of each product that a unit can take before its bias is added, because the unit returns rounded sums."""
    count = sum(_round_before_bias(root, result) for root, _, result in _products(function, designs, supports_region, {}))
    eliminate_dead(function)
    return count


def narrow_float_products(function: Any, designs, supports_region=None) -> int:
    """Show the products whose formats are those of a float matmul mapping, with narrow factors and rounded sums."""
    count, made = 0, {}
    for root, narrow, result in _products(function, designs, supports_region, made):
        point = InsertPoint.before(root)
        for index, (value, source) in enumerate(zip(tuple(root.inputs), narrow, strict=True)):
            if not casts(value.owner, arith.ExtFOp) or value.owner.inputs[0] is not source:
                Rewriter.insert_op(new := cast_loop(source, arith.ExtFOp, value.type.element_type, root.attributes), point)
                root.operands[index] = new[-1].results[0]
                count += 1
        count += _round_first(root, result)
    if made:
        eliminate_dead(function)
    return count
