"""Compute in the narrow type a program widened its values from.

A frontend without a byte pool captures ``trunc(max_pool(extend(x)))``. Sign extension keeps order, so the pool of
``x`` picks the same elements while it reads and writes a quarter of the bytes.

A program widens the factors of a float product before it moves them, as in ``transpose(extend(w))``, while an array takes
narrow ones. Moves and casts commute, so the moves work on the narrow numbers here, and the sums are rounded before the
moves that follow. The numbers stay the same.
"""

from __future__ import annotations

from typing import Any

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, IntegerAttr, TensorType
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface.device_float import product_formats
from merlin.compiler.interface.moves import casts, is_move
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


def _cast(source, kind, element, attributes):
    """A loop that casts every element."""
    shape = source.type.get_shape()
    empty, block = tensor.EmptyOp([], TensorType(element, shape)), Block(arg_types=[source.type.element_type, element])
    block.add_ops([cast := kind(block.args[0], element), YieldOp(cast.result)])
    loop = GenericOp([source], [empty.tensor], Region(block), [AffineMapAttr(AffineMap.identity(len(shape)))] * 2,
                     [IteratorTypeAttr.parallel()] * len(shape), [empty.tensor.type])
    loop.attributes.update(attributes)
    return [empty, loop]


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
    elif casts(op, arith.ExtFOp):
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
            Rewriter.insert_op(new := _cast(root.results[0], arith.TruncFOp, element, user.attributes), InsertPoint.after(root))
            for move in moves:
                Rewriter.insert_op(new := _moved(move, [new[-1].results[0]]), InsertPoint.before(move))
            user.results[0].replace_all_uses_with(new[-1].results[0])
            return True
        if not is_move(user) or list(_sources(user)) != [value]:
            return False
        moves.append(user)
        value = user.results[0]
    return False


def narrow_float_products(function: Any, designs) -> int:
    """Show the products that a mapping with an error limit takes, with narrow factors and rounded sums."""
    count, made = 0, {}
    accepted = dict.fromkeys(formats for design in designs for formats in product_formats(design).values())
    for root in tuple(function.body.block.ops):
        for operand, result in accepted if ir.float_product(root) else ():
            point = InsertPoint.before(root)
            narrow = [_narrowed(value, operand, point, made) for value in root.inputs]
            if None in narrow:
                continue
            for index, (value, source) in enumerate(zip(tuple(root.inputs), narrow, strict=True)):
                if not casts(value.owner, arith.ExtFOp) or value.owner.inputs[0] is not source:
                    Rewriter.insert_op(new := _cast(source, arith.ExtFOp, value.type.element_type, root.attributes), point)
                    root.operands[index] = new[-1].results[0]
                    count += 1
            count += _round_first(root, result)
            break
    if made:
        eliminate_dead(function)
    return count
