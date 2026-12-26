"""The same numbers in the same order with other axes."""

from math import prod

from xdsl.dialects import tensor
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, i64
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Operation
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface import operation as placed
from merlin.compiler.normalize.canonical import RESHAPES


def kind_of(value):
    """The element type of a tensor, or the type of a scalar."""
    return value.type.element_type if isinstance(value.type, TensorType) else value.type


def shape_of(value):
    return tuple(value.type.get_shape())


def _groups(few, many):
    """Which axes of ``many`` follow each other to make each axis of ``few``, or None if they do not line up."""
    if not few:
        return [] if prod(many) == 1 else None
    groups, place = [], 0
    for size in few:
        group, total = [], 1
        while place < len(many) and (total < size or not group):
            group.append(place)
            total *= many[place]
            place += 1
        if total != size or not group:
            return None
        groups.append(group)
    while place < len(many) and many[place] == 1:
        groups[-1].append(place)
        place += 1
    return groups if place == len(many) else None


def _collapse(value, groups, shape):
    return tensor.CollapseShapeOp.create(operands=[value], result_types=[TensorType(kind_of(value), shape)],
                                         properties={"reassociation": _attribute(groups)})


def _expand(value, groups, shape):
    return tensor.ExpandShapeOp(value, [], _attribute(groups), list(shape), TensorType(kind_of(value), shape))


def _attribute(groups):
    return ArrayAttr([ArrayAttr([IntegerAttr(axis, i64) for axis in group]) for group in groups])


def reshaped(add, value, shape):
    """``value`` with another shape. ``add`` puts an operation into the program and returns its result."""
    shape = tuple(shape)
    while isinstance(value.owner, Operation) and value.owner.name in RESHAPES and len(value.owner.operands) == 1:
        value = value.owner.operands[0]
    if shape_of(value) == shape:
        return value
    if not shape_of(value):     # xDSL refuses to expand a tensor without axes, so a loop writes its number
        rank = len(shape)
        return placed.loop(add, [value], [AffineMap(rank, 0, ()), AffineMap.identity(rank)],
                           add(tensor.EmptyOp([], TensorType(kind_of(value), shape))), [IteratorType.PARALLEL] * rank,
                           lambda inside, arguments: arguments[0])
    if (groups := _groups(shape, shape_of(value))) is not None:
        return add(_collapse(value, groups, shape))
    if (groups := _groups(shape_of(value), shape)) is not None:
        return add(_expand(value, groups, shape))
    flat = add(_collapse(value, [list(range(len(shape_of(value))))], (prod(shape),)))
    return add(_expand(flat, [list(range(len(shape)))], shape))
