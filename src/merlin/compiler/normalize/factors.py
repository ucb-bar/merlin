"""The narrow numbers behind the wide factors of a matrix product.

A program widens its numbers before it multiplies them, as in ``matmul(extf(a), extf(b))`` or a convolution of int8 images in
int32, and it may move them in between. An array takes the narrow numbers themselves and does the widening. ``Factors`` follows a
factor back to them, over casts and over anything that only moves numbers, and builds the same tensor of narrow numbers.

``narrow_integer_products`` uses it for programs that multiply int8 numbers in int32. Every such product becomes the one form that
the rest of Merlin knows: a (batched) matrix product of two i8 tensors. A convolution is one too. Its first factor has a row for
each pixel of the result, with the window of the image that this pixel is made of, and a depthwise one is a batch over the channels.

The result of a product then has to get its axes back. If only loops that compute each number on its own come next, such as a
bias, a limit, a scale and the rounding to int8, they go in front of that, where an array can do them together with the product.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, linalg, tensor
from xdsl.dialects.builtin import AffineMapAttr, AnyFloat, DenseArrayBase, FloatAttr, IntegerAttr, TensorType, i8, i32, i64
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.ir import BlockArgument, Operation, SSAValue
from xdsl.ir.affine import AffineDimExpr, AffineExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.discovery import steps as read
from merlin.compiler.interface import operation as placed

from .canonical import RESHAPES
from .reshape import kind_of, reshaped, shape_of

SLICES = {"tensor.extract_slice", "tensor.insert_slice", "tensor.concat"}


@dataclass(frozen=True)
class Matrices:
    """A contraction as a product of matrices."""
    a: SSAValue
    b: SSAValue
    sizes: tuple[int, int, int, int]        # batch, rows, columns, and what is summed up
    restore: Callable       # gives a result (batch * rows, columns) the axes that the program wants
    columns: list[int]      # the axes of the result that the columns make, in the order of the columns


class Factors:
    """``element`` is the type of the narrow numbers."""

    def __init__(self, block, element):
        self.block, self.element = block, element
        self.floating = isinstance(element, AnyFloat)
        self.widening = "arith.extf" if self.floating else "arith.extsi"
        self.known, self.made = {}, {}
        self.point = self.size = None

    def contraction(self, op):
        """The index maps of a sum of products of two tensors, or None."""
        if op.name not in ("linalg.generic", "linalg.matmul", "linalg.batch_matmul") or len(op.operands) != 3 or len(op.results) != 1:
            return None
        if isinstance(kind_of(op.results[0]), AnyFloat) != self.floating:
            return None
        if op.name == "linalg.batch_matmul" and "indexing_maps" not in op.properties:
            maps = [AffineMap(4, 0, tuple(AffineDimExpr(axis) for axis in axes)) for axes in ((0, 1, 3), (0, 3, 2), (0, 1, 2))]
        else:
            maps = [amap.data for amap in op.properties["indexing_maps"]]
        if any(not isinstance(entry, AffineDimExpr) for amap in maps[2 * (not self.floating):] for entry in amap.results):
            return None     # only integer programs convolve like this
        if op.name == "linalg.generic":
            inside = op.regions[0].block
            kept = {entry.position for entry in maps[-1].results}
            found = None if read.is_elementwise(op) else read.combined(inside.last_op.operands[0], inside.args[-1])
            if found is None or found[0] != "add" or read.contraction_of(found[1], kept) is None:
                return None
            if not self.floating and not all(self.keeps_signed(step) for step in inside.ops):
                return None
        first, second, kept = ({loop for entry in amap.results for loop in read.axes_of(entry)} for amap in maps)
        return maps if first ^ second <= kept <= first | second else None

    def keeps_signed(self, step):
        """Does this step of a sum of products give the same number as int32 arithmetic on signed narrow numbers?"""
        if step.name == "arith.muli":
            return step.results[0].type.width.data >= 2 * self.element.width.data
        return step.name in ("arith.extsi", "linalg.yield") or step.name == "arith.addi" and step.results[0].type == i32

    def ending(self, op):
        """What a loop returns before the last casts that make it wider."""
        value = op.regions[0].block.last_op.operands[0]
        while not isinstance(value, BlockArgument) and value.owner.name == self.widening:
            value = value.owner.operands[0]
        return value

    def is_stored(self, value):
        """Are these narrow numbers, only moved and made wider?"""
        if kind_of(value) == self.element or read.number(value) == 0:
            return True
        if value not in self.known:
            op, own = value.owner, False
            if isinstance(op, Operation):
                if op.name in RESHAPES or op.name in SLICES:
                    own = all(self.is_stored(operand) for operand in op.operands if isinstance(operand.type, TensorType))
                elif op.name == "linalg.transpose":
                    own = self.is_stored(op.operands[0])
                elif op.name == "linalg.generic" and read.is_elementwise(op) and len(op.results) == 1 and not (
                        op.regions[0].block.args[-1].uses):
                    end = self.ending(op)
                    own = self.is_stored(op.operands[end.index]) if isinstance(end, BlockArgument) else end.type == self.element
            self.known[value] = own
        return self.known[value]

    def stored(self, value):
        """The same numbers as a tensor of narrow ones."""
        if kind_of(value) == self.element:
            return value
        if value not in self.made:
            shape, op = shape_of(value), value.owner
            kind = TensorType(self.element, shape)
            operands = [] if read.number(value) == 0 or op.name == "linalg.generic" else [
                self.stored(operand) if isinstance(operand.type, TensorType) else operand
                for operand in (op.operands[:1] if op.name == "linalg.transpose" else op.operands)]
            self.point = InsertPoint.before(op) if isinstance(op, Operation) else InsertPoint.at_start(self.block)
            if read.number(value) == 0:
                self.made[value] = self.zeros(shape)
            elif op.name == "linalg.transpose":
                self.made[value] = self.add(linalg.TransposeOp(operands[0], self.empty(self.element, shape), op.permutation, kind))
            elif op.name == "linalg.generic":
                self.made[value] = self.shortened(op, kind)
            else:
                self.made[value] = self.add(type(op).create(operands=operands, result_types=[kind], properties=dict(op.properties)))
        return self.made[value]

    def shortened(self, op, kind):
        """A loop without the casts at its end."""
        end, maps = self.ending(op), [amap.data for amap in op.indexing_maps]
        inputs, inside = list(op.inputs), op.regions[0].block
        if isinstance(end, BlockArgument):
            if maps[end.index] == maps[-1]:
                return self.stored(inputs[end.index])
            inputs, maps = [self.stored(inputs[end.index])], [maps[end.index], maps[-1]]
            self.point = InsertPoint.before(op)

        def compute(block, arguments):
            if isinstance(end, BlockArgument):
                return arguments[0]
            needed, pending = set(), [end.owner]
            while pending:
                one = pending.pop()
                needed.add(one)
                pending += [operand.owner for operand in one.operands if not isinstance(operand, BlockArgument)]
            values = dict(zip(inside.args, arguments, strict=True))
            block.add_ops([one.clone(values) for one in inside.ops if one in needed])
            return values[end]

        return placed.loop(self.add, inputs, maps, self.empty(self.element, kind.get_shape()),
                           [IteratorType.PARALLEL] * maps[0].num_dims, compute)

    def add(self, op):
        Rewriter.insert_op(op, self.point)
        return op.results[0]

    def empty(self, element, shape):
        return self.add(tensor.EmptyOp([], TensorType(element, shape)))

    def zeros(self, shape, element=None):
        element = element or self.element
        zero = self.add(arith.ConstantOp(FloatAttr(0.0, element) if isinstance(element, AnyFloat) else IntegerAttr(0, element)))
        return self.add(linalg.FillOp([zero], [self.empty(element, shape)], [TensorType(element, shape)]))

    def arranged(self, value, amap, order):
        """A factor with one axis for each of these loops. The loops may leave out the end of an axis, such as the last rows of an image."""
        read = [self.size[entry.position] if isinstance(entry, AffineDimExpr) else size
                for entry, size in zip(amap.results, shape_of(value), strict=True)]
        if read != list(shape_of(value)):
            value = self.add(tensor.ExtractSliceOp.from_static_parameters(value, [0] * len(read), read))
        if any(not isinstance(entry, AffineDimExpr) for entry in amap.results):
            if any(not isinstance(entry, AffineDimExpr) and size > 1 for entry, size in zip(amap.results, shape_of(value), strict=True)):
                return self.gathered(value, amap, order)
            kept = [size for entry, size in zip(amap.results, shape_of(value), strict=True) if isinstance(entry, AffineDimExpr)]
            value = reshaped(self.add, value, kept)
        value, loops = self.before_transposes(value, [entry.position for entry in amap.results if isinstance(entry, AffineDimExpr)], order)
        return value if loops == order else self.transposed(value, [loops.index(one) for one in order])

    def before_transposes(self, value, loops, order=None):
        """The tensor that some transposes in a row start from, and the loops of its axes, or an earlier one with this ``order``. A
        transpose of its own would often undo them."""
        while loops != order and isinstance(value.owner, Operation) and value.owner.name == "linalg.transpose":
            taken = value.owner.permutation.get_values()
            loops = [loops[taken.index(axis)] for axis in range(len(taken))]
            value = value.owner.operands[0]
        return value, loops

    def gathered(self, value, amap, order):
        """The host writes out every number that the loops read, such as the windows of an image, which overlap."""
        axes = [AffineExpr.dimension(order.index(loop)) if loop in order else AffineExpr.constant(0) for loop in range(amap.num_dims)]
        reads = AffineMap(len(order), 0, tuple(
            entry.replace_dims_and_symbols(axes, []).simplify(len(order), 0) for entry in amap.results))
        return placed.loop(self.add, [value], [reads, AffineMap.identity(len(order))],
                           self.empty(kind_of(value), [self.size[loop] for loop in order]), [IteratorType.PARALLEL] * len(order),
                           lambda inside, arguments: arguments[0])

    def transposed(self, value, order):
        kind = TensorType(kind_of(value), [shape_of(value)[axis] for axis in order])
        return self.add(linalg.TransposeOp(value, self.empty(kind.element_type, kind.get_shape()),
                                           DenseArrayBase.from_list(i64, order), kind))

    def matrices(self, op, maps, *, transposed=False):
        """The factors of a contraction as matrices. A loop that both factors and the result have is a batch."""
        factors = [self.stored(value) for value in op.operands[:2]]
        self.point = InsertPoint.before(op)
        self.size = size = {entry.position: extent for amap, value in zip(maps, op.operands) for entry, extent in zip(
            amap.results, shape_of(value), strict=True) if isinstance(entry, AffineDimExpr)}
        if any(not isinstance(entry, AffineDimExpr) for amap in maps for entry in amap.results):
            maps = [_without(amap, {loop for loop, extent in size.items() if extent == 1}) for amap in maps]
        first, second, kept = ({loop for entry in amap.results for loop in read.axes_of(entry)} for amap in maps)
        batch, rows, columns, summed = ([loop for loop in range(maps[0].num_dims) if chosen(loop)] for chosen in (
            lambda loop: loop in first & second & kept, lambda loop: loop in first - second,
            lambda loop: loop in second - first, lambda loop: loop in first & second - kept))
        a = self.arranged(factors[0], maps[0], [*batch, *rows, *summed])
        b = self.arranged(factors[1], maps[1], [*batch, *columns, *summed] if transposed else [*batch, *summed, *columns])

        def restore(total):
            order, wanted = [*batch, *rows, *columns], [entry.position for entry in maps[2].results if isinstance(entry, AffineDimExpr)]
            total = reshaped(self.add, total, [size[loop] for loop in order])
            total = total if order == wanted else self.transposed(total, [order.index(loop) for loop in wanted])
            return total if len(wanted) == len(maps[2].results) else reshaped(self.add, total, shape_of(op.results[0]))

        axis_of = {loop: axis for axis, entry in enumerate(maps[2].results) for loop in read.axes_of(entry)}
        return Matrices(a, b, tuple(prod(size[loop] for loop in group) for group in (batch, rows, columns, summed)), restore,
                        [axis_of[loop] for loop in columns if loop in axis_of])


    def with_next_loops(self, op, total, columns):
        """Let the loops that come after a product compute on ``total``, its result as a matrix, as long as each is the only one that
        reads the one before, and none reads its output argument. They stop at a narrow number. ``columns`` are the axes of the result that ``total`` has as its last one.
        Returns the operations that ``total`` replaces now, and ``total``."""
        replaced = [op]
        while kind_of(value := op.results[0]) != self.element and value.uses.get_length() == 1:
            user = next(iter(value.uses)).operation
            if user.name != "linalg.generic" or not read.is_elementwise(user) or len(user.results) != 1 or any(
                    inner.name == "linalg.index" for inner in user.regions[0].block.ops) or user.regions[0].block.args[-1].uses:
                break
            *reads, whole = (amap.data for amap in user.indexing_maps)
            rank = len(shape_of(total))
            inputs, maps = [], []
            self.point = InsertPoint.before(user)
            for operand, amap in zip(user.inputs, reads, strict=True):
                if operand is value and amap == whole == AffineMap.identity(whole.num_dims):
                    inputs.append(total)
                elif (number := read.number(operand)) is not None:
                    kind = kind_of(operand)
                    one = self.add(arith.ConstantOp((FloatAttr if isinstance(kind, AnyFloat) else IntegerAttr)(number, kind)))
                    inputs.append(self.add(tensor.SplatOp(one, [], TensorType(kind, shape_of(total)))))
                elif operand is not value and isinstance(operand.type, TensorType) and (
                        [getattr(entry, "position", None) for entry in amap.results] == columns):
                    inputs.append(reshaped(self.add, operand, shape_of(total)[-1:]))
                else:
                    return replaced, total
                maps.append(AffineMap(rank, 0, (AffineDimExpr(rank - 1),)) if len(shape_of(inputs[-1])) < rank else AffineMap.identity(rank))
            kind = TensorType(kind_of(user.results[0]), shape_of(total))
            total = self.add(linalg.GenericOp(
                inputs, [self.empty(kind.element_type, kind.get_shape())], user.regions[0].clone(),
                [AffineMapAttr(amap) for amap in (*maps, AffineMap.identity(rank))],
                [IteratorTypeAttr(IteratorType.PARALLEL)] * rank, [kind]))
            total.owner.attributes |= user.attributes
            op = user
            replaced.append(op)
        return replaced, total


def _without(amap, loops):
    """An index map without these loops, which only have one step."""
    axes = [AffineExpr.constant(0) if loop in loops else AffineExpr.dimension(loop) for loop in range(amap.num_dims)]
    return AffineMap(amap.num_dims, 0, tuple(entry.replace_dims_and_symbols(axes, []).simplify(amap.num_dims, 0) for entry in amap.results))


def wide_integer_products(module):
    """The products of int8 numbers that a program computes in int32, each with its index maps, and what finds their factors."""
    from merlin.compiler.frontend import ir

    block = ir.entry_function(module).body.block
    factors, found = Factors(block, i8), {}
    try:
        for op in block.ops:
            if op.results and kind_of(op.results[0]) == i32 and not ir.integer_contraction(op):
                maps = factors.contraction(op)
                if maps is not None and all(map(factors.is_stored, op.operands[:2])):
                    found[op] = maps
    finally:
        read.forget()
    return found, factors


def narrow_integer_products(module):
    """Turn each product of int8 numbers that is computed in int32 into a matrix product of i8 tensors. Returns how many."""
    found, factors = wide_integer_products(module)
    try:
        for op, maps in found.items():
            product = factors.matrices(op, maps)
            batch, m, n, k = product.sizes
            many = [batch] if batch > 1 else []
            a, b = (value if shape_of(value) == shape else reshaped(factors.add, value, shape)
                    for value, shape in ((product.a, (*many, m, k)), (product.b, (*many, k, n))))
            zero = factors.add(arith.ConstantOp(IntegerAttr(0, i32)))
            start = factors.add(tensor.SplatOp(zero, [], TensorType(i32, [*many, m, n])))
            total = placed.loop(factors.add, [a, b], _product(len(many)), start,
                                [IteratorType.PARALLEL] * (len(many) + 2) + [IteratorType.REDUCTION], _multiply_add)
            total.owner.attributes |= op.attributes
            replaced = [op]
            if read.number(op.operands[2]) != 0:
                total = product.restore(total)
                whole = [AffineMap.identity(len(shape_of(total)))] * 3
                total = placed.loop(factors.add, [total, op.operands[2]], whole, factors.empty(i32, shape_of(total)),
                                    [IteratorType.PARALLEL] * whole[0].num_dims,
                                    lambda inside, arguments: _added(inside, arith.AddiOp(*arguments[:2])))
            else:
                if shape_of(total) != shape_of(op.results[0]):
                    replaced, total = factors.with_next_loops(op, total, product.columns)
                total = product.restore(total)
            replaced[-1].results[0].replace_all_uses_with(total)
            for done in reversed(replaced):
                Rewriter.erase_op(done)
    finally:
        read.forget()
    return len(found)


def _product(batch):
    axes = ((0, 2), (2, 1), (0, 1)) if not batch else ((0, 1, 3), (0, 3, 2), (0, 1, 2))
    return [AffineMap(3 + batch, 0, tuple(AffineDimExpr(axis) for axis in own)) for own in axes]


def _added(block, op):
    block.add_op(op)
    return op.results[0]


def _multiply_add(inside, arguments):
    wide = [_added(inside, arith.ExtSIOp(value, i32)) for value in arguments[:2]]
    return _added(inside, arith.AddiOp(arguments[2], _added(inside, arith.MuliOp(*wide))))


__all__ = ["Factors", "narrow_integer_products", "wide_integer_products"]
