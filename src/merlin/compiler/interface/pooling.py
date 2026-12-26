"""One operation of an ISA that pools an image, as a placed function of standard MLIR.

It is a placed operation like those in :mod:`merlin.compiler.interface.operation`, with an image instead of a matrix::

    func.func private @__merlin_dispatch_0(%image: tensor<1x16x16x32xi8>) -> tensor<1x8x8x32xi8>
        attributes {merlin.placement = {kind = "operation", mapping = "store_max_pool", computation = ["pooling_nhwc_max"],
                                        window = array<i64: 2, 2>, strides = array<i64: 2, 2>, ...}}

The axes are (image, row, column, channel). ``pads = array<i64: top, left, bottom, right>`` has the rows and columns added around the
image. Their numbers never are the result of ``max`` or ``min``. Without the attribute there is no padding: the design has none, and a
program that wants some writes it into the image before. The compiler cuts a large image into pieces, which share some rows if the
window is larger than the stride.

``pooling_nhwc_mean`` divides by the size of the window, also at an edge, where the added numbers are 0. It rounds the exact mean to an
integer, and ``computation`` ends with ``quantize``. A design with a ``tolerance`` for the operation may be that far off. A program can
also scale the numbers in FP32 before it adds them up. The steps before and after its sum are then in the attribute ``program``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, prod

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import (ArrayAttr, DenseArrayBase, FloatAttr, IntegerAttr, IntegerType, StringAttr, TensorType, f32, i32, i64)
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.interface.rounding import Rounding, rounding_attributes, rounding_of

COMBINE = {"max": arith.MaxSIOp, "min": arith.MinSIOp}


@dataclass(frozen=True)
class Pool:
    """An operation that pools an image. With ``written``, the steps of a program before and after its sum, the body adds up FP32 numbers
    and scales as the program does."""
    operation: str
    computation: tuple[str, ...]
    image: tuple[int, int, int, int]        # images, rows, columns, channels
    window: tuple[int, int]
    strides: tuple[int, int]
    element: str        # MLIR type of the numbers
    pads: tuple[int, int, int, int] = (0, 0, 0, 0)
    ties: str = "even"
    program: Rounding | None = None
    written: tuple = ()

    operands = ("whole",)
    reduces = keeps = False

    @property
    def elements(self):
        return self.element, self.element

    @property
    def result(self):
        """The shape of the result."""
        batch, *spatial, channels = self.image
        return batch, *((size + before + after - window) // stride + 1 for size, window, stride, before, after in zip(
            spatial, self.window, self.strides, self.pads, self.pads[2:])), channels

    def types(self):
        kind = IntegerType(int(self.element[1:]))
        return [TensorType(kind, self.image)], [TensorType(kind, self.result)]

    def record(self):
        return {"operation": self.operation, "computation": list(self.computation), "operands": list(self.operands),
                "image": list(self.image), "window": list(self.window), "strides": list(self.strides), "elements": list(self.elements),
                **({"pads": list(self.pads)} if any(self.pads) else {})}

    def attributes(self):
        return {"mapping": StringAttr(self.operation), "computation": ArrayAttr([StringAttr(name) for name in self.computation]),
                "operands": ArrayAttr([StringAttr(name) for name in self.operands]),
                "window": DenseArrayBase.from_list(i64, self.window), "strides": DenseArrayBase.from_list(i64, self.strides),
                **({"pads": DenseArrayBase.from_list(i64, self.pads)} if any(self.pads) else {}), **rounding_attributes(self)}

    def body(self):
        from .operation import SCALES_IN, cast, loop, multiplied, scalar, to_int8

        (image,), (result,) = self.types()
        block, kind = Block(arg_types=[image]), image.element_type
        name = self.computation[0].rpartition("_")[2]

        def add(op):
            block.add_op(op)
            return op.results[0]

        averages = name == "mean"
        before, after = self.written or ((), [("div", float(prod(self.window)))])
        number, sums = 0 if averages else start_of(name, kind), kind if not averages else f32 if self.written else i32
        whole, total = padded(add, block.args[0], self.pads, number), TensorType(sums, self.result)
        start = add(arith.ConstantOp(FloatAttr(0.0, f32) if sums == f32 else IntegerAttr(number, sums)))
        filled = add(linalg.FillOp([start], [add(tensor.EmptyOp([], total))], [total]))
        n, row, column, channel, down, right = (AffineExpr.dimension(axis) for axis in range(6))
        maps = [AffineMap(6, 0, results) for results in (
            (n, row * self.strides[0] + down, column * self.strides[1] + right, channel), (down, right), (n, row, column, channel))]

        def combine(inside, arguments):
            if averages:
                return scalar(inside, "add", [arguments[2], multiplied(inside, cast(inside, arguments[0], sums), before)])
            made = COMBINE[name](arguments[2], arguments[0])
            inside.add_op(made)
            return made.results[0]

        value = loop(add, [whole, add(tensor.EmptyOp([], TensorType(kind, self.window)))], maps, filled,
                     [IteratorType.PARALLEL] * 4 + [IteratorType.REDUCTION] * 2, combine)
        if averages:
            value = loop(add, [value], [AffineMap.identity(4)] * 2, add(tensor.EmptyOp([], result)), [IteratorType.PARALLEL] * 4,
                         lambda inside, arguments: to_int8(inside, multiplied(
                             inside, cast(inside, arguments[0], SCALES_IN[self.ties]), after), self.ties))
        block.add_op(func.ReturnOp(value))
        return block


def padded(add, image, pads, number):
    """The image (image, row, column, channel) with rows and columns of this number around it: top, left, bottom, right."""
    if not any(pads):
        return image
    (n, rows, columns, channels), (top, left, bottom, right), kind = image.type.get_shape(), pads, image.type.element_type
    whole = TensorType(kind, [n, top + rows + bottom, left + columns + right, channels])
    around = add(linalg.FillOp([add(arith.ConstantOp(IntegerAttr(number, kind)))], [add(tensor.EmptyOp([], whole))], [whole]))
    return add(tensor.InsertSliceOp.from_static_parameters(image, around, [0, top, left, 0], image.type.get_shape()))


def start_of(name, kind):
    """The number that a pooling starts from, which changes no result."""
    if not isinstance(kind, IntegerType):
        return {"max": -inf, "min": inf}[name]
    lowest = -(1 << (kind.width.data - 1))
    return {"max": lowest, "min": -lowest - 1}[name]


def pool_of(block, placed):
    """The step that the attributes of a placed function describe."""
    return Pool(placed["mapping"].data, tuple(name.data for name in placed["computation"]), tuple(block.args[0].type.get_shape()),
                tuple(placed["window"].get_values()), tuple(placed["strides"].get_values()), str(block.args[0].type.element_type),
                tuple(placed["pads"].get_values()) if "pads" in placed else (0, 0, 0, 0), **rounding_of(placed))


__all__ = ["COMBINE", "Pool", "padded", "pool_of", "start_of"]
