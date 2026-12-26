"""One operation of an ISA that pools an image, as a placed function of standard MLIR.

It is a placed operation like those in :mod:`merlin.compiler.interface.operation`, with an image instead of a matrix::

    func.func private @__merlin_dispatch_0(%image: tensor<1x16x16x32xi8>) -> tensor<1x8x8x32xi8>
        attributes {merlin.placement = {kind = "operation", mapping = "store_max_pool", computation = ["pooling_nhwc_max"],
                                        window = array<i64: 2, 2>, strides = array<i64: 2, 2>, ...}}

The axes are (image, row, column, channel). There is no padding: a program that wants some writes it into the image before. The
compiler cuts a large image into pieces, which share some rows if the window is larger than the stride.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import (ArrayAttr, DenseArrayBase, IntegerAttr, IntegerType, StringAttr, TensorType, i64)
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block
from xdsl.ir.affine import AffineExpr, AffineMap

COMBINE = {"max": arith.MaxSIOp, "min": arith.MinSIOp}


@dataclass(frozen=True)
class Pool:
    operation: str
    computation: tuple[str]
    image: tuple[int, int, int, int]        # images, rows, columns, channels
    window: tuple[int, int]
    strides: tuple[int, int]
    element: str        # MLIR type of the numbers

    operands = ("whole",)
    reduces = keeps = False

    @property
    def elements(self):
        return self.element, self.element

    @property
    def result(self):
        """The shape of the result."""
        batch, *spatial, channels = self.image
        return batch, *((size - window) // stride + 1 for size, window, stride in zip(spatial, self.window, self.strides)), channels

    def types(self):
        kind = IntegerType(int(self.element[1:]))
        return [TensorType(kind, self.image)], [TensorType(kind, self.result)]

    def record(self):
        return {"operation": self.operation, "computation": list(self.computation), "operands": list(self.operands),
                "image": list(self.image), "window": list(self.window), "strides": list(self.strides), "elements": list(self.elements)}

    def attributes(self):
        return {"mapping": StringAttr(self.operation), "computation": ArrayAttr([StringAttr(name) for name in self.computation]),
                "operands": ArrayAttr([StringAttr(name) for name in self.operands]),
                "window": DenseArrayBase.from_list(i64, self.window), "strides": DenseArrayBase.from_list(i64, self.strides)}

    def body(self):
        from .operation import loop

        (image,), (result,) = self.types()
        block, kind = Block(arg_types=[image]), image.element_type
        name = self.computation[0].rpartition("_")[2]

        def add(op):
            block.add_op(op)
            return op.results[0]

        start = add(arith.ConstantOp(IntegerAttr(start_of(name, kind), kind)))
        filled = add(linalg.FillOp([start], [add(tensor.EmptyOp([], result))], [result]))
        n, row, column, channel, down, right = (AffineExpr.dimension(axis) for axis in range(6))
        maps = [AffineMap(6, 0, results) for results in (
            (n, row * self.strides[0] + down, column * self.strides[1] + right, channel), (down, right), (n, row, column, channel))]

        def combine(inside, arguments):
            made = COMBINE[name](arguments[2], arguments[0])
            inside.add_op(made)
            return made.results[0]

        block.add_op(func.ReturnOp(loop(
            add, [block.args[0], add(tensor.EmptyOp([], TensorType(kind, self.window)))], maps, filled,
            [IteratorType.PARALLEL] * 4 + [IteratorType.REDUCTION] * 2, combine)))
        return block


def start_of(name, kind):
    """The number that a pooling starts from, which changes no result."""
    lowest = -(1 << (kind.width.data - 1))
    return {"max": lowest, "min": -lowest - 1}[name]


def pool_of(block, placed):
    """The step that the attributes of a placed function describe."""
    return Pool(placed["mapping"].data, tuple(name.data for name in placed["computation"]), tuple(block.args[0].type.get_shape()),
                tuple(placed["window"].get_values()), tuple(placed["strides"].get_values()), str(block.args[0].type.element_type))


__all__ = ["COMBINE", "Pool", "pool_of", "start_of"]
