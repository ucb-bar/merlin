"""Matrix products and convolutions of integers whose sums an operation of the ISA scales, as a placed function of standard MLIR.

It is a placed operation like those in :mod:`merlin.compiler.interface.operation`, for tensors of any size::

    func.func private @__merlin_dispatch_0(%image: tensor<1x16x16x8xi8>, %kernels: tensor<3x3x8x12xi8>, %bias: tensor<12xi32>)
        -> tensor<1x8x8x12xi8> attributes {merlin.placement = {
            kind = "operation", mapping = "convolution_bias_relu", computation = ["conv_2d_nhwc_hwcf", "add", "max", "mul", "quantize"],
            operands = ["whole", "whole", "element", 0.0 : f32, 0.00390625 : f32], strides = array<i64: 2, 2>,
            dilations = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, ...}}

A product takes [m, k] and [k, n] and gives [m, n]. A convolution takes an image [image, row, column, channel] and kernels
[kernel row, kernel column, channel, kernel] and gives [image, row, column, kernel]. ``pads`` has the rows and columns of zeros added
around the image: top, left, bottom, right.

The sums are exact in int32. Then there may be a bias for each column or kernel and a relu, which are ``add`` and ``max`` in
``computation``. A sum with its bias has to fit into int32 as well. At last the sum is scaled and rounded to an integer as in every
other operation. The compiler cuts large tensors into pieces that the hardware takes.

Each column or kernel can have a scale of its own. Then the last operand is ``"element"`` and not a number, and the function takes the
scales of the program as a tensor of FP32. The format of the design only holds scales in some range, and a program that brings
others when it runs fails the check (:func:`merlin.compiler.interface.rounding.differences`).
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, FloatAttr, IntegerAttr, IntegerType, StringAttr, TensorType, f32, i32, i64
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.interface.pooling import padded
from merlin.compiler.interface.rounding import Rounding, rounding_attributes, rounding_of


@dataclass(frozen=True)
class Scaled:
    """``first`` and ``second`` are the shapes of both factors, or of the image and the kernels. ``elements`` has the MLIR types of the
    factors and of the result, and ``bias`` that of the bias, if there is one. ``scale`` is None if each column or kernel has its own.
    A product has no strides, dilations and pads."""
    operation: str
    computation: tuple[str, ...]
    first: tuple[int, ...]
    second: tuple[int, ...]
    scale: float | None
    elements: tuple[str, str]
    bias: str | None = None
    strides: tuple[int, int] = (1, 1)
    dilations: tuple[int, int] = (1, 1)
    pads: tuple[int, int, int, int] = (0, 0, 0, 0)
    ties: str = "even"
    program: Rounding | None = None
    written: tuple = ()

    reduces = keeps = False

    @property
    def convolves(self):
        return self.computation[0] != "matmul"

    @property
    def operands(self):
        return ("whole", "whole", *(["element"] if self.bias else []), *([0.0] if "max" in self.computation else []),
                "element" if self.scale is None else self.scale)

    @property
    def kernel(self):
        """The rows and columns of a kernel."""
        return self.second[:2]

    @property
    def result(self):
        """The shape of the result."""
        if not self.convolves:
            return self.first[0], self.second[1]
        moved = [(size + before + after - (kernel - 1) * dilation - 1) // stride + 1
                 for size, kernel, stride, dilation, before, after in zip(
                     self.first[1:3], self.kernel, self.strides, self.dilations, self.pads, self.pads[2:])]
        return self.first[0], *moved, self.second[3]

    @property
    def sizes(self):
        """The loops of the sums: the result, then what is summed up."""
        return *self.result, *self.second[:-1]

    def types(self):
        factor, result, *bias = (IntegerType(int(name[1:])) for name in (*self.elements, self.bias) if name)
        each = [TensorType(kind, self.second[-1:]) for kind in (*bias, *([f32] if self.scale is None else []))]
        return [TensorType(factor, self.first), TensorType(factor, self.second), *each], [TensorType(result, self.result)]

    def _window(self):
        return {"strides": self.strides, "dilations": self.dilations, "pads": self.pads} if self.convolves else {}

    def record(self):
        return {"operation": self.operation, "computation": list(self.computation), "operands": list(self.operands),
                "first": list(self.first), "second": list(self.second), "elements": list(self.elements), "bias": self.bias,
                **{name: list(values) for name, values in self._window().items()}}

    def attributes(self):
        operands = [StringAttr(operand) if isinstance(operand, str) else FloatAttr(operand, f32) for operand in self.operands]
        return {"mapping": StringAttr(self.operation), "computation": ArrayAttr([StringAttr(name) for name in self.computation]),
                "operands": ArrayAttr(operands), **{name: DenseArrayBase.from_list(i64, values) for name, values in self._window().items()},
                **rounding_attributes(self)}

    def body(self):
        from .operation import SCALES_IN, cast, chained, loop, scalar, to_int8

        takes, (result,) = self.types()
        block, total, rank = Block(arg_types=takes), TensorType(i32, self.result), len(self.result)
        first, second, *each = block.args

        def add(op):
            block.add_op(op)
            return op.results[0]

        if self.convolves:
            n, row, column, kernel, down, right, channel = axes = [AffineExpr.dimension(axis) for axis in range(7)]
            first = padded(add, first, self.pads, 0)
            places = [n, *(moved * stride + inside * dilation for moved, inside, stride, dilation in zip(
                (row, column), (down, right), self.strides, self.dilations)), channel], [down, right, channel, kernel]
        else:
            m, n, k = axes = [AffineExpr.dimension(axis) for axis in range(3)]
            places = [m, k], [k, n]
        maps = [AffineMap(len(axes), 0, tuple(indices)) for indices in (*places, axes[:rank])]
        start = add(linalg.FillOp([add(arith.ConstantOp(IntegerAttr(0, i32)))], [add(tensor.EmptyOp([], total))], [total]))
        sums = loop(add, [first, second], maps, start, [IteratorType.PARALLEL] * rank + [IteratorType.REDUCTION] * (len(axes) - rank),
                    lambda inside, arguments: scalar(inside, "add", [arguments[2], scalar(
                        inside, "mul", [cast(inside, value, i32) for value in arguments[:2]])]))
        whole = AffineMap.identity(rank)

        def scaled(inside, arguments):
            values = iter([cast(inside, value, SCALES_IN[self.ties] if value.type == f32 else i32) for value in arguments[:-1]])
            numbers = [next(values) if isinstance(operand, str) else operand for operand in self.operands[1:]]
            return to_int8(inside, chained(inside, self.computation[1:], numbers, self.ties, self.written), self.ties)

        value = loop(add, [sums, *each], [whole, *(AffineMap(rank, 0, whole.results[-1:]) for _ in each), whole],
                     add(tensor.EmptyOp([], result)), [IteratorType.PARALLEL] * rank, scaled)
        block.add_op(func.ReturnOp(value))
        return block


def scaled_of(block, placed):
    """The step that the attributes of a placed function describe."""
    first, second, *each = (value.type for value in block.args)
    names = tuple(name.data for name in placed["computation"])
    window = {name: tuple(placed[name].get_values()) for name in ("strides", "dilations", "pads") if name in placed}
    scale = placed["operands"].data[-1]
    step = Scaled(placed["mapping"].data, names, tuple(first.get_shape()), tuple(second.get_shape()),
                  None if isinstance(scale, StringAttr) else scale.value.data,
                  (str(first.element_type), str(block.last_op.operands[0].type.element_type)),
                  str(each[0].element_type) if "add" in names else None, **rounding_of(placed), **window)
    if step.attributes()["operands"] != placed["operands"]:
        raise ValueError(f"{' '.join(names)} has other operands")
    return step


__all__ = ["Scaled", "scaled_of"]
