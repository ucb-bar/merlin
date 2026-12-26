"""Matrix products of small floats, as a placed function of standard MLIR.

It is a placed operation like those in :mod:`merlin.compiler.interface.operation`, for matrices of any size::

    func.func private @__merlin_dispatch_0(%a: tensor<70x40xf8E4M3FN>, %b: tensor<50x40xf8E4M3FN>) -> tensor<70x50xbf16>
        attributes {merlin.placement = {kind = "operation", mapping = "matmul", computation = ["matmul"], transposed = true, ...}}

The first factor is [m, k]. The second one is [k, n] or, if it comes ``transposed``, [n, k]. Several products that have nothing to
do with each other, such as the channels of a depthwise convolution, are one call. Then every tensor has a first axis that counts
them. A single product has the shape of the operations around it, so that its tensors can stay on the device. ``matmul`` is no single operation of the
ISA but all of those that multiply such matrices, since several arrays can share the work. The compiler cuts a product into the
tiles of the hardware, fills up the last ones with zeros, and chooses the array for each tile of the result.

The body gives the exact sums, rounded once. An array rounds on the way, and this is described by its entry of ``products`` in
nums.py. So a number of the result is right if it is exactly what one of the arrays gives when it adds up the products in order of k,
with the partial sum of one instruction as the start of the next (:func:`results`). :func:`evaluator` runs a placed program like that.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from xdsl.dialects import arith, func, linalg, tensor
from xdsl.dialects.builtin import ArrayAttr, BoolAttr, FloatAttr, StringAttr, TensorType, f32
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir import Block
from xdsl.ir.affine import AffineDimExpr, AffineMap

from merlin.contracts.isa.realize import Device, formats_of
from merlin.contracts.numerics.arrays import encode
from merlin.contracts.numerics.data_format import FloatType
from merlin.contracts.numerics.product import multiply, operand_codes


AT_ONCE = 1 << 16       # results that are computed together, few enough for the caches


@dataclass(frozen=True)
class Product:
    sizes: tuple[int, int, int, int]        # products, rows, columns, and what is summed up
    transposed: bool
    elements: tuple[str, str]       # MLIR types of the factors and of the result
    operation: str = "matmul"

    computation = ("matmul",)
    operands = ("whole", "whole")
    reduces = keeps = False

    def types(self):
        from .operation import ELEMENTS

        (many, m, n, k), (before, after) = self.sizes, (ELEMENTS[element] for element in self.elements)
        count, second = [many] if many > 1 else [], [n, k] if self.transposed else [k, n]
        return [TensorType(before, [*count, m, k]), TensorType(before, [*count, *second])], [TensorType(after, [*count, m, n])]

    def record(self):
        many, m, n, k = self.sizes
        return {"operation": self.operation, "computation": list(self.computation), "operands": list(self.operands),
                "products": many, "m": m, "n": n, "k": k, "transposed": self.transposed, "elements": list(self.elements)}

    def attributes(self):
        return {"mapping": StringAttr(self.operation), "computation": ArrayAttr([StringAttr(name) for name in self.computation]),
                "operands": ArrayAttr([StringAttr(name) for name in self.operands]),
                "transposed": BoolAttr.from_bool(self.transposed)}

    def body(self):
        from .operation import cast, loop, scalar

        takes, (result,) = self.types()
        block, total = Block(arg_types=takes), TensorType(f32, result.get_shape())

        def add(op):
            block.add_op(op)
            return op.results[0]

        rank = result.get_num_dims()
        *count, row, column, step = (AffineDimExpr(axis) for axis in range(rank + 1))
        maps = [AffineMap(rank + 1, 0, (*count, *axes)) for axes in (
            (row, step), (column, step) if self.transposed else (step, column), (row, column))]
        zero = add(arith.ConstantOp(FloatAttr(0.0, f32)))
        start = add(linalg.FillOp([zero], [add(tensor.EmptyOp([], total))], [total]))
        value = loop(add, block.args, maps, start, [IteratorType.PARALLEL] * rank + [IteratorType.REDUCTION],
                     lambda inside, arguments: scalar(inside, "add", [arguments[2], scalar(
                         inside, "mul", [cast(inside, value, f32) for value in arguments[:2]])]))
        value = loop(add, [value], [AffineMap.identity(rank)] * 2, add(tensor.EmptyOp([], result)), [IteratorType.PARALLEL] * rank,
                     lambda inside, arguments: cast(inside, arguments[0], result.element_type))
        block.add_op(func.ReturnOp(value))
        return block


def product_of(block, placed):
    """The step that the attributes of a placed function describe."""
    *count, m, k = block.args[0].type.get_shape()
    transposed = bool(placed["transposed"].value.data)
    n = block.args[1].type.get_shape()[-2 if transposed else -1]
    kinds = str(block.args[0].type.element_type), str(block.last_op.operands[0].type.element_type)
    return Product((*(count or [1]), m, n, k), transposed, kinds, placed["mapping"].data)


def results(design, offer, a, b):
    """What each array of a design gives for one product of ``a`` [m, k] and ``b`` [k, n], as codes, and which numbers are defined."""
    rules, formats, found = design.numerics["products"], formats_of(design), []
    for name, depth in offer.arrays:
        kind = formats[rules[name]["total"]].element
        depth = depth or a.shape[1]
        rest = -a.shape[1] % depth
        wide, high, rows = np.pad(a, ((0, 0), (0, rest))), np.pad(b, ((0, rest), (0, 0))), max(1, AT_ONCE // b.shape[1])
        value, inside = (np.concatenate(parts) for parts in zip(*(
            multiply(rules[name], kind, wide[first:first + rows], high, depth=depth) for first in range(0, len(a), rows)), strict=True))
        found.append((encode(value, kind), inside))
    return found


def evaluator(module, design):
    """For ``evaluate_bound`` of :func:`merlin.verification.reference.evaluate`: each placed product has the results of an array. Of
    several arrays it is the last one. A number that the array does not take, such as a subnormal one, counts as 0."""
    from merlin.compiler.placement.outlined import dispatches
    from merlin.verification.reference import storage_dtype

    offers = {(offer.element, offer.result): replace(offer, arrays=offer.arrays[-1:]) for offer in Device(design).products}
    kinds = {one.element.mlir: one.element for one in formats_of(design).values() if isinstance(one.element, FloatType)}
    steps = {row.call: row.step() for row in dispatches(module) if row.is_operation and row.unit == design.name}

    def evaluate(op, env):
        step = steps.get(op)
        if not isinstance(step, Product):
            return None
        (many, m, n, k), kind, offer = step.sizes, np.dtype(storage_dtype(step.elements[1])), offers[step.elements]
        taken = operand_codes(design.numerics["products"][offer.arrays[0][0]], kinds[offer.element])
        a, b = (np.where(np.isin(one.view(f"u{one.itemsize}"), taken), one.astype(float), 0) for one in (env[id(value)] for value in op.operands))
        b = b.reshape(many, n, k).transpose(0, 2, 1) if step.transposed else b.reshape(many, k, n)
        found = [results(design, offer, *pair)[0][0] for pair in zip(a.reshape(many, m, k), b, strict=True)]
        return [np.stack(found).astype(f"<u{kind.itemsize}").view(kind).reshape(op.results[0].type.get_shape())]

    return evaluate


__all__ = ["Product", "evaluator", "product_of", "results"]
