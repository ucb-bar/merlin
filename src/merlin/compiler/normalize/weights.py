"""Transpose stored weights once, when they are bound, instead of on every inference.

A captured ``x @ W.T`` reads its weight through a ``linalg.transpose`` of the
function argument. When an argument is a parameter, buffer or constant and every use of it
is a transpose with one permutation, the argument takes the transposed type, the
transposes are removed, and the layout is recorded so the binding applies it to
the stored tensor. The program computes the same values from the same bytes.

A convolution captured as a product reads ``flatten(W).T`` instead: its filters are the
leading axes of ``W`` and the product wants them last. Moving those axes to the end of the
stored tensor leaves only the reshape.

A captured convolution reads its filters first, ``FCHW``. They are stored last, ``HWCF``, as a
product over the window reads them, and the program keeps the transpose that names ``FCHW``.

A float matmul mapping can load its weight by the other axis. Then the weight keeps its layout, and the dispatch takes it as
it is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, IntegerAttr, TensorType, i64
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.discovery.contraction import float_products
from merlin.compiler.frontend import ir
from merlin.compiler.interface.moves import casts, swaps

#: Argument kinds bound from the bundle's stored weights when the program is built. Session
#: bindings, which carry one program's results into another, only target ``input`` arguments.
STORED = ("parameter", "buffer", "constant")

#: The stored axes of ``FCHW`` filters, and the transpose that reads them back.
FILTERS_LAST, FILTERS_FIRST = (2, 3, 1, 0), (3, 2, 0, 1)


@dataclass(frozen=True)
class WeightLayout:
    argument: int
    name: str
    permutation: tuple[int, ...]
    stored_shape: tuple[int, ...]
    bound_shape: tuple[int, ...]

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> WeightLayout:
        return cls(record["argument"], record["name"], tuple(record["permutation"]),
                   tuple(record["stored_shape"]), tuple(record["bound_shape"]))

    def record(self) -> dict[str, Any]:
        return {"argument": self.argument, "name": self.name, "permutation": list(self.permutation),
                "stored_shape": list(self.stored_shape), "bound_shape": list(self.bound_shape)}


def _permutation(op) -> tuple[int, ...]:
    return tuple(op.permutation.get_values())


def bind_weight_layouts(function: Any, kinds: dict[int, str], names: dict[int, str], designs=(),
                        supports_region=None) -> list[WeightLayout]:
    layouts, taken, ops = [], {}, tuple(function.body.block.ops)
    for design in designs:
        for region in float_products(design, ops):
            if supports_region is None or supports_region(region):
                taken.setdefault(ops[region["ops"][0]], []).append(region["parameters"]["transposed"])
    turned = {root for root, transposed in taken.items() if all(transposed)}
    for arg in list(function.body.block.args):
        if kinds.get(arg.index) not in STORED or not arg.uses:
            continue
        users = [use.operation for use in arg.uses]
        if any(u.name != "linalg.transpose" or u.operands[0] is not arg for u in users):
            continue
        permutations = {_permutation(u) for u in users}
        if len(permutations) != 1:
            continue
        permutation = permutations.pop()
        if permutation == tuple(range(len(permutation))):
            continue
        if permutation == FILTERS_FIRST and all(_only_filters(u.results[0]) for u in users):
            continue  # already stored as the convolution's product reads them
        if all(_only_factors(u, turned) for u in users):
            continue
        stored = arg.type
        bound = TensorType(stored.element_type, [stored.get_shape()[p] for p in permutation])
        if any(u.results[0].type != bound for u in users):
            continue
        index = arg.index
        function.replace_argument_type(index, bound, Rewriter())
        arg = function.body.block.args[index]
        for user in users:
            user.results[0].replace_all_uses_with(arg)
            Rewriter.erase_op(user)
        layouts.append(WeightLayout(index, names.get(index, ""), permutation, tuple(stored.get_shape()),
                                    tuple(bound.get_shape())))
    by_argument = {layout.argument: layout for layout in layouts}
    for arg in list(function.body.block.args):
        if kinds.get(arg.index) not in STORED or (found := _flattened_transposes(arg)) is None:
            continue
        leading, transposes = found
        shape = arg.type.get_shape()
        rotation = (*range(leading, len(shape)), *range(leading))
        index, element = arg.index, arg.type.element_type
        function.replace_argument_type(index, TensorType(element, [shape[axis] for axis in rotation]), Rewriter())
        arg = function.body.block.args[index]
        for transpose in transposes:
            result = transpose.results[0]
            group = ArrayAttr([ArrayAttr([IntegerAttr(axis, i64) for axis in range(len(shape))])])
            flat = tensor.CollapseShapeOp.create(operands=[arg], result_types=[TensorType(element, [prod(shape)])],
                                                 properties={"reassociation": group})
            pair = ArrayAttr([ArrayAttr([IntegerAttr(axis, i64) for axis in range(2)])])
            view = tensor.ExpandShapeOp(flat.results[0], [], pair, result.type.get_shape(), result.type)
            Rewriter.replace_op(transpose, [flat, view])
        earlier = by_argument.get(index)
        stored_shape = earlier.stored_shape if earlier else tuple(shape)
        permutation = tuple(earlier.permutation[axis] for axis in rotation) if earlier else rotation
        by_argument[index] = WeightLayout(index, names.get(index, ""), permutation, stored_shape,
                                          tuple(arg.type.get_shape()))
    for arg in list(function.body.block.args):
        if kinds.get(arg.index) not in STORED or not _only_filters(arg):
            continue
        index, read, users, earlier = arg.index, arg.type, list(arg.uses), by_argument.get(arg.index)
        shape = tuple(read.get_shape())
        bound = tuple(shape[axis] for axis in FILTERS_LAST)
        function.replace_argument_type(index, TensorType(read.element_type, bound), Rewriter())
        empty = tensor.EmptyOp([], read)
        view = TransposeOp(function.body.block.args[index], empty.tensor,
                           DenseArrayBase.from_list(i64, FILTERS_FIRST), read)
        Rewriter.insert_op([empty, view], InsertPoint.at_start(function.body.block))
        for use in users:
            use.operation.operands[use.index] = view.results[0]
        permutation = tuple(earlier.permutation[axis] for axis in FILTERS_LAST) if earlier else FILTERS_LAST
        by_argument[index] = WeightLayout(index, names.get(index, ""), permutation,
                                          earlier.stored_shape if earlier else shape, bound)
    return [by_argument[index] for index in sorted(by_argument)]


def _only_filters(value) -> bool:
    """Whether captured convolutions, which read ``FCHW`` filters, are the only readers of ``value``."""
    return bool(value.uses) and all(
        use.index == 1 and len(value.type.get_shape()) == 4 and ir.integer_contraction(use.operation)
        for use in value.uses)


def _only_factors(transpose, products) -> bool:
    """Whether some of ``products``, which read it as their second factor, are the only readers of a transposed matrix."""
    widened = [use.operation for use in transpose.results[0].uses]
    return swaps(transpose) and all(
        casts(op, arith.ExtFOp) and all(use.index == 1 and use.operation in products for use in op.results[0].uses)
        for op in widened)


def _flattened_transposes(arg) -> tuple[int, list[Any]] | None:
    """The transposes that are the only readers of ``arg`` as a matrix of its leading and trailing axes."""
    shape = arg.type.get_shape()
    views, transposes = [use.operation for use in arg.uses], []
    while views:
        view = views.pop()
        if view.name not in ("tensor.collapse_shape", "tensor.expand_shape") or not view.results[0].uses:
            return None
        for use in view.results[0].uses:
            if use.operation.name != "linalg.transpose":
                views.append(use.operation)
            elif use.index == 0 and _permutation(use.operation) == (1, 0):
                transposes.append(use.operation)
            else:
                return None
    rows = {transpose.operands[0].type.get_shape()[0] for transpose in transposes}
    leading = next((axis for axis in range(1, len(shape)) if {prod(shape[:axis])} == rows), None)
    return None if leading is None else (leading, transposes)


def source_with_bound_inputs(source: str, layouts: list[WeightLayout]) -> str:
    """Express the original computation over the physical input buffers for proof.

    Introduce only the inverse of each entry permutation. All original uses,
    including reshapes and repeated reads, still see the stored tensor.
    """
    module = ir.parse(source)
    function = ir.entry_function(module)
    block = function.body.block
    seen = set()
    for layout in layouts:
        index, order = layout.argument, layout.permutation
        if type(index) is not int or not 0 <= index < len(block.args) or index in seen:
            raise ValueError("invalid or duplicate bound input")
        seen.add(index)
        original = block.args[index]
        stored = original.type
        shape = tuple(stored.get_shape())
        if (shape != layout.stored_shape or not all(type(axis) is int for axis in order)
                or sorted(order) != list(range(len(shape)))
                or tuple(shape[i] for i in order) != layout.bound_shape):
            raise ValueError("invalid physical input permutation")
        users = list(original.uses)
        function.replace_argument_type(index, TensorType(stored.element_type, layout.bound_shape), Rewriter())
        inverse = tuple(order.index(i) for i in range(len(order)))
        empty = tensor.EmptyOp([], stored)
        restore = TransposeOp(block.args[index], empty.tensor, DenseArrayBase.from_list(i64, inverse), stored)
        Rewriter.insert_op([empty, restore], InsertPoint.at_start(block))
        for use in users:
            use.operation.operands[use.index] = restore.results[0]
    ir.verify(module)
    return ir.print_generic(module)


def bind_layouts(layouts: list[WeightLayout], arguments: list[Any]) -> list[Any]:
    """Apply recorded layouts to the arguments of the prepared signature."""
    bound = list(arguments)
    for layout in layouts:
        value = np.asarray(bound[layout.argument])
        if tuple(value.shape) != layout.stored_shape:
            raise ValueError(f"argument {layout.argument} ({layout.name}) has shape {value.shape}, "
                             f"expected {layout.stored_shape}")
        bound[layout.argument] = np.ascontiguousarray(np.transpose(value, layout.permutation))
    return bound
