"""Transpose stored weights once, when they are bound, instead of on every inference.

A captured ``x @ W.T`` reads its weight through a ``linalg.transpose`` of the
function argument. When an argument is a parameter, buffer or constant and every use of it
is a transpose with one permutation, the argument takes the transposed type, the
transposes are removed, and the layout is recorded so the binding applies it to
the stored tensor. The program computes the same values from the same bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from xdsl.dialects.builtin import NoneAttr, TensorType
from xdsl.dialects.linalg.ops import TransposeOp, YieldOp
from xdsl.dialects.tensor import EmptyOp, ExtractOp
from xdsl.rewriter import Rewriter

#: Argument kinds bound from the bundle's stored weights when the program is built. Session
#: bindings, which carry one program's results into another, only target ``input`` arguments.
STORED = ("parameter", "buffer", "constant")


@dataclass(frozen=True)
class WeightLayout:
    argument: int
    name: str
    permutation: tuple[int, ...]
    stored_shape: tuple[int, ...]
    bound_shape: tuple[int, ...]

    def record(self) -> dict[str, Any]:
        return {"argument": self.argument, "name": self.name, "permutation": list(self.permutation),
                "stored_shape": list(self.stored_shape), "bound_shape": list(self.bound_shape)}


def _permutation(op) -> tuple[int, ...]:
    return tuple(op.permutation.get_values())


def bind_weight_layouts(function: Any, kinds: dict[int, str], names: dict[int, str]) -> list[WeightLayout]:
    layouts = []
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
    return layouts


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


def fold_extract_permutations(function) -> int:
    """Fold private host operand permutations into scalar reads (donor f9429636c).

    Every user must extract one original element. Rewriting just its indices
    preserves the order of all arithmetic, including reductions in nested loops.
    """
    folded = 0
    for op in list(function.body.block.ops):
        if not isinstance(op, TransposeOp) or "prov.int8_conversion" in op.attributes:
            continue
        if len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1:
            continue
        source, = op.inputs
        output, = op.results
        if not all(isinstance(v.type, TensorType) and isinstance(v.type.encoding, NoneAttr)
                   for v in (source, output)):
            continue
        body = op.body.block
        if (len(body.ops) != 1 or not isinstance(body.last_op, YieldOp)
                or tuple(body.last_op.operands) != (body.args[0],)):
            continue
        axes = _permutation(op)
        shape = source.type.get_shape()
        if (sorted(axes) != list(range(len(shape))) or output.type.get_shape() != tuple(shape[i] for i in axes)
                or output.type.element_type != source.type.element_type):
            continue
        readers = [use.operation for use in output.uses]
        if not readers or any(not isinstance(read, ExtractOp) or read.tensor is not output for read in readers):
            continue
        inverse = [axes.index(i) for i in range(len(axes))]
        for read in readers:
            indices = read.indices
            read.operands = [source, *(indices[i] for i in inverse)]
        destination, = op.outputs
        Rewriter.erase_op(op)
        if isinstance(destination.owner, EmptyOp) and not destination.uses:
            Rewriter.erase_op(destination.owner)
        folded += 1
    return folded
