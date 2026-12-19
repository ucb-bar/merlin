"""Reorder stored weights once, when they are bound, instead of on every inference.

A stored argument (parameter, buffer or constant) often reaches its consumer through
layout operations only: ``linalg.transpose``, ``tensor.collapse_shape`` and
``tensor.expand_shape``. A captured ``x @ W.T`` reads ``W`` through one transpose; a
convolution lowered to a product can read its kernel through a flattening reshape and a
transpose. These operations only reorder elements, so their result is a fixed function
of the stored tensor.

From each stored argument the pass follows the operations that are the only user of the
value before them, up to the last transpose on that path. The argument takes the type of
that transpose's result, the operations are removed, and the layout records them as
steps that the binding replays on the stored tensor. The program computes the same values
from the same bytes. Reshapes after the last transpose stay in the program, since they
move no data; a value with several users ends the path, since its users may need
different layouts (common subexpression elimination runs first, so identical uses are
already one operation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from xdsl.dialects.builtin import TensorType
from xdsl.rewriter import Rewriter

#: Argument kinds bound from the bundle's stored weights when the program is built. Session
#: bindings, which carry one program's results into another, only target ``input`` arguments.
STORED = ("parameter", "buffer", "constant")
#: Operations that reorder or regroup elements and change nothing else.
LAYOUT_OPERATIONS = ("linalg.transpose", "tensor.collapse_shape", "tensor.expand_shape")

#: ``("transpose", permutation)`` or ``("reshape", shape)``, with ``numpy`` semantics.
Step = tuple[str, tuple[int, ...]]


@dataclass(frozen=True)
class WeightLayout:
    argument: int
    name: str
    steps: tuple[Step, ...]
    stored_shape: tuple[int, ...]
    bound_shape: tuple[int, ...]

    def record(self) -> dict[str, Any]:
        """A single transpose keeps the ``permutation`` form; any other path lists its ``steps``."""
        row: dict[str, Any] = {"argument": self.argument, "name": self.name}
        if len(self.steps) == 1 and self.steps[0][0] == "transpose":
            row["permutation"] = list(self.steps[0][1])
        else:
            row["steps"] = [{kind: list(value)} for kind, value in self.steps]
        return {**row, "stored_shape": list(self.stored_shape), "bound_shape": list(self.bound_shape)}

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> WeightLayout:
        if "permutation" in row:
            steps = (("transpose", tuple(row["permutation"])),)
        else:
            steps = tuple((kind, tuple(value)) for step in row["steps"] for kind, value in step.items())
        return cls(row["argument"], row["name"], steps, tuple(row["stored_shape"]), tuple(row["bound_shape"]))

    def apply(self, value: Any) -> np.ndarray:
        """The stored tensor in its bound layout."""
        value = np.asarray(value)
        if tuple(value.shape) != self.stored_shape:
            raise ValueError(f"argument {self.argument} ({self.name}) has shape {value.shape}, "
                             f"expected {self.stored_shape}")
        for kind, parameter in self.steps:
            value = np.transpose(value, parameter) if kind == "transpose" else np.reshape(value, parameter)
        return np.ascontiguousarray(value)


def _static(value) -> bool:
    return isinstance(value.type, TensorType) and all(d >= 0 for d in value.type.get_shape())


def _layout_path(argument) -> list[Any]:
    """The layout operations from ``argument`` through the last transpose that only it feeds."""
    path, value = [], argument
    while True:
        uses = list(value.uses)
        if len(uses) != 1:
            break
        op = uses[0].operation
        if (op.name not in LAYOUT_OPERATIONS or uses[0].index != 0 or len(op.results) != 1
                or not _static(op.results[0])):
            break
        path.append(op)
        value = op.results[0]
    while path and path[-1].name != "linalg.transpose":
        path.pop()
    return path


def _step(op) -> Step:
    if op.name == "linalg.transpose":
        return "transpose", tuple(op.permutation.get_values())
    return "reshape", tuple(op.results[0].type.get_shape())


def _simplify(steps: tuple[Step, ...], shape: tuple[int, ...]) -> tuple[Step, ...]:
    """Merge neighbouring steps of one kind and drop steps that change nothing."""
    while True:
        merged: list[Step] = []
        current = shape
        for kind, value in steps:
            following = tuple(current[i] for i in value) if kind == "transpose" else value
            if (value == tuple(range(len(value)))) if kind == "transpose" else (following == current):
                continue
            if merged and merged[-1][0] == kind:
                previous = merged.pop()[1]
                value = tuple(previous[i] for i in value) if kind == "transpose" else value
            merged.append((kind, value))
            current = following
        if tuple(merged) == steps:
            return steps
        steps = tuple(merged)


def bind_weight_layouts(function: Any, kinds: dict[int, str], names: dict[int, str]) -> list[WeightLayout]:
    layouts = []
    for argument in list(function.body.block.args):
        if kinds.get(argument.index) not in STORED or not _static(argument):
            continue
        path = _layout_path(argument)
        if not path:
            continue
        index, stored = argument.index, tuple(argument.type.get_shape())
        end = path[-1].results[0]
        function.replace_argument_type(index, end.type, Rewriter())
        end.replace_all_uses_with(function.body.block.args[index])
        for op in reversed(path):
            Rewriter.erase_op(op)
        layouts.append(WeightLayout(index, names.get(index, ""), _simplify(tuple(map(_step, path)), stored),
                                    stored, tuple(end.type.get_shape())))
    return layouts


def compose_layouts(earlier: list[WeightLayout], later: list[WeightLayout]) -> list[WeightLayout]:
    """One layout per argument after binding twice: ``later`` continues from ``earlier``'s bound shape.

    A composed layout that changes nothing is dropped."""
    layouts = {layout.argument: layout for layout in earlier}
    for layout in later:
        first = layouts.get(layout.argument)
        if first is not None:
            layout = WeightLayout(layout.argument, first.name or layout.name,
                                  _simplify(first.steps + layout.steps, first.stored_shape),
                                  first.stored_shape, layout.bound_shape)
        layouts[layout.argument] = layout
    return [layout for _, layout in sorted(layouts.items())
            if layout.steps or layout.stored_shape != layout.bound_shape]


def bind_layouts(layouts: list[WeightLayout], arguments: list[Any]) -> list[Any]:
    """Apply recorded layouts to the arguments of the prepared signature."""
    bound = list(arguments)
    for layout in layouts:
        bound[layout.argument] = layout.apply(bound[layout.argument])
    return bound
