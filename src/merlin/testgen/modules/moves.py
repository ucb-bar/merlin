"""Programs in which each way that a design moves data stands between compute steps, in all orders that a compiler has to keep.

The movements take a matrix, and ``way`` 0 and 1 give results of the same shape."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from merlin.contracts.isa.operations import format_rows, steps
from merlin.contracts.numerics.data_format import DataFormat

from .formats import STORED
from .sizes import usable

VECTOR = {"add": torch.add, "mul": torch.mul, "max": torch.maximum, "sub": torch.sub}
FILL = 3


def _slice(x, other, step, axis, way):
    return x.narrow(axis, way * step, x.shape[axis] - step)


def _insert(x, other, step, axis, way):
    return torch.slice_scatter(other, x, axis, way * step, way * step + x.shape[axis])


def _concat(x, other, step, axis, way):
    return torch.cat([x, other][::1 - 2 * way], axis)


def _repeat(x, other, step, axis, way):
    line = x.narrow(axis, way * step, 1)
    return line.repeat(*(x.shape[axis] if i == axis else 1 for i in range(2))) if way else line.expand(*x.shape)


def _transpose(x, other, step, axis, way):
    x = x.transpose(0, 1)
    return torch.cat([x.narrow(axis, step, x.shape[axis] - step), x.narrow(axis, 0, step)], axis) if way else x


def _fill(x, other, step, axis, way):
    if not way:
        return F.pad(x, (0, 0, step, 0) if axis == 0 else (step, 0))
    shape = [step if i == axis else size for i, size in enumerate(x.shape)]
    return torch.cat([x, torch.full(shape, FILL, dtype=x.dtype)], axis)


@dataclass(frozen=True)
class Movement:
    """A movement: the computation that a design needs a row for, the function, the computations that it is in a lowered program, and how
    long its second operand is along the axis."""
    row: str
    run: object
    lowered: tuple
    other: object = None


MOVEMENTS = {
    "slice": Movement("copy", _slice, ("slice",)),
    "insert": Movement("copy", _insert, ("insert_slice",), lambda size, step: size + step),
    "concat": Movement("copy", _concat, ("concat",), lambda size, step: step),
    "repeat": Movement("copy", _repeat, ("broadcast", "gather", "tile", "repeat")),
    "transpose": Movement("transpose", _transpose, ("transpose",)),
    "fill": Movement("fill", _fill, ("fill",)),
}
LOWERED = {name: movement for movement, row in MOVEMENTS.items() for name in row.lowered}


def available(design, formats):
    """{movement: the format in which the device moves data in this way}"""
    found, records = defaultdict(set), design.numerics["formats"]
    for record in usable(design).values():
        kind, result = steps(record)[0], record["results"][0]
        if len(steps(record)) > 1 or not record["operands"][result] or kind == "copy" and sum(
                "host" in places or not design.software["memories"].keys().isdisjoint(places)
                for places in record.get("storage", {}).values()) < 2:
            continue
        for row, _ in format_rows(record):
            found[kind] |= {formats.vector, formats.operand} if row[result] == "bytes" else {
                DataFormat.from_record(row[result], records[row[result]]).element.mlir}
    kinds = {kind: next((one for one in (formats.vector, formats.operand) if one in moved), None) for kind, moved in found.items()}
    return {name: kinds[row.row] for name, row in MOVEMENTS.items() if kinds.get(row.row)}


class Moves(nn.Module):
    """A matrix that every movement of a design moves in turn, along the rows on a tile boundary and along the columns off one. The
    next movement reads the matrix after a part of it was overwritten."""

    def __init__(self, recipe, formats):
        super().__init__()
        self.formats, self.vector, self.multiplies = formats, VECTOR[recipe["vector"]], recipe["multiplies"]
        self.steps, self.movements, shape = recipe["steps"], recipe["movements"], recipe["shape"]
        self.first = _weight((recipe["inner"], shape[1]), formats.operand, formats)
        self.bias = _weight(shape, formats.vector, formats)
        self.others, self.reads = nn.ParameterDict(), nn.ParameterDict()
        for name, kind in self.movements.items():
            value = torch.zeros(shape, dtype=STORED[kind])
            for axis, step in enumerate(self.steps):
                if longer := MOVEMENTS[name].other:
                    self.others[f"{name}_{axis}"] = _weight(
                        [longer(size, step) if i == axis else size for i, size in enumerate(shape)], kind, formats)
            moved = self._twice(name, value)
            self.reads[name] = _weight((moved.shape[1], self.steps[0]) if self.multiplies else moved.shape,
                                       formats.operand if self.multiplies else formats.vector, formats)

    def _move(self, name, value, axis, way):
        return MOVEMENTS[name].run(value, self.others.get(f"{name}_{axis}"), self.steps[axis], axis, way)

    def _twice(self, name, value):
        moved = self._move(name, value, 1, 1)
        return moved.narrow(0, self.steps[1], moved.shape[0] - self.steps[1])

    def _combine(self, a, b):
        return self.vector(a.to(STORED[self.formats.vector]), b.to(STORED[self.formats.vector]))

    def _product(self, a, b):
        return self.formats.factor(a) @ self.formats.factor(b)

    def _write(self, value, part):
        """``value`` with ``part`` in it, cut to fit."""
        axis, step = int(part.shape[0] >= value.shape[0]), self.steps[1]
        size = min(part.shape[axis], value.shape[axis] - step)
        part = part[:value.shape[0], :size] if axis else part[:size, :value.shape[1]]
        return torch.slice_scatter(value, part, axis, step, step + size)

    def forward(self, x):
        value, results = self._product(x, self.first), []
        for name, kind in self.movements.items():
            def keep(value):
                return self.formats.narrow(value) if kind == self.formats.operand else value.to(STORED[kind])

            value = keep(value)
            before = self._combine(value, self.bias)
            joined = self._combine(self._move(name, value, 0, 0), self._move(name, value, 0, 1))
            twice = (self._product if self.multiplies else self._combine)(self._twice(name, value), self.reads[name])
            again = self._combine(value, before)
            value = self._write(value, keep(joined))
            results += [before, joined, twice, again]
        return *results, self._combine(value, self.bias)


def _weight(shape, kind, formats):
    return nn.Parameter(formats.start(torch.randn(*shape), kind), requires_grad=False)


def recipes(design, limits, tile):
    """{program: recipe} of the program for the movements of a design. A recipe holds numbers and names only."""
    movements, vector = available(design, limits.formats), next((name for name in VECTOR if name in limits.done), None)
    return {"moves": {"movements": movements, "vector": vector, "multiplies": limits.requantizes, "inner": tile,
                      "shape": [2 * tile, tile + tile // 4 + 1], "steps": [tile, tile // 4 + 1]}} if movements and vector else {}


def program(recipe, formats):
    """The module of a recipe and its input."""
    x = torch.randn(recipe["shape"][0], recipe["inner"], generator=torch.Generator().manual_seed(0))
    return Moves(recipe, formats), (formats.start(x, formats.operand),)
