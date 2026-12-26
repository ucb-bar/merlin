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
    x, axis = x.transpose(0, 1), 1 - axis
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


class Mover(nn.Module):
    """The movements of a design for one matrix, with ``steps`` {axis: how far}, and the vector operation that reads what they give."""

    def __init__(self, recipe, formats, shape, steps):
        super().__init__()
        self.formats, self.vector, self.movements, self.steps = formats, VECTOR[recipe["vector"]], recipe["movements"], steps
        self.others = nn.ParameterDict({
            f"{name}_{axis}": weight([longer(size, step) if i == axis else size for i, size in enumerate(shape)], kind, formats)
            for name, kind in self.movements.items() if (longer := MOVEMENTS[name].other) for axis, step in steps.items()})

    def keep(self, name, value):
        """``value`` in the format that a movement moves."""
        kind = self.movements[name]
        return self.formats.narrow(value) if kind == self.formats.operand else value.to(STORED[kind])

    def move(self, name, value, axis, way):
        return MOVEMENTS[name].run(value, self.others.get(f"{name}_{axis}"), self.steps[axis], axis, way)

    def combine(self, a, b):
        return self.vector(a.to(STORED[self.formats.vector]), b.to(STORED[self.formats.vector]))


class Moves(Mover):
    """A matrix that every movement of a design moves in turn, along the rows on a tile boundary and along the columns off one. The
    next movement reads the matrix after a part of it was overwritten."""

    def __init__(self, recipe, formats):
        shape = recipe["shape"]
        super().__init__(recipe, formats, shape, dict(enumerate(recipe["steps"])))
        self.multiplies, self.reads = recipe["multiplies"], nn.ParameterDict()
        self.first = weight((recipe["inner"], shape[1]), formats.operand, formats)
        self.bias = weight(shape, formats.vector, formats)
        for name, kind in self.movements.items():
            moved = self._twice(name, torch.zeros(shape, dtype=STORED[kind]))
            self.reads[name] = weight((moved.shape[1], self.steps[0]) if self.multiplies else moved.shape,
                                      formats.operand if self.multiplies else formats.vector, formats)

    def _twice(self, name, value):
        moved = self.move(name, value, 1, 1)
        return moved.narrow(0, self.steps[1], moved.shape[0] - self.steps[1])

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
        for name in self.movements:
            value = self.keep(name, value)
            before = self.combine(value, self.bias)
            joined = self.combine(self.move(name, value, 0, 0), self.move(name, value, 0, 1))
            twice = (self._product if self.multiplies else self.combine)(self._twice(name, value), self.reads[name])
            again = self.combine(value, before)
            value = self._write(value, self.keep(name, joined))
            results += [before, joined, twice, again]
        return *results, self.combine(value, self.bias)


def weight(shape, kind, formats):
    return nn.Parameter(formats.start(torch.randn(*shape), kind), requires_grad=False)


def used(design, limits):
    """The movements of a design and the vector operation that reads what they give, or nothing."""
    movements, vector = available(design, limits.formats), next((name for name in VECTOR if name in limits.done), None)
    return {"movements": movements, "vector": vector} if movements and vector else {}


def recipes(design, limits, tile):
    """{program: recipe} of the program for the movements of a design. A recipe holds numbers and names only."""
    common = used(design, limits)
    return {"moves": {**common, "multiplies": limits.requantizes, "inner": tile, "shape": [2 * tile, tile + tile // 4 + 1],
                      "steps": [tile, tile // 4 + 1]}} if common else {}


def program(recipe, formats):
    """The module of a recipe and its input."""
    x = torch.randn(recipe["shape"][0], recipe["inner"], generator=torch.Generator().manual_seed(0))
    return Moves(recipe, formats), (formats.start(x, formats.operand),)
