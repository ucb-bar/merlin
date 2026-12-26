"""Matrix products that do not fit in the memories of a design, or just fit."""

from __future__ import annotations

from math import isqrt

import torch
from torch import nn

from merlin.contracts.isa.computations import CONTRACTIONS
from merlin.contracts.isa.operations import steps

from .formats import STORED
from .moves import VECTOR
from .sizes import usable

CHAIN = 6


def capacities(design):
    return {name: row["bytes"] for name, row in design.software["memories"].items()}


def places(design):
    """The memories in which the rows of the matrix product keep each factor and the result. A place such as a register file counts
    as the memory that copies fill it from, or empty it to."""
    memories, records = {*design.software["memories"]}, usable(design)
    copies = [(set(places[0]), set(places[1])) for record in records.values()
              if steps(record) == ["copy"] and len(places := [*record.get("storage", {}).values()]) == 2]

    def nearest(start, back):
        seen, now = set(), {*start} - {"host"}
        while now and not now & memories:
            seen |= now
            now = {place for copy in copies if copy[back] & now for place in copy[1 - back]} - seen - {"host"}
        return now & memories

    found = [set(), set(), set()]
    for record in records.values():
        if CONTRACTIONS.intersection(steps(record)):
            names = [*list(record["operands"])[:2], record["results"][0]]
            for i, name in enumerate(names):
                found[i] |= nearest(record.get("storage", {}).get(name, ()), back=int(i < 2))
    return tuple(tuple(sorted(one)) for one in found)


def recipes(design, limits, tile):
    """{program: recipe} with the smallest sizes of each case. All but the exact fit are just too large, and only that one is in whole
    tiles. The chain has CHAIN products whose results are needed until the end."""
    formats, capacity, (first, second, result) = limits.formats, capacities(design), places(design)
    if not (first and second and result):
        return {}
    narrow, wide = (STORED[kind].itemsize for kind in (formats.operand, formats.vector))
    a, b, c = (max(capacity[memory] for memory in memories) for memories in (first, second, result))
    smallest = min(result, key=capacity.get)
    room = capacity[smallest] // wide // (4 if smallest in first + second else 1)

    def alone(size, other):
        """The sides of a factor that does not fit alone, the common one first."""
        common = next(k for k in range(2 * tile - 1, size, tile) if (size // k + 1) * other <= room)
        return common, size // common + 1

    few, side = tile // 4, isqrt(c // wide) + 1
    (k, m), (deep, n) = alone(a // narrow, few), alone(b // narrow, few)
    shapes = {"first_factor": (m, k, few), "second_factor": (few, deep, n), "result": (side, tile, side)}
    for memory in {*first} & {*second}:
        size, m = capacity[memory] // narrow, room // tile - 1
        shapes["both_factors"] = m, size // (m + tile) + 1, tile
        if exact := _exact(size, tile, room, wide // narrow if result == (memory,) else 0):
            shapes["exact_fit"] = exact
    found = {f"memory_strain_{name}": {"shape": list(shape), "products": 1} for name, shape in shapes.items()}
    if vector := next((name for name in VECTOR if name in limits.done), None):
        side = isqrt(max(capacity.values()) // wide // CHAIN) + 1
        found["memory_strain_chain"] = {"shape": [side, tile, side], "products": CHAIN, "vector": vector}
    return found


def _exact(size, tile, room, shared):
    """The shape of whole tiles whose factors, and ``shared`` times its result, fill a memory of ``size`` numbers. Best is one whose
    result fills its own memory, too, then the one with the fewest multiplications."""
    shapes = []
    for m in range(tile, size // tile, tile):
        for n in range(tile, m + 1, tile):
            k, rest = divmod(size - shared * m * n, m + n)
            if k < tile:
                break
            if not rest and not k % tile and (shared or m * n <= room):
                shapes.append((not shared and m * n != room, m * k * n, (m, k, n)))
    return min(shapes)[2] if shapes else None


class MemoryStrain(nn.Module):
    """Products of one matrix. Of several, every result is read once in order and once more in reverse order."""

    def __init__(self, recipe, formats, draw):
        super().__init__()
        self.formats, self.combine = formats, VECTOR.get(recipe.get("vector"))
        self.weights = nn.ParameterList(nn.Parameter(draw(recipe["shape"][1:]), requires_grad=False) for _ in range(recipe["products"]))

    def forward(self, x):
        first, *rest = products = [self.formats.factor(x) @ self.formats.factor(weight) for weight in self.weights]
        if not rest:
            return first
        for value in rest:
            first = self.combine(first, value)
        last = products[-1]
        for value in products[-2::-1]:
            last = self.combine(last, value)
        return first, last


def program(recipe, formats):
    """The module of a recipe and its input. All numbers are -1, 0 and 1, so that no order of a sum rounds it."""
    generator = torch.Generator().manual_seed(0)

    def draw(shape):
        return formats.start(sum(sign * torch.randint(0, 2, shape, generator=generator) for sign in (1, -1)).float(), formats.operand)

    return MemoryStrain(recipe, formats, draw), (draw(recipe["shape"][:2]),)
