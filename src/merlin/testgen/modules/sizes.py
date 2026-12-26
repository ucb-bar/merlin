"""The sizes that the modules get on a design. They follow the tile of its matrix products.

A size is a multiple of the tile wherever a module tests something else. Only a module with ``sweep`` tests how a compiler
splits and pads a matrix product m x k x n. Its sizes are those of the study panel (:mod:`merlin.testgen.workload.
study_geometry`): powers of two inside a tile, and both sides of the first two tile boundaries.
"""

from __future__ import annotations

from merlin.contracts.isa.operations import format_rows, operations, steps
from merlin.contracts.isa.policy import forbidden
from merlin.testgen.isa.sizes import Description, extents
from merlin.testgen.workload.study_geometry import AXES, landmarks


def usable(design):
    """The operations of a design without those that its compilers may not use."""
    banned = forbidden(design).keys()
    return {name: record for name, record in operations(design.isa).items() if banned.isdisjoint(record["instructions"])}


def tile_of(design):
    """The largest tile of the matrix products of a design. The tiles of its other ones divide it."""
    target, found = Description(design), set()
    for name, record in usable(design).items():
        if "matmul" not in steps(record):
            continue
        for _, row in format_rows(record):
            try:
                found |= {extent.tile for extent in extents(target, name, row).values()}
            except ValueError:          # the description leaves something open
                continue
    return max(found, default=target.tile)


def usual(tile):
    """The sizes by name. A few tokens are enough, and like most sequences they do not fill a tile. The hidden layer of a
    feed-forward block is wider than its input, so its products take two tiles."""
    return {"tokens": tile // 4, "width": tile, "hidden": 2 * tile}


def around(tile):
    """{label: sizes} of matrix products around a tile. The first shapes are one tile, a single number, and one less than a tile.
    After them each size occurs once as m, once as k and once as n, always next to two other sizes."""
    sizes = landmarks(tile)
    third = len(sizes) // 3
    shapes = [(size,) * 3 for size in (tile, 1, tile - 1)]
    shapes += [tuple(sizes[(i + axis * third) % len(sizes)] for axis in range(3)) for i in range(len(sizes))]
    return {"x".join(map(str, shape)): dict(zip(AXES, shape)) for shape in shapes}
