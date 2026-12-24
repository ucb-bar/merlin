"""The sizes that the modules get on a design. They follow the tile of its matrix products.

A size is a multiple of the tile wherever a module tests something else. Only a module with ``sweep`` tests how a compiler
splits and pads a matrix product m x k x n. It gets the shapes that the study panel derives from a tile
(:mod:`merlin.testgen.workload.study_geometry`): each size alone at powers of two and on both sides of the first two tile
boundaries, and several sizes at 1 or just below a tile at the same time.
"""

from __future__ import annotations

from merlin.contracts.isa.operations import format_rows, steps
from merlin.testgen.isa.sizes import Description, extents
from merlin.testgen.workload.study_geometry import AXES, shape_probes


def tile_of(design):
    """The largest tile of the matrix products of a design. The tiles of its other ones divide it."""
    target, found = Description(design), set()
    for name, record in target.operations.items():
        if "matmul" not in steps(record) or target.forbidden(name):
            continue
        for _, row in format_rows(record):
            try:
                found |= {extent.tile for extent in extents(target, name, row).values()}
            except ValueError:          # the description leaves something open
                continue
    return max(found, default=target.tile)


def usual(tile):
    """The sizes by name. A few tokens are enough, and like most sequences they do not fill a tile."""
    return {"tokens": tile // 4, "width": tile}


def around(tile):
    """{label: sizes} of matrix products around one tile: the shapes of the study panel, and one with a partial tile in every
    direction. The label names the sizes that differ from the tile."""
    whole, found = (tile,) * len(AXES), {}
    for shape in sorted({whole, (tile + 1,) * len(AXES), *(shape for shape, _ in shape_probes(whole, whole))}):
        changed = [(axis, size) for axis, size in zip(AXES, shape) if size != tile] or list(zip(AXES, shape))
        found["".join(axis for axis, _ in changed) + str(changed[0][1])] = dict(zip(AXES, shape))
    return found
