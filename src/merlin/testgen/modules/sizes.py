"""One input shape per module or a sweep over the three axes of a product.

Adapted from ucb-bar/merlin at 14cb00f0ff (branch feat/compiler-from-spec).
"""

from __future__ import annotations

from merlin.testgen.workload.study_geometry import AXES, landmarks


def usual(tile):
    """The sizes by name. Use the longest tile extent as the width of general modules."""
    return {"tokens": max(1, tile // 4), "width": tile, "hidden": 2 * tile}


def around(mkn):
    """Rotate the landmarks on each axis, including both sides of rectangular tile boundaries."""
    axes = [landmarks(extent) for extent in mkn]
    shapes = [tuple(mkn), (1, 1, 1), tuple(max(1, size - 1) for size in mkn)]
    for index in range(max(map(len, axes))):
        shapes.append(tuple(sizes[(index + axis * (len(sizes) // 3)) % len(sizes)]
                            for axis, sizes in enumerate(axes)))
    return {"x".join(map(str, shape)): dict(zip(AXES, shape, strict=True)) for shape in shapes}
