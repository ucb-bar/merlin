"""Derive shape and layout obligations from tensor signatures and mapping geometry.

From refactor/incremental-migration at 1f0e21cce, testgen/workload/study_geometry.py.
"""

from itertools import combinations

AXES = ("m", "k", "n")


def landmarks(tile):
    """Cover low lane utilization and both sides of the first two tile multiples."""
    if tile < 1:
        raise ValueError("tile extent must be positive")
    powers = {1 << bit for bit in range((tile - 1).bit_length())}
    return tuple(sorted(powers | {max(1, tile - 1), tile, tile + 1, 2 * tile - 1, 2 * tile, 2 * tile + 1}))


def shape_probes(anchor, tile):
    """Vary each logical axis and all pairs of narrow axes against one unchanged extent."""
    for index, (axis, width) in enumerate(zip(AXES, tile, strict=True)):
        for extent in landmarks(width):
            shape = list(anchor)
            shape[index] = extent
            yield tuple(shape), f"axis:{axis}:{extent}"
    for indices in (*combinations(range(len(tile)), 2), tuple(range(len(tile)))):
        if any(tile[index] == 1 for index in indices):
            continue
        for end in (False, True):
            shape = list(anchor)
            for index in indices:
                shape[index] = tile[index] - 1 if end else 1
            axes = "".join(AXES[index] for index in indices)
            yield tuple(shape), f"joint:{axes}:{'last' if end else 'first'}"
