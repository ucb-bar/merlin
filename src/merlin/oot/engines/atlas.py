"""Atlas packed matrix DRAM ABI shared by candidate compilers and Penguin.

Adapted from _place and _pack_tiled in src/merlin/perf/workload_gen.py at
merlin-full-model e7df771e8. Copyright 2025-2026 UCB-BAR, Apache-2.0.
"""

import numpy as np


def dram_bases(lhs_bytes: int, weight_bytes: int, guard: int) -> tuple[int, int, int]:
    """Keep the original half-page tile slots and extend them for larger packed matrices."""
    base = 0x90000000
    slot = 2048
    weights = base + ((lhs_bytes + slot - 1) // slot) * slot
    result = weights + ((weight_bytes + guard + slot - 1) // slot) * slot
    return base, weights, result


def pack_tiles(matrix, height, width):
    """Pad the two outer edges and lay out dense tiles in row-major tile order."""
    rows, cols = matrix.shape
    padded = np.pad(matrix, ((0, -rows % height), (0, -cols % width)))
    return (
        padded.reshape(padded.shape[0] // height, height, -1, width)
        .transpose(0, 2, 1, 3)
        .tobytes()
    )


def unpack_tiles(raw, height, width, rows, cols):
    """Assemble logical rows and columns from a sequence of dense little-endian BF16 tiles."""
    grid = ((rows + height - 1) // height, (cols + width - 1) // width)
    tiles = np.frombuffer(raw, "<u2").reshape(*grid, height, width)
    return tiles.transpose(0, 2, 1, 3).reshape(grid[0] * height, -1)[:rows, :cols]
