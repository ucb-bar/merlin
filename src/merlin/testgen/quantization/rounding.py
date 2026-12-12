"""Generate finite ordered-MAC rounding cases.

The parity vectors come from merlin-full-model e7df771e8,
examples/atlas/target/probe_native_numerics.py::_cases (bf16_ties).
Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR), Apache-2.0.
"""

from pathlib import Path

import ml_dtypes
import numpy as np

from merlin.verification.ordered_fp8 import ordered_bf16_words

from .floating import _quantized_bytes, replay


def rounding_inputs(recipe):
    """Return logical A[M,K], B[K,N] exposing a tie at a power of two, when representable."""
    if (
        recipe["accumulator_dtype"],
        recipe["rounding"],
        recipe["reduction_order"],
        recipe["reduction_cadence"],
    ) != ("bf16", "rne", "index_sequential", "per_step"):
        return None
    m, n, k = recipe["tile_mnk"]
    if k < 3:
        return None
    # At 2**precision, one is exactly half an ULP. Factor both it and one into admissible operands.
    precision = ml_dtypes.finfo(ml_dtypes.bfloat16).nmant + 1
    lhs_factor = 2.0 ** (precision // 2)
    rhs_factor = 2.0 ** (precision - precision // 2)
    unit_factor = 1.0 / lhs_factor
    if (
        min(unit_factor, lhs_factor, rhs_factor) < recipe["min_normal"]
        or max(lhs_factor, rhs_factor) > recipe["max_magnitude"]
    ):
        return None
    a = np.zeros((m, k), dtype=np.float32)
    b = np.zeros((k, n), dtype=np.float32)
    a[0, :3] = lhs_factor
    b[:3, 0] = (rhs_factor, unit_factor, -rhs_factor)
    if n > 1:
        b[:3, 1] = (rhs_factor, -rhs_factor, unit_factor)
    if m >= 2 and n >= 5:
        # The donor stores one N-by-K weight row per output. Here B is logical K-by-N.
        a[1, :3] = (1.0, 1 / 16, 1 / 16)
        b[:3, 2:5] = np.array(
            [[1, 1 / 8, 1 / 16], [1, 0, 1 / 16], [-1, 0, -1 / 16]], dtype=np.float32
        ).T
    return a, b


def write_rounding_boundary(directory: Path, recipe: dict) -> Path | None:
    """Save independent evidence and replay the boundary on the already captured product."""
    inputs = rounding_inputs(recipe)
    if inputs is None:
        return None
    a, b = inputs
    w = np.ascontiguousarray(b.T if recipe["transpose_weights"] else b)
    lhs, rhs = (_quantized_bytes(v, recipe) for v in (a, w))
    expected = ordered_bf16_words(lhs, rhs if recipe["transpose_weights"] else rhs.T)
    # Exact accumulation returns one in both columns. The ordered tie loses one in the first.
    one = np.array(1, dtype=ml_dtypes.bfloat16).view(np.uint16).item()
    if expected[0, 0] != 0 or (b.shape[1] > 1 and expected[0, 1] != one):
        raise ValueError(
            "the generated inputs do not discriminate the declared rounding order"
        )
    path = directory / "rounding.npz"
    np.savez(path, lhs=a, rhs=w, lhs_fp8=lhs, rhs_fp8=rhs, result_bf16=expected)
    replay(directory, tensor_file=path.name)
    return path
