"""One-factor E8M0 scale sweep using pinned Atlas RTL FP8 packing semantics."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

OFFSETS = (-2, -1, 0, 1, 2)


def sweep_scales(
    *,
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_code: int,
    weight_code: int,
    source_output: torch.Tensor,
    compute: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    metrics: Callable[[torch.Tensor, torch.Tensor], dict],
    numerics: object,
) -> list[dict]:
    """Report independent A/W scale changes against the same f32 output.

    The compute callback uses unpacked FP8 values and ideal float arithmetic.
    These rows are format error, not execution through an Atlas kernel.
    """

    cache: dict[tuple[str, int], tuple[torch.Tensor, dict]] = {}

    def quantize(name: str, tensor: torch.Tensor, code: int) -> tuple[torch.Tensor, dict]:
        key = (name, code)
        if key not in cache:
            scale = math.ldexp(1.0, code - 127)
            packed = numerics.to_fp8(tensor, code)
            restored = numerics.from_fp8(packed, code)
            cache[key] = (
                restored.float(),
                {
                    "e8m0_code": code,
                    "e8m0_scale": scale,
                    "elements": tensor.numel(),
                    "saturation_candidates": int((tensor.float().abs() / scale > 448).sum()),
                    "flushed_nonzero": int(((tensor != 0) & (packed == 0)).sum()),
                    "error_after_unpack": metrics(restored.float(), tensor.float()),
                },
            )
        return cache[key]

    rows = []
    for axis in ("activation", "weight"):
        for offset in OFFSETS:
            if axis == "weight" and offset == 0:
                continue
            a_code = activation_code + (offset if axis == "activation" else 0)
            w_code = weight_code + (offset if axis == "weight" else 0)
            if not 0 <= a_code <= 254 or not 0 <= w_code <= 254:
                continue
            a, a_record = quantize("activation", activation, a_code)
            w, w_record = quantize("weight", weight, w_code)
            output = compute(a, w)
            rows.append(
                {
                    "axis": axis if offset else "baseline",
                    "offset": offset,
                    "activation": a_record,
                    "weight": w_record,
                    "output_error": metrics(output, source_output),
                }
            )
    return rows
