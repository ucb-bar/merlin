#!/usr/bin/env python3
"""Replay a measured Atlas softmax and isolate denominator rounding loss.

Counterfactual reductions here are arithmetic estimates, not compiled device
programs or measured cycle counts. The selected reduction is required to match
the saved device output at every BF16 cell before reporting alternatives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def f32(code: np.ndarray) -> np.ndarray:
    return (np.asarray(code, dtype=np.uint32) << 16).view(np.float32)


def bf16_rne(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_chop(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def summary(values: np.ndarray) -> dict[str, float]:
    return {"min": float(values.min()), "mean": float(values.mean()), "max": float(values.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-mlir-root", type=Path, required=True)
    parser.add_argument("--prepare-files", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    sys.path.insert(0, str(args.atlas_mlir_root.resolve() / "python"))
    from atlas_mlir_native.exp_lane import vexp_bf16_bits
    from atlas_mlir_native.recip_lane import vrecip_bf16_bits

    profile_raw = args.profile.read_bytes()
    profile = json.loads(profile_raw)
    if (
        profile["schema"] != "merlin.atlas_pi05_expert_real_softmax_profile.v1"
        or profile["score_shape"] != [1, 8, 50, 1018]
        or profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or profile["numerics"] != "rtl"
    ):
        raise ValueError("measured softmax profile differs")
    raw = {}
    names = ("encoded-scores-bf16.bin", "encoded-keep-bf16.bin", "source-scores-f32.bin", "source-mask-f32.bin")
    for name in names:
        raw[name] = (args.prepare_files / name).read_bytes()
    scores = np.frombuffer(raw[names[0]], dtype="<u2").reshape(400, 1018)
    keep = np.frombuffer(raw[names[1]], dtype="<u2").reshape(400, 1018)
    if not np.isin(keep, (0, 0x3F80)).all() or not np.all(keep.sum(axis=1) == 534 * 0x3F80):
        raise ValueError("source keep domain or row count differs")
    scores = np.pad(scores, ((0, 0), (0, 6)), constant_values=0xC200)
    kept = np.pad(keep != 0, ((0, 0), (0, 6)))
    maximum = np.max(f32(scores), axis=1, keepdims=True)
    shifted = bf16_chop(f32(scores) - maximum)
    uniques, inverse = np.unique(shifted, return_inverse=True)
    exp_lookup = np.array([vexp_bf16_bits(int(code)) for code in uniques], dtype=np.uint16)
    exponentials = exp_lookup[inverse].reshape(400, 1024)
    exponentials[~kept] = 0
    tile_sums = bf16_rne(f32(exponentials).reshape(400, 32, 32).sum(axis=2, dtype=np.float32))
    exact_exponential_sum = f32(exponentials).sum(axis=1, dtype=np.float32)

    source = np.frombuffer(raw[names[2]], dtype="<f4").reshape(400, 1018)
    mask = np.frombuffer(raw[names[3]], dtype="<f4").reshape(50, 1018)
    mask_codes = np.frombuffer(raw[names[3]], dtype="<u4")
    if set(map(int, np.unique(mask_codes))) != {0, 0xFF333332}:
        raise ValueError("source mask codes differ")
    source_kept = np.broadcast_to(mask == 0, (8, 50, 1018)).reshape(400, 1018)
    if not np.array_equal(source_kept, kept[:, :1018]):
        raise ValueError("encoded keep differs from source mask")
    source_shift = source.copy()
    source_shift[~source_kept] = -np.inf
    source_shift -= source_shift.max(axis=1, keepdims=True)
    source_exp = np.exp(source_shift)
    source_probs = source_exp / source_exp.sum(axis=1, keepdims=True)
    device_raw = args.output_bin.read_bytes()
    if sha(device_raw) != profile["output_sha256"]:
        raise ValueError("measured output differs from profile")
    device = np.frombuffer(device_raw, dtype="<u2").reshape(400, 1018)

    def candidate(name: str, denominator: np.ndarray, *, measured: bool) -> dict:
        if not (0x3F80 <= denominator).all() or not (denominator <= 0x4780).all():
            raise ValueError("candidate denominator left the reciprocal domain")
        reciprocal = np.array([vrecip_bf16_bits(int(code), wide=True) for code in denominator], dtype=np.uint16)
        output = bf16_rne(f32(exponentials) * f32(reciprocal)[:, None])[:, :1018]
        if measured and output.tobytes() != device_raw:
            raise ValueError(f"{name} arithmetic replay does not match every measured BF16 output")
        values = f32(output)
        row_sums = values.sum(axis=1, dtype=np.float32)
        error = values.astype(np.float64) - source_probs.astype(np.float64)
        denominator_ratio = f32(denominator) / exact_exponential_sum
        result = {
            "measured_device_program": measured,
            "output_sha256": sha(output.tobytes()),
            "cells_matching_measured_output": int(np.count_nonzero(output == device)),
            "row_probability_sum": summary(row_sums),
            "rows_above_1_05": int(np.count_nonzero(row_sums > 1.05)),
            "denominator_over_exact_exponential_sum": summary(denominator_ratio),
            "reciprocal_times_denominator": summary(f32(reciprocal) * f32(denominator)),
            "source_probability_error_rms": float(np.sqrt(np.mean(error * error))),
            "source_probability_error_max_abs": float(np.max(np.abs(error))),
            "row_probability_sums": [float(value) for value in row_sums],
        }
        return result

    left_to_right = tile_sums[:, 0].copy()
    for index in range(1, 32):
        left_to_right = bf16_chop(f32(left_to_right) + f32(tile_sums[:, index]))
    tree = tile_sums.copy()
    while tree.shape[1] > 1:
        tree = bf16_chop(f32(tree[:, 0::2]) + f32(tree[:, 1::2]))
    candidates = {
        "selected_left_to_right_bf16_chop": candidate("left_to_right", left_to_right, measured=True),
        "counterfactual_balanced_bf16_chop": candidate("balanced", tree[:, 0], measured=False),
        "counterfactual_fp32_sum_of_bf16_tiles": candidate(
            "fp32_tile_sum", bf16_rne(f32(tile_sums).sum(axis=1, dtype=np.float32)), measured=False
        ),
        "counterfactual_fp32_sum_of_exponentials": candidate(
            "fp32_exp_sum", bf16_rne(exact_exponential_sum), measured=False
        ),
    }
    receipt = {
        "schema": "merlin.atlas_pi05_real_softmax_denominator_analysis.v1",
        "scope": "exact_arithmetic_replay_and_unmeasured_reduction_counterfactuals",
        "profile_sha256": sha(profile_raw),
        "model_output_sha256": profile["output_sha256"],
        "input_sha256": {name: sha(raw[name]) for name in names},
        "primitive_source_sha256": {
            name: sha((args.atlas_mlir_root / "python/atlas_mlir_native" / name).read_bytes())
            for name in ("exp_lane.py", "recip_lane.py")
        },
        "checked_output_cells": int(device.size),
        "exact_measured_output_cells": candidates["selected_left_to_right_bf16_chop"]["cells_matching_measured_output"],
        "candidate_methods": {
            "selected_left_to_right_bf16_chop": "32 BF16 tile sums folded left to right with FP32 RNE then BF16 chop",
            "counterfactual_balanced_bf16_chop": "the same 32 tile sums folded pairwise in five BF16 chop levels",
            "counterfactual_fp32_sum_of_bf16_tiles": "the same BF16 tile sums added in FP32 then one BF16 RNE",
            "counterfactual_fp32_sum_of_exponentials": "all selected BF16 exponentials added in FP32 then one BF16 RNE",
        },
        "candidates": candidates,
        "compiled_counterfactuals": False,
        "counterfactual_cycles_measured": False,
        "rtl_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                name: {
                    "row_probability_sum": value["row_probability_sum"],
                    "source_probability_error_rms": value["source_probability_error_rms"],
                }
                for name, value in candidates.items()
            }
        )
    )


if __name__ == "__main__":
    main()
