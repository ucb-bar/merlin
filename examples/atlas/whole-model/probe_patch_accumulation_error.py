#!/usr/bin/env python3
"""Trace π₀.₅ patch MAC error across K using pinned RTL arithmetic."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

RTL_MATH_SHA256 = "ba3e207c471e4e0f4ceb1aa5f1279ebfb174a07182f76c46dc47c301f9327797"
K_PREFIXES = (32, 64, 128, 256, 384, 588)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def bf16_float(bits: int) -> float:
    return float(np.array([bits << 16], dtype="<u4").view("<f4")[0])


def output_bits(payload: bytes, row: int, col: int) -> int:
    tile = (row // 32) * 6 + col // 32
    lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
    return int.from_bytes(payload[tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2], "little")


def probe(args: argparse.Namespace) -> dict:
    if digest((args.model_root / "npu_model/configs/rtl_math.py").read_bytes()) != RTL_MATH_SHA256:
        raise ValueError("npu_model RTL arithmetic differs from pinned source")
    sys.path.insert(0, str(args.model_root.resolve()))
    from npu_model.configs.rtl_math import fma_bits, ipt_row

    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["matrix_shape"] != [256, 1152, 588]:
        raise ValueError("source patch matrix shape differs")
    named = {}
    for name, record in manifest["files"].items():
        payload = (args.operands / name).read_bytes()
        if digest(payload) != record["sha256"] or len(payload) != record["bytes"]:
            raise ValueError(f"operand bytes differ: {name}")
        named[name] = payload
    measured = args.measured_output.read_bytes()
    if len(measured) != 128 * 192 * 2:
        raise ValueError("measured panel output size differs")
    activation = np.frombuffer(named["patches-e4m3.bin"], dtype=np.uint8).reshape(256, 588)
    weight = np.frombuffer(named["weights-e4m3.bin"], dtype=np.uint8).reshape(1152, 588)
    a_float = torch.from_numpy(activation.copy()).view(torch.float8_e4m3fn).float().numpy()
    w_float = torch.from_numpy(weight.copy()).view(torch.float8_e4m3fn).float().numpy()
    rows = (0, 18, 36, 54, 72, 90, 108, 127)
    cols = (0, 27, 54, 81, 108, 135, 162, 191)
    coordinates = list(dict.fromkeys([(r, c) for r in rows for c in cols] + [(94, 191)]))
    scale = 2.0 ** (manifest["image_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    absolute = {prefix: [] for prefix in K_PREFIXES}
    relative = {prefix: [] for prefix in K_PREFIXES}
    mxu1_alternative_error = []
    exact_matches = 0
    for row, col in coordinates:
        accumulator = 0
        ideal = 0.0
        for index in range(588):
            accumulator = fma_bits(int(activation[row, index]), int(weight[col, index]), accumulator)
            ideal += float(a_float[row, index]) * float(w_float[col, index])
            prefix = index + 1
            if prefix in absolute:
                delta = abs(bf16_float(accumulator) - ideal) * scale
                absolute[prefix].append(delta)
                relative[prefix].append(abs(ideal) * scale)
        if accumulator != output_bits(measured, row, col):
            raise ValueError(f"pinned RTL MAC differs from compiled output at {(row, col)}")
        exact_matches += 1
        padded_a = np.concatenate((np.zeros(20, dtype=np.uint8), activation[row]))
        padded_w = np.concatenate((np.zeros(20, dtype=np.uint8), weight[col]))
        anchor_partial = torch.tensor([0], dtype=torch.uint16).view(torch.bfloat16)
        for start in range(0, 608, 32):
            left = torch.from_numpy(padded_a[start : start + 32].copy()).view(torch.float8_e4m3fn)
            right = torch.from_numpy(padded_w[start : start + 32].copy()).view(torch.float8_e4m3fn).reshape(1, 32)
            anchor_partial = ipt_row(left, right, anchor_partial)
        mxu1_alternative_error.append(abs(float(anchor_partial[0]) - ideal) * scale)
    rows = []
    for prefix in K_PREFIXES:
        values = np.asarray(absolute[prefix], dtype=np.float64)
        signal = np.asarray(relative[prefix], dtype=np.float64)
        rows.append(
            {
                "k_prefix": prefix,
                "sample_count": len(values),
                "mean_abs_error_scaled": float(values.mean()),
                "max_abs_error_scaled": float(values.max()),
                "rms_error_scaled": float(np.sqrt(np.mean(values**2))),
                "rms_ideal_signal_scaled": float(np.sqrt(np.mean(signal**2))),
                "relative_rms_error_to_signal": float(np.sqrt(np.mean(values**2)) / np.sqrt(np.mean(signal**2))),
            }
        )
    mxu1_values = np.asarray(mxu1_alternative_error, dtype=np.float64)
    return {
        "schema": "atlas.pi05_patch_rtl_mac_prefix_probe.v1",
        "scope": "65 selected lanes of one real first matrix panel; arithmetic only, no shorter-K program measured",
        "operand_manifest_sha256": digest(manifest_bytes),
        "measured_output_sha256": digest(measured),
        "rtl_math_sha256": RTL_MATH_SHA256,
        "source_shape": [256, 1152, 588],
        "measured_panel_shape": [128, 192, 588],
        "sampled_coordinates": len(coordinates),
        "exact_rtl_mac_matches_at_full_k": exact_matches,
        "mxu1_anchor_accumulate_arithmetic_only": {
            "scope": "pinned npu_model IPT math over 19 ordered K tiles; no compiled program or device cycles",
            "sample_count": len(mxu1_values),
            "mean_abs_error_scaled": float(mxu1_values.mean()),
            "max_abs_error_scaled": float(mxu1_values.max()),
            "rms_error_scaled": float(np.sqrt(np.mean(mxu1_values**2))),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--measured-output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    report = probe(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["rows"], indent=2))


if __name__ == "__main__":
    main()
