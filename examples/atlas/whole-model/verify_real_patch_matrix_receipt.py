#!/usr/bin/env python3
"""Independently check real π₀.₅ matrix-body receipts and raw model outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

MODEL_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
RTL_MATH_SHA256 = "ba3e207c471e4e0f4ceb1aa5f1279ebfb174a07182f76c46dc47c301f9327797"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def error(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()), "rms": float(np.sqrt(np.mean(delta**2)))}


def logical_output(physical: bytes, rows: int, cols: int) -> np.ndarray:
    result = np.empty((rows, cols), dtype=np.float32)
    tiles_n = (cols + 31) // 32
    for row in range(rows):
        for col in range(cols):
            tile_index = (row // 32) * tiles_n + col // 32
            lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
            offset = tile_index * 2048 + lane * 2
            bits = int.from_bytes(physical[offset : offset + 2], "little")
            result[row, col] = np.array([bits << 16], dtype="<u4").view("<f4")[0]
    return result


def verify(args: argparse.Namespace) -> dict:
    require(
        digest((args.model_root / "npu_model/configs/rtl_math.py").read_bytes()) == RTL_MATH_SHA256,
        "RTL FMA reference differs from pinned npu_model",
    )
    sys.path.insert(0, str(args.model_root.resolve()))
    from npu_model.configs.rtl_math import fma_bits

    receipt = json.loads(args.receipt.read_text())
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    compiled_manifest = json.loads((args.compiled / "manifest.json").read_text())
    execution = json.loads((args.compiled / "execution_plan.json").read_text())
    program = (args.compiled / "program.bin").read_bytes()
    require(receipt["schema"] == "atlas.real_patch_matrix_body_profile.v1", "receipt schema differs")
    scope = receipt["scope"]
    require(
        scope in ("one_real_camera_first_matrix_panel", "one_real_camera_flattened_matrix_body"),
        "measurement scope differs",
    )
    require(receipt["source_shape"] == manifest["matrix_shape"] == [256, 1152, 588], "source shape differs")
    require(receipt["body_shape"] == [128, 192, 588], "measured body shape differs")
    require(receipt["launch_counts"] == execution["streaming"]["launch_counts"] == [2, 6], "full plan differs")
    measured_counts = [1, 1] if scope == "one_real_camera_first_matrix_panel" else [2, 6]
    require(receipt["measured_launch_counts"] == measured_counts, "measured launch count differs")
    require(receipt["real_operand_manifest_sha256"] == digest(manifest_bytes), "operand manifest differs")
    require(receipt["program_sha256"] == compiled_manifest["binary_sha256"] == digest(program), "program differs")
    require(receipt["model_revision"] == MODEL_REVISION, "npu_model revision differs")
    memory = receipt["memory_contract"]
    require(
        memory["backend"] == "CurveMemoryBackend"
        and memory["curve_sha256"] == CURVE_SHA256
        and memory["numerics"] == "rtl",
        "memory or numeric contract differs",
    )
    files = {}
    for name, expected in manifest["files"].items():
        payload = (args.operands / name).read_bytes()
        require(len(payload) == expected["bytes"] and digest(payload) == expected["sha256"], f"{name} differs")
        files[name] = payload
    m, n, k = manifest["matrix_shape"]
    bm, bn = receipt["body_shape"][:2]
    require(len(files["patches-e4m3.bin"]) == m * k, "patch byte count differs")
    require(len(files["weights-e4m3.bin"]) == n * k, "weight byte count differs")
    require(len(files["bias-f32.bin"]) == n * 4, "bias byte count differs")
    require(len(receipt["samples"]) >= 2 and receipt["repeatability"]["passed"], "repeated samples missing")
    scale = 2.0 ** (manifest["image_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    measured_m, measured_n = (bm, bn) if measured_counts == [1, 1] else (m, n)
    bias = np.frombuffer(files["bias-f32.bin"], dtype="<f4")[:measured_n]
    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(m, n)[:measured_m, :measured_n]
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(m, n)[:measured_m, :measured_n]
    outputs = []
    for sample in receipt["samples"]:
        launches = sample["launches"]
        expected_order = [(mi, ni) for mi in range(measured_counts[0]) for ni in range(measured_counts[1])]
        require(sample["variant"] == 0 and len(launches) == len(expected_order), "sample launch count differs")
        require([(row["m_panel"], row["n_panel"]) for row in launches] == expected_order, "panel order differs")
        require(all(row["valid_shape"] == [bm, bn, k] for row in launches), "valid panel shape differs")
        require(sample["device_cycles"] == sum(row["device_cycles"] for row in launches) > 0, "cycle sum differs")
        require(sample["useful_flops"] == 2 * measured_m * measured_n * k, "useful work differs")
        require(sample["dma_load_bytes"] == sum(row["dma_load_bytes"] for row in launches), "load sum differs")
        require(sample["dma_store_bytes"] == sum(row["dma_store_bytes"] for row in launches), "store sum differs")
        require(
            sum(sample["dma_bytes_by_operand"][name] for name in ("activation_load", "weight_load"))
            == sample["dma_load_bytes"],
            "operand load accounting differs",
        )
        payload = (args.outputs / sample["output_file"]).read_bytes()
        require(
            len(payload) == measured_m * measured_n * 2 and digest(payload) == sample["output_sha256"],
            "raw output differs",
        )
        outputs.append(payload)
        raw = logical_output(payload, measured_m, measured_n)
        actual = raw * scale + bias.reshape(1, measured_n)
        comparison = sample["numerical_comparison"]
        for key, expected in (("error_vs_source_f32", source), ("error_vs_format_only_f32", formatted)):
            observed = error(actual, expected)
            require(
                all(
                    math.isclose(observed[field], comparison[key][field], rel_tol=1e-5, abs_tol=1e-7)
                    for field in observed
                ),
                f"{key} differs from raw output",
            )
    require(all(payload == outputs[0] for payload in outputs), "repeated model outputs differ")
    a = torch.from_numpy(np.frombuffer(files["patches-e4m3.bin"], dtype=np.uint8).copy()).view(torch.float8_e4m3fn)
    w = torch.from_numpy(np.frombuffer(files["weights-e4m3.bin"], dtype=np.uint8).copy()).view(torch.float8_e4m3fn)
    torch.set_num_threads(1)
    ideal = (a.reshape(m, k)[:measured_m].float() @ w.reshape(n, k)[:measured_n].float().T).numpy()
    ideal_formatted = ideal * scale + bias.reshape(1, measured_n)
    layout_error = error(ideal_formatted, formatted)
    require(layout_error["max_abs"] < 1e-4, "quantized patch matrix layout differs from format-only convolution")
    raw = logical_output(outputs[0], measured_m, measured_n)
    patch_bits = np.frombuffer(files["patches-e4m3.bin"], dtype=np.uint8).reshape(m, k)
    weight_bits = np.frombuffer(files["weights-e4m3.bin"], dtype=np.uint8).reshape(n, k)
    worst = np.unravel_index(np.abs(raw - ideal).argmax(), raw.shape)
    mac_positions = [(0, 0), (0, 1), (64, 100), (94, 191), (127, 191), tuple(map(int, worst))]
    if measured_counts == [2, 6]:
        mac_positions.extend(((128, 192), (255, 1151)))
    for row, col in mac_positions:
        accumulator = 0
        for reduction in range(k):
            accumulator = fma_bits(int(patch_bits[row, reduction]), int(weight_bits[col, reduction]), accumulator)
        tile = (row // 32) * (measured_n // 32) + col // 32
        lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
        observed = int.from_bytes(outputs[0][tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2], "little")
        require(observed == accumulator, f"RTL FMA differs at {(row, col)}")
    panel_rows = []
    actual = raw * scale + bias.reshape(1, measured_n)
    for launch in receipt["samples"][0]["launches"]:
        mi, ni = launch["m_panel"], launch["n_panel"]
        row_slice = slice(mi * bm, (mi + 1) * bm)
        col_slice = slice(ni * bn, (ni + 1) * bn)
        panel_rows.append(
            {
                "m_panel": mi,
                "n_panel": ni,
                "device_cycles": launch["device_cycles"],
                "dma_load_bytes": launch["dma_load_bytes"],
                "dma_store_bytes": launch["dma_store_bytes"],
                "error_vs_source_f32": error(actual[row_slice, col_slice], source[row_slice, col_slice]),
                "error_vs_format_only_f32": error(actual[row_slice, col_slice], formatted[row_slice, col_slice]),
            }
        )
    return {
        "schema": "atlas.real_patch_matrix_verification.v1",
        "receipt_sha256": digest(args.receipt.read_bytes()),
        "operand_manifest_sha256": digest(manifest_bytes),
        "program_sha256": digest(program),
        "output_sha256": digest(outputs[0]),
        "device_cycles": [sample["device_cycles"] for sample in receipt["samples"]],
        "measured_shape": [measured_m, measured_n, k],
        "measured_launch_counts": measured_counts,
        "source_shape": [m, n, k],
        "error_vs_unrounded_fp8_dot_raw": error(raw, ideal),
        "rtl_fma_sampled_mac_checks": len(mac_positions),
        "worst_unrounded_dot_coordinate": list(map(int, worst)),
        "panel_rows": panel_rows,
        "error_ideal_vs_format_only_f32": layout_error,
        "format_only_vs_source_f32": error(formatted, source),
        "source_rms_f32": float(np.sqrt(np.mean(source.astype(np.float64) ** 2))),
        "error_vs_source_f32": error(raw * scale + bias.reshape(1, measured_n), source),
        "error_vs_format_only_f32": error(raw * scale + bias.reshape(1, measured_n), formatted),
        "scope": "real dense matrix body only; no full convolution or representative calibration",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    result = verify(args)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
