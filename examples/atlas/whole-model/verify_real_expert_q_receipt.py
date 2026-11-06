#!/usr/bin/env python3
"""Independently verify real-weight π₀.₅ expert projection model profiles."""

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
            tile = (row // 32) * tiles_n + col // 32
            lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
            bits = int.from_bytes(physical[tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2], "little")
            result[row, col] = np.asarray([bits << 16], dtype="<u4").view("<f4")[0]
    return result


def verify(args: argparse.Namespace) -> dict:
    require(
        digest((args.model_root / "npu_model/configs/rtl_math.py").read_bytes()) == RTL_MATH_SHA256,
        "RTL FMA source differs",
    )
    sys.path.insert(0, str(args.model_root.resolve()))
    from npu_model.configs.rtl_math import fma_bits

    receipt_bytes = args.receipt.read_bytes()
    receipt = json.loads(receipt_bytes)
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    shapes = {
        "q": (2048, 1024),
        "k": (256, 1024),
        "v": (256, 1024),
        "o": (1024, 2048),
        "gate": (4096, 1024),
        "up": (4096, 1024),
        "down": (1024, 4096),
    }
    projection = next(
        (
            name
            for name in shapes
            if manifest.get("scope")
            == f"pi05_expert_layer_0_{name}_projection_real_checkpoint_weight_seeded_source_activation"
        ),
        None,
    )
    require(projection is not None, "unsupported source projection")
    expected_n, expected_k = shapes[projection]
    compiled_manifest = json.loads((args.compiled / "manifest.json").read_text())
    execution_bytes = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_bytes)
    program = (args.compiled / "program.bin").read_bytes()
    require(receipt["schema"] == "atlas.real_checkpoint_projection_profile.v1", "receipt schema differs")
    require(receipt["scope"] == "one_real_checkpoint_projection_complete_shape", "measurement scope differs")
    require(manifest["schema"] == "merlin.atlas_real_projection_operands.v1", "operand schema differs")
    require(receipt["source_shape"] == manifest["matrix_shape"] == [50, expected_n, expected_k], "source shape differs")
    require(receipt["body_shape"] == [50, expected_n, expected_k], "body shape differs")
    require(receipt["launch_counts"] == receipt["measured_launch_counts"] == [1, 1], "launch count differs")
    require(execution.get("streaming") is None and execution["shape"] == [50, expected_n], "compiled plan differs")
    require(receipt["execution_plan_sha256"] == digest(execution_bytes), "execution plan hash differs")
    require(receipt["real_operand_manifest_sha256"] == digest(manifest_bytes), "operand manifest differs")
    require(receipt["program_sha256"] == compiled_manifest["binary_sha256"] == digest(program), "program differs")
    require(receipt["model_revision"] == manifest["npu_model_revision"] == MODEL_REVISION, "model revision differs")
    memory = receipt["memory_contract"]
    require(
        memory["backend"] == "CurveMemoryBackend"
        and memory["curve_sha256"] == CURVE_SHA256
        and memory["numerics"] == "rtl",
        "memory or numeric mode differs",
    )
    require(memory["dma_beat_bytes"] == 32 and memory["dma_max_transfer_bytes"] == 4096, "DMA geometry differs")
    files = {}
    for name, record in manifest["files"].items():
        payload = (args.operands / name).read_bytes()
        require(len(payload) == record["bytes"] and digest(payload) == record["sha256"], f"{name} differs")
        files[name] = payload
    require(
        set(files) == {"activation-e4m3.bin", "weight-e4m3.bin", "source-output-f32.bin", "format-output-f32.bin"},
        "operand file set differs",
    )
    m, n, k = manifest["matrix_shape"]
    require(len(files["activation-e4m3.bin"]) == m * k, "activation size differs")
    require(len(files["weight-e4m3.bin"]) == n * k, "weight size differs")
    require(len(receipt["samples"]) >= 2 and receipt["repeatability"]["passed"], "repeated samples missing")
    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(m, n)
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(m, n)
    scale = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    require(
        receipt["operand_scales"]
        == [2.0 ** (manifest["activation_e8m0_code"] - 127), 2.0 ** (manifest["weight_e8m0_code"] - 127)],
        "operand scales differ",
    )
    outputs = []
    for sample in receipt["samples"]:
        require(sample["variant"] == 0 and len(sample["launches"]) == 1, "sample launch count differs")
        launch = sample["launches"][0]
        require((launch["m_panel"], launch["n_panel"]) == (0, 0), "launch coordinate differs")
        require(launch["valid_shape"] == [m, n, k], "launch shape differs")
        require(sample["device_cycles"] == launch["device_cycles"] > 0, "cycle count differs")
        require(sample["useful_flops"] == 2 * m * n * k, "useful work differs")
        require(sample["dma_load_bytes"] == launch["dma_load_bytes"], "DMA load sum differs")
        require(sample["dma_store_bytes"] == launch["dma_store_bytes"], "DMA store sum differs")
        by_operand = sample["dma_bytes_by_operand"]
        require(
            by_operand["activation_load"] + by_operand["weight_load"] == sample["dma_load_bytes"],
            "operand load accounting differs",
        )
        require(by_operand["output_store"] == sample["dma_store_bytes"], "operand store accounting differs")
        require(sample["resource_bound_cycles"] <= sample["device_cycles"], "resource bound exceeds cycles")
        require(
            math.isclose(sample["mxu0_peak_fraction"], sample["useful_flops"] / sample["device_cycles"] / 2048),
            "MXU utilization differs",
        )
        payload = (args.outputs / sample["output_file"]).read_bytes()
        require(len(payload) == ((m + 31) // 32) * ((n + 31) // 32) * 2048, "raw output size differs")
        require(digest(payload) == sample["output_sha256"], "raw output hash differs")
        outputs.append(payload)
        actual = logical_output(payload, m, n) * scale
        comparison = sample["numerical_comparison"]
        require(not comparison["bias_applied"], "unexpected output bias")
        for key, expected in (("error_vs_source_f32", source), ("error_vs_format_only_f32", formatted)):
            observed = error(actual, expected)
            require(
                all(
                    math.isclose(observed[field], comparison[key][field], rel_tol=1e-5, abs_tol=1e-7)
                    for field in observed
                ),
                f"{key} differs from raw model output",
            )
    require(all(payload == outputs[0] for payload in outputs), "model outputs differ across repetitions")
    a = torch.from_numpy(np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).copy()).view(torch.float8_e4m3fn)
    w = torch.from_numpy(np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).copy()).view(torch.float8_e4m3fn)
    torch.set_num_threads(1)
    ideal = (a.reshape(m, k).float() @ w.reshape(n, k).float().T).numpy()
    require(error(ideal * scale, formatted)["max_abs"] < 1e-4, "format-only output differs from packed bytes")
    raw = logical_output(outputs[0], m, n)
    a_bits = np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).reshape(m, k)
    w_bits = np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).reshape(n, k)
    worst = tuple(map(int, np.unravel_index(np.abs(raw - ideal).argmax(), raw.shape)))
    positions = [(0, 0), (0, 1), (25, min(1000, n - 1)), (49, n - 1), worst]
    for row, col in positions:
        accumulator = 0
        for reduction in range(k):
            accumulator = fma_bits(int(a_bits[row, reduction]), int(w_bits[col, reduction]), accumulator)
        tile = (row // 32) * ((n + 31) // 32) + col // 32
        lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
        observed = int.from_bytes(outputs[0][tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2], "little")
        require(observed == accumulator, f"RTL FMA differs at {(row, col)}")
    actual = raw * scale
    return {
        "schema": (
            "merlin.atlas_pi05_real_expert_q_verification.v1"
            if projection == "q"
            else "merlin.atlas_pi05_real_expert_projection_verification.v1"
        ),
        "receipt_sha256": digest(receipt_bytes),
        "operand_manifest_sha256": digest(manifest_bytes),
        "program_sha256": digest(program),
        "output_sha256": digest(outputs[0]),
        "device_cycles": [sample["device_cycles"] for sample in receipt["samples"]],
        "dma_load_bytes": receipt["samples"][0]["dma_load_bytes"],
        "dma_store_bytes": receipt["samples"][0]["dma_store_bytes"],
        "dma_bytes_by_operand": receipt["samples"][0]["dma_bytes_by_operand"],
        "memory_contract": memory,
        "source_rms_f32": float(np.sqrt(np.mean(source.astype(np.float64) ** 2))),
        "format_only_vs_source_f32": error(formatted, source),
        "model_vs_source_f32": error(actual, source),
        "model_vs_format_only_f32": error(actual, formatted),
        "rtl_fma_sampled_mac_checks": len(positions),
        "worst_unrounded_dot_coordinate": list(worst),
        "scope": (
            f"one_complete_expert_{projection}_projection_with_real_checkpoint_weight_and_seeded_synthetic_activation"
        ),
        "source_layer_equivalence_qualified": False,
        "rtl_timing_measured": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--compiled", required=True, type=Path)
    parser.add_argument("--operands", required=True, type=Path)
    parser.add_argument("--outputs", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    report = verify(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"device_cycles": report["device_cycles"], "model_vs_source_rms": report["model_vs_source_f32"]["rms"]}
        )
    )


if __name__ == "__main__":
    main()
