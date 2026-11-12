#!/usr/bin/env python3
"""Independently audit a complete source-backed Atlas GEMM model receipt."""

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


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def error(actual: np.ndarray, reference: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    absolute = np.abs(delta)
    return {
        "max_abs": float(absolute.max()),
        "mean_abs": float(absolute.mean()),
        "rms": float(np.sqrt(np.mean(delta * delta))),
    }


def unpack_output(physical: bytes, m: int, n: int) -> np.ndarray:
    tiles_m, tiles_n = (m + 31) // 32, (n + 31) // 32
    require(len(physical) == tiles_m * tiles_n * 2048, "physical output size differs")
    result = np.empty((m, n), dtype="<f4")
    for tile_m in range(tiles_m):
        for tile_n in range(tiles_n):
            offset = (tile_m * tiles_n + tile_n) * 2048
            bits = np.frombuffer(physical, dtype="<u2", count=1024, offset=offset)
            tile = (bits.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32).astype("<u4") << 16).view("<f4")
            rows, cols = min(32, m - tile_m * 32), min(32, n - tile_n * 32)
            result[tile_m * 32 : tile_m * 32 + rows, tile_n * 32 : tile_n * 32 + cols] = tile[:rows, :cols]
    return result


def check(args: argparse.Namespace) -> dict:
    require(
        digest((args.model_root / "npu_model/configs/rtl_math.py").read_bytes()) == RTL_MATH_SHA256,
        "pinned RTL FMA reference differs",
    )
    sys.path.insert(0, str(args.model_root.resolve()))
    from npu_model.configs.rtl_math import fma_bits

    raw_receipt = args.receipt.read_bytes()
    receipt = json.loads(raw_receipt)
    raw_manifest = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    program = (args.compiled / "program.bin").read_bytes()
    compiled = json.loads((args.compiled / "manifest.json").read_text())
    execution_raw = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_raw)
    require(
        receipt["schema"] == "atlas.real_source_matrix_profile.v1"
        and receipt["scope"] == "one_real_source_matrix_complete_shape"
        and manifest["schema"] == "merlin.atlas_real_matrix_operands.v1",
        "source-backed complete GEMM scope differs",
    )
    m, n, k = manifest["matrix_shape"]
    require(receipt["source_shape"] == [m, n, k], "source shape differs")
    require(receipt["real_operand_manifest_sha256"] == digest(raw_manifest), "operand manifest differs")
    require(
        receipt["program_sha256"] == compiled["binary_sha256"] == manifest["program_sha256"] == digest(program),
        "compiled program differs",
    )
    require(receipt["execution_plan_sha256"] == digest(execution_raw), "execution plan differs")
    require(receipt["model_revision"] == MODEL_REVISION, "npu_model revision differs")
    memory = receipt["memory_contract"]
    require(
        memory["backend"] == "CurveMemoryBackend"
        and memory["curve_sha256"] == CURVE_SHA256
        and memory["numerics"] == "rtl",
        "memory or numeric mode differs",
    )
    files = {}
    for name, record in manifest["files"].items():
        payload = (args.operands / name).read_bytes()
        require(len(payload) == record["bytes"] and digest(payload) == record["sha256"], f"{name} differs")
        files[name] = payload
    require(
        set(files) == {"activation-e4m3.bin", "weight-e4m3.bin", "source-output-f32.bin", "format-output-f32.bin"},
        "operand file set differs",
    )
    require(len(files["activation-e4m3.bin"]) == m * k, "activation size differs")
    require(len(files["weight-e4m3.bin"]) == n * k, "weight size differs")
    require(execution["shape"] == receipt["body_shape"][:2], "execution body shape differs")
    bm, bn, bk = receipt["body_shape"]
    require(bk == k, "body reduction differs")
    counts = receipt["launch_counts"]
    require(counts == [(m + bm - 1) // bm, (n + bn - 1) // bn], "source coverage differs")
    require(len(receipt["samples"]) >= 2, "repeated samples missing")
    require(
        manifest["activation_e8m0_code"] == args.expected_activation_e8m0_code
        and manifest["weight_e8m0_code"] == args.expected_weight_e8m0_code,
        "operand scale differs from the explicitly requested contract",
    )
    if args.compiled_application is not None:
        app_raw = (args.compiled_application / "manifest.json").read_bytes()
        app = json.loads(app_raw)
        require(manifest["compiled_application_manifest_sha256"] == digest(app_raw), "application manifest differs")
        native = "segments/" + args.compiled.name
        region = next((row for row in app["regions"] if row["native_programs"] == [native]), None)
        require(region is not None and region["description"]["kind"] == "contraction", "application region differs")
        precision = region["description"]["precision_plan"]
        require(
            [item["conversion_spec"] for item in precision["inputs"]] == manifest["selected_input_conversion_specs"]
            and precision["output"]["conversion_spec"] == manifest["selected_output_conversion_spec"],
            "application conversion contract differs",
        )
        require(
            [item["pre_encode_scale_exponent"] for item in manifest["selected_input_conversion_specs"]]
            == [127 - args.expected_activation_e8m0_code, 127 - args.expected_weight_e8m0_code]
            and manifest["selected_output_conversion_spec"]["post_decode_scale_exponent"]
            == args.expected_activation_e8m0_code + args.expected_weight_e8m0_code - 254,
            "requested scale codes differ from compiled application conversion",
        )
    scale = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(m, n)
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(m, n)
    expected_order = [(mi, ni) for mi in range(counts[0]) for ni in range(counts[1])]
    outputs = []
    cycles = []
    for sample in receipt["samples"]:
        launches = sample["launches"]
        require([(row["m_panel"], row["n_panel"]) for row in launches] == expected_order, "panel order differs")
        for row in launches:
            mi, ni = row["m_panel"], row["n_panel"]
            require(
                row["valid_shape"] == [min(bm, m - mi * bm), min(bn, n - ni * bn), k],
                "panel valid extent differs",
            )
        require(sample["device_cycles"] == sum(row["device_cycles"] for row in launches), "cycle sum differs")
        require(sample["dma_load_bytes"] == sum(row["dma_load_bytes"] for row in launches), "DMA load sum differs")
        require(sample["dma_store_bytes"] == sum(row["dma_store_bytes"] for row in launches), "DMA store sum differs")
        require(sample["useful_flops"] == 2 * m * n * k, "useful work differs")
        require(
            sum(sample["dma_bytes_by_operand"][kind] for kind in ("activation_load", "weight_load"))
            == sample["dma_load_bytes"],
            "operand load count differs",
        )
        require(
            sample["dma_bytes_by_operand"]["output_store"] == sample["dma_store_bytes"],
            "output store count differs",
        )
        payload = (args.outputs / sample["output_file"]).read_bytes()
        require(digest(payload) == sample["output_sha256"], "raw model output hash differs")
        raw = unpack_output(payload, m, n)
        actual = raw * scale
        for label, reference in (("error_vs_source_f32", source), ("error_vs_format_only_f32", formatted)):
            observed = error(actual, reference)
            reported = sample["numerical_comparison"][label]
            require(
                all(math.isclose(observed[key], reported[key], rel_tol=1e-5, abs_tol=1e-7) for key in observed),
                f"{label} differs from raw model output",
            )
        outputs.append(payload)
        cycles.append(sample["device_cycles"])
    require(all(item == outputs[0] for item in outputs), "model output differs between repetitions")
    spread = (max(cycles) - min(cycles)) / min(cycles)
    reported_repeatability = receipt["repeatability"]
    require(
        reported_repeatability["cycle_spread"] == max(cycles) - min(cycles)
        and math.isclose(reported_repeatability["relative_spread"], spread)
        and reported_repeatability["passed"] == (spread <= 1e-5),
        "cycle repeatability report differs",
    )
    activation_bits = np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).reshape(m, k)
    weight_bits = np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).reshape(n, k)
    activation = torch.from_numpy(activation_bits.copy()).view(torch.float8_e4m3fn).float()
    weight = torch.from_numpy(weight_bits.copy()).view(torch.float8_e4m3fn).float()
    torch.set_num_threads(1)
    ideal = (activation @ weight.T).numpy()
    require(error(ideal * scale, formatted)["max_abs"] < 1e-4, "format-only witness differs")
    raw = unpack_output(outputs[0], m, n)
    worst = np.unravel_index(np.abs(raw - ideal).argmax(), raw.shape)
    coordinates = {(0, 0), (m - 1, n - 1), (m // 2, n // 2), tuple(map(int, worst))}
    for row, col in coordinates:
        accumulator = 0
        for index in range(k):
            accumulator = fma_bits(int(activation_bits[row, index]), int(weight_bits[col, index]), accumulator)
        tile = (row // 32) * ((n + 31) // 32) + col // 32
        lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
        observed = int.from_bytes(outputs[0][tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2], "little")
        require(observed == accumulator, f"RTL FMA differs at {(row, col)}")
    return {
        "schema": "atlas.real_source_matrix_verification.v1",
        "receipt_sha256": digest(raw_receipt),
        "operand_manifest_sha256": digest(raw_manifest),
        "program_sha256": digest(program),
        "output_sha256": digest(outputs[0]),
        "source_shape": [m, n, k],
        "model_cycles": cycles,
        "cycle_relative_spread": spread,
        "cycle_repeatability_criterion_passed": reported_repeatability["passed"],
        "rtl_fma_sampled_mac_checks": len(coordinates),
        "worst_unrounded_dot_coordinate": list(map(int, worst)),
        "error_vs_source_f32": error(raw * scale, source),
        "error_vs_format_only_f32": error(raw * scale, formatted),
        "format_only_vs_source_f32": error(formatted, source),
        "source_rms_f32": float(np.sqrt(np.mean(source.astype(np.float64) ** 2))),
        "scope": "one complete GEMM only; no following attention operators or complete layer",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--expected-activation-e8m0-code", type=int, default=127)
    parser.add_argument("--expected-weight-e8m0-code", type=int, default=127)
    parser.add_argument("--compiled-application", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    result = check(args)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
