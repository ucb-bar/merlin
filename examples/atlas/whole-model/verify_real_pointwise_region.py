#!/usr/bin/env python3
"""Independently verify full-shape BF16 multiply outputs from a pointwise region."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def f32_to_bf16(raw: bytes) -> np.ndarray:
    bits = np.frombuffer(raw, dtype="<u4")
    magnitude = bits & 0x7FFFFFFF
    require(np.all(magnitude < 0x7F800000), "input contains nonfinite f32")
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded >> 16).astype("<u2")


def bf16_to_f32(codes: np.ndarray) -> np.ndarray:
    return (codes.astype("<u4") << 16).view("<f4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--generated-c", type=Path, required=True)
    parser.add_argument("--input0-f32", type=Path, required=True)
    parser.add_argument("--input1-f32", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    profile_raw = args.profile.read_bytes()
    profile = json.loads(profile_raw)
    program = (args.compiled / "program.bin").read_bytes()
    compiled_raw = (args.compiled / "manifest.json").read_bytes()
    compiled = json.loads(compiled_raw)
    execution_raw = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_raw)
    require(profile["schema"] == "atlas.real_pointwise_application_region_profile.v1", "profile schema differs")
    require(profile["shape"] == execution["shape"] == [400, 1018], "pointwise shape differs")
    require(profile["program_sha256"] == compiled["binary_sha256"] == digest(program), "program differs")
    require(profile["compiled_manifest_sha256"] == digest(compiled_raw), "compiled manifest differs")
    require(profile["execution_plan_sha256"] == digest(execution_raw), "execution plan differs")
    require(profile["generated_c_sha256"] == digest(args.generated_c.read_bytes()), "generated C differs")
    require(profile["model_revision"] == "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5", "model differs")
    require(profile["memory_backend"] == "CurveMemoryBackend" and profile["numerics"] == "rtl", "model mode differs")
    require(
        profile["memory_curve_sha256"] == "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469",
        "calibrated memory curve differs",
    )
    inputs = [path.read_bytes() for path in (args.input0_f32, args.input1_f32)]
    require(
        all(len(raw) == 400 * 1018 * 4 for raw in inputs)
        and profile["input0_sha256"] == digest(inputs[0])
        and profile["input1_sha256"] == digest(inputs[1]),
        "source input bytes differ",
    )
    left, right = (f32_to_bf16(raw) for raw in inputs)
    product = bf16_to_f32(left) * bf16_to_f32(right)
    expected = f32_to_bf16(product.tobytes()).tobytes()
    outputs = []
    cycles = []
    for sample in profile["samples"]:
        payload = (args.outputs / sample["output_file"]).read_bytes()
        require(len(payload) == 400 * 1018 * 2, "logical output size differs")
        require(digest(payload) == sample["output_sha256"], "output SHA differs")
        require(payload == expected, "device output differs from independent BF16 product")
        require(
            sample["dma_load_bytes"] == sum(execution["input_buffer_bytes"])
            and sample["dma_store_bytes"] == execution["output_bytes"],
            "DMA byte accounting differs",
        )
        outputs.append(payload)
        cycles.append(sample["device_model_cycles"])
    require(len(outputs) >= 2 and all(raw == outputs[0] for raw in outputs), "repeated output differs")
    require(len(set(cycles)) == 1, "repeated cycles differ")
    result = {
        "schema": "atlas.real_pointwise_application_region_verification.v1",
        "profile_sha256": digest(profile_raw),
        "program_sha256": digest(program),
        "output_sha256": digest(outputs[0]),
        "input0_sha256": digest(inputs[0]),
        "input1_sha256": digest(inputs[1]),
        "checked_cells": 400 * 1018,
        "model_cycles": cycles,
        "dma_load_bytes": profile["samples"][0]["dma_load_bytes"],
        "dma_store_bytes": profile["samples"][0]["dma_store_bytes"],
        "numerics": "rtl",
        "memory_backend": "CurveMemoryBackend",
        "host_isa_executed": False,
        "composed_layer_executed": False,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checked_cells": result["checked_cells"], "model_cycles": cycles}))


if __name__ == "__main__":
    main()
