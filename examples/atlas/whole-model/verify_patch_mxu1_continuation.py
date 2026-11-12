"""Independently check a real MXU1 patch tile against the pinned RTL arithmetic mirror."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_error(physical: bytes, reference: bytes, bias: bytes, scale: float) -> dict:
    import numpy as np

    bits = np.frombuffer(physical, dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
    raw = (bits.astype("<u4") << 16).view("<f4")
    actual = raw * scale + np.frombuffer(bias, dtype="<f4")[:32][None, :]
    target = np.frombuffer(reference, dtype="<f4").reshape(256, 1152)[:32, :32]
    delta = actual.astype(np.float64) - target
    return {
        "rms": float(np.sqrt(np.mean(delta * delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
    }


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--mxu0-output", type=Path, required=True)
    parser.add_argument("--mxu0-compiled", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    receipt_path = args.probe / "probe.json"
    receipt = json.loads(receipt_path.read_text())
    manifest_path = args.operands / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        receipt["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or receipt["model_measured"] is not True
        or receipt["compiled_timing_checked"] is not True
        or receipt["npu_model_words_equal"] is not True
        or receipt["memory_contract"]["numerics"] != "rtl"
        or receipt["memory_contract"]["curve_sha256"]
        != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        or receipt["operand_manifest_sha256"] != sha(manifest_path.read_bytes())
        or receipt["k_tiles"] != 19
        or receipt["source_k"] != 588
        or len(receipt["samples"]) != 2
        or len(receipt["mxu0_same_tile_model"]["samples"]) != 2
        or receipt["same_physical_e4m3_input_bytes"] is not True
    ):
        raise ValueError("MXU1 receipt has a changed model, memory, input, or timing contract")
    if any(
        sha((args.probe / name).read_bytes()) != expected for name, expected in receipt["replay_files_sha256"].items()
    ):
        raise ValueError("same-tile replay assets differ from their recorded hashes")
    binary = (args.probe / "program.bin").read_bytes()
    activation = (args.probe / "activation-tiles.bin").read_bytes()
    weight = (args.probe / "weight-tiles.bin").read_bytes()
    outputs = [(args.probe / f"mxu1-sample-{index:02d}.bin").read_bytes() for index in range(2)]
    mxu0_outputs = [(args.probe / f"mxu0-sample-{index:02d}.bin").read_bytes() for index in range(2)]
    mxu0_profile = receipt["mxu0_same_tile_model"]
    if (
        len(binary) != receipt["program_words"] * 4
        or sha(binary) != receipt["program_sha256"]
        or len(activation) != 19 * 1024
        or len(weight) != 19 * 1024
        or sha(activation) != receipt["activation_tiles_sha256"]
        or sha(weight) != receipt["weight_tiles_sha256"]
        or len(outputs[0]) != 2048
        or len(outputs[1]) != 2048
        or outputs[0] != outputs[1]
        or any(
            sha(output) != sample["output_sha256"] for output, sample in zip(outputs, receipt["samples"], strict=True)
        )
        or len(mxu0_outputs[0]) != 2048
        or len(mxu0_outputs[1]) != 2048
        or mxu0_outputs[0] != mxu0_outputs[1]
        or any(
            sha(output) != sample["output_sha256"]
            for output, sample in zip(mxu0_outputs, mxu0_profile["samples"], strict=True)
        )
    ):
        raise ValueError("MXU program, inputs, or repeated outputs differ from receipt")
    sys.path.insert(0, str(args.atlas_source / "python"))
    sys.path.insert(0, str(args.merlin_root / "src"))
    from atlas_mlir_native.looped_tiling import prepare_execution_plan

    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    request = KernelRequest.from_record(json.loads((args.mxu0_compiled / "source-request.json").read_text()))
    full, body, stream = prepare_execution_plan(request)
    if full.extents != (32, 32, 588) or stream is not None:
        raise ValueError("MXU0 compiler result is not a complete same-size tile")
    plan = json.loads((args.mxu0_compiled / "execution_plan.json").read_text())
    if receipt["mxu0_dram_layout"] != {
        "activation_address": plan["input_addresses"][0],
        "weight_address": plan["input_addresses"][1],
        "output_address": plan["output_addresses"][0],
    } or receipt["mxu1_dram_layout"] != {
        "activation_address": 0x90000000,
        "weight_address": 0x90000000 + 19 * 1024,
        "output_address": 0x90000000 + 38 * 1024,
    }:
        raise ValueError("same-tile DRAM plans changed")
    native_input = materialize_looped_mnk_inputs(
        body,
        {
            request.nodes[0].id: (args.operands / "patches-e4m3.bin").read_bytes()[: 32 * 588],
            request.nodes[1].id: (args.operands / "weights-e4m3.bin").read_bytes()[: 32 * 588],
        },
    )
    if native_input != (activation, weight):
        raise ValueError("MXU0 and MXU1 physical input bytes differ")
    mxu0_binary = (args.mxu0_compiled / "program.bin").read_bytes()
    if (
        sha(mxu0_binary) != receipt["mxu0_same_tile_program_sha256"]
        or mxu0_binary != (args.probe / "mxu0-program.bin").read_bytes()
        or sha((args.mxu0_compiled / "manifest.json").read_bytes()) != receipt["mxu0_compiler_manifest_sha256"]
    ):
        raise ValueError("MXU0 compiled program differs")
    source_dir = args.atlas_source / "test"
    sys.path.insert(0, str(source_dir))
    from mxu1_anchor_source_model import mxu1_reset_lane
    from test_mxu_numerics import bf16, fp8, round_bf16

    a = np.frombuffer(activation, dtype=np.uint8).reshape(19, 32, 32)
    w = np.frombuffer(weight, dtype=np.uint8).reshape(19, 32, 32)
    for name, values in (("activation", a), ("weight", w)):
        exponent = (values >> 3) & 15
        mantissa = values & 7
        if np.any((exponent == 0) & (mantissa != 0)) or np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError(f"{name} leaves the finite-normal or zero MXU1 source domain")
    actual = np.frombuffer(outputs[0], dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
    mismatches = []
    truncated = 0
    for row in range(32):
        for col in range(32):
            bits, discarded = mxu1_reset_lane(w[0, col].tobytes(), a[0, row].tobytes())
            truncated += discarded
            for k_tile in range(1, 19):
                product_sum = sum(
                    (
                        fp8(int(left)) * fp8(int(right))
                        for left, right in zip(w[k_tile, col], a[k_tile, row], strict=True)
                    ),
                    start=0,
                )
                bits = round_bf16(bf16(bits) + product_sum)
            if bits != actual[row, col]:
                mismatches.append([row, col, bits, int(actual[row, col])])
    if mismatches:
        raise ValueError(f"MXU1 model output differs from source arithmetic on {len(mismatches)} cells")
    mxu0 = args.mxu0_output.read_bytes()
    if (
        len(mxu0) != 128 * 192 * 2
        or sha(mxu0[:2048]) != receipt["mxu0_first_output_tile_sha256"]
        or mxu0_outputs[0] != mxu0[:2048]
    ):
        raise ValueError("MXU0 comparison tile differs")
    scale = 2.0 ** (manifest["image_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    bias = (args.operands / "bias-f32.bin").read_bytes()
    source = (args.operands / "source-output-f32.bin").read_bytes()
    format_only = (args.operands / "format-output-f32.bin").read_bytes()
    for packed_name, full in (("source-tile-f32.bin", source), ("format-tile-f32.bin", format_only)):
        expected_tile = np.frombuffer(full, dtype="<f4").reshape(256, 1152)[:32, :32].tobytes()
        if (args.probe / packed_name).read_bytes() != expected_tile:
            raise ValueError(f"replay {packed_name} differs from source operand")
    if (args.probe / "bias-tile-f32.bin").read_bytes() != bias[: 32 * 4]:
        raise ValueError("replay bias tile differs from source operand")
    mxu1_source = check_error(outputs[0], source, bias, scale)
    mxu0_source = check_error(mxu0[:2048], source, bias, scale)
    mxu1_format = check_error(outputs[0], format_only, bias, scale)
    mxu0_format = check_error(mxu0[:2048], format_only, bias, scale)
    if (
        abs(mxu1_source["rms"] - receipt["samples"][0]["output_metrics"]["error_vs_source_f32"]["rms"]) > 1e-12
        or abs(mxu0_source["rms"] - mxu0_profile["samples"][0]["output_metrics"]["error_vs_source_f32"]["rms"]) > 1e-12
        or receipt["samples"][0]["dma_bytes_by_operand"] != mxu0_profile["samples"][0]["dma_bytes_by_operand"]
    ):
        raise ValueError("same-tile numerical or DMA evidence differs from independent check")
    report = {
        "schema": "merlin.atlas_pi05_patch_mxu1_independent_check.v1",
        "scope": "one real 32x32 tile, 19 K tiles; hand-scheduled diagnostic, no semantic selection or RTL run",
        "receipt_sha256": sha(receipt_path.read_bytes()),
        "program_sha256": receipt["program_sha256"],
        "mxu0_program_sha256": receipt["mxu0_same_tile_program_sha256"],
        "operand_manifest_sha256": receipt["operand_manifest_sha256"],
        "same_physical_e4m3_input_bytes": True,
        "same_dma_bytes_by_operand": True,
        "replay_files_sha256": receipt["replay_files_sha256"],
        "rtl_arithmetic_mirror_sha256": sha((source_dir / "mxu1_anchor_source_model.py").read_bytes()),
        "bf16_fp8_reference_sha256": sha((source_dir / "test_mxu_numerics.py").read_bytes()),
        "finite_normal_or_zero_inputs": True,
        "exact_bf16_cells_checked": 1024,
        "bf16_mismatches": 0,
        "reset_products_truncated_by_anchor": truncated,
        "model_cycles": [sample["device_cycles"] for sample in receipt["samples"]],
        "mxu0_model_cycles": [sample["device_cycles"] for sample in mxu0_profile["samples"]],
        "mxu1_error_vs_source_f32": mxu1_source,
        "mxu0_error_vs_source_f32": mxu0_source,
        "mxu1_error_vs_format_only_f32": mxu1_format,
        "mxu0_error_vs_format_only_f32": mxu0_format,
        "mxu1_source_rms_reduction_fraction": 1 - mxu1_source["rms"] / mxu0_source["rms"],
        "mxu1_format_only_rms_reduction_fraction": 1 - mxu1_format["rms"] / mxu0_format["rms"],
        "mxu1_model_cycle_change_fraction": receipt["samples"][0]["device_cycles"]
        / mxu0_profile["samples"][0]["device_cycles"]
        - 1,
        "status": "verified_model_against_rtl_arithmetic_mirror",
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "cells": 1024,
                "source_rms_reduction": report["mxu1_source_rms_reduction_fraction"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
