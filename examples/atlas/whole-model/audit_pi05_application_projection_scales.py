#!/usr/bin/env python3
"""Audit selected π₀.₅ application C quantization against source projections.

The selected application uses direct F32-to-E4M3 scale zero. Earlier isolated
projection operands use BF16-to-E4M3 with explicit E8M0 scales. All errors in
this report are format-only; this does not execute seven application regions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from prepare_pi05_attention_score_operands import checked_host_encode, generated_host_encoder

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec

PROJECTIONS = (
    ("q", "self_attn.q_proj", 41, 2),
    ("k", "self_attn.k_proj", 50, 3),
    ("v", "self_attn.v_proj", 59, 4),
    ("o", "self_attn.o_proj", 133, 5),
    ("gate", "mlp.gate_proj", 160, 8),
    ("up", "mlp.up_proj", 167, 9),
    ("down", "mlp.down_proj", 174, 10),
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(root: Path, record: dict) -> np.ndarray:
    raw = (root / record["filename"]).read_bytes()
    if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
        raise ValueError(f"source fixture differs: {record['filename']}")
    return np.frombuffer(raw, dtype="<f4").reshape(record["shape"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-application", type=Path, required=True)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--isolated-operands", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    torch.set_num_threads(1)
    app_raw = (args.compiled_application / "manifest.json").read_bytes()
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    source_raw = (args.application_fixture / "manifest.json").read_bytes()
    app, projection, source = map(json.loads, (app_raw, projection_raw, source_raw))
    if projection["application_input_fixture_sha256"] != sha(source_raw):
        raise ValueError("source projection/application fixture binding differs")
    rows = []
    for short, name, index, weight_index in PROJECTIONS:
        region = next(item for item in app["regions"] if item["context_index"] == index)
        if region["description"]["kind"] != "contraction" or len(region["native_programs"]) != 1:
            raise ValueError(f"selected {short} region differs")
        native = region["native_programs"][0]
        conversion = region["description"]["precision_plan"]["inputs"]
        record = conversion[0]["conversion_spec"]
        if conversion[1]["conversion_spec"] != record or not record["policy"].endswith("scale-0"):
            raise ValueError(f"selected {short} input conversion differs")
        spec = FloatBoundarySpec(
            record["policy"],
            record["format"],
            record["direction"],
            max_normal_exponent_code=record["max_normal_exponent_code"],
            flush_below_normal=record["flush_below_normal"],
            admitted_code_ranges=tuple(map(tuple, record["admitted_code_ranges"])),
            canonicalize_negative_zero=record["canonicalize_negative_zero"],
        )
        if spec.record() != record:
            raise ValueError(f"selected {short} conversion spec differs")
        a = checked(args.projection_fixture, projection["rows"][name]["activation"])
        expected = checked(args.projection_fixture, projection["rows"][name]["source-output"])
        weight_record = source["inputs"][weight_index]
        if weight_record["source_name"] != f"{name}.weight":
            raise ValueError(f"source {short} weight differs")
        weight = checked(args.application_fixture, weight_record)
        if list(a.shape) != conversion[0]["source_window_shape"]:
            raise ValueError(f"source {short} activation shape differs")
        if list(weight.T.shape) != conversion[1]["source_window_shape"]:
            raise ValueError(f"source {short} weight shape differs")
        a_code, w_code = spec.encode(a), spec.encode(weight)
        c_root = args.compiled_application / "c-package/regions" / Path(native).name
        c_source = c_root / f"{Path(native).name}.c"
        temporary, encoder = generated_host_encoder(c_source, args.out.parent, region_name=Path(native).name)
        try:
            checked_host_encode(encoder.encode_q, np.ascontiguousarray(a), a_code)
            checked_host_encode(encoder.encode_k, np.ascontiguousarray(weight.T), w_code)
        finally:
            temporary.cleanup()
        restored_a = codes_to_f32(a_code, "fp8_e4m3")
        restored_w = codes_to_f32(w_code, "fp8_e4m3")
        actual = torch.matmul(torch.from_numpy(restored_a), torch.from_numpy(restored_w.T.copy())).numpy()
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        source_rms = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
        selected_rms = float(np.sqrt(np.mean(delta * delta)))
        isolated_manifest_raw = (
            args.isolated_operands / f"pi05-expert-{short}-real-operands-v1/manifest.json"
        ).read_bytes()
        isolated = json.loads(isolated_manifest_raw)
        if (
            isolated["matrix_shape"] != [*expected.shape, a.shape[1]]
            or isolated["source_activation_sha256"] != sha(a.tobytes())
            or isolated["files"]["source-output-f32.bin"]["sha256"] != sha(expected.tobytes())
        ):
            raise ValueError(f"isolated {short} source binding differs")
        rows.append(
            {
                "projection": short,
                "source_shape": [*expected.shape, a.shape[1]],
                "region_id": region["id"],
                "native_segment": native,
                "selected_program_sha256": sha((args.compiled_application / native / "program.bin").read_bytes()),
                "selected_generated_c_sha256": sha(c_source.read_bytes()),
                "selected_conversion_policy": record["policy"],
                "generated_c_input_conversion_checked_elements": [a.size, weight.size],
                "selected_activation_zero_fraction": float(np.mean(a_code == 0)),
                "selected_weight_zero_fraction": float(np.mean(w_code == 0)),
                "source_output_rms": source_rms,
                "selected_format_only_error_rms": selected_rms,
                "selected_format_only_relative_rms": selected_rms / source_rms,
                "isolated_bf16_to_fp8_activation_e8m0_code": isolated["activation_e8m0_code"],
                "isolated_bf16_to_fp8_weight_e8m0_code": isolated["weight_e8m0_code"],
                "isolated_format_only_error_rms": isolated["format_error_rms"],
                "selected_to_isolated_error_ratio": selected_rms / isolated["format_error_rms"],
                "isolated_operand_manifest_sha256": sha(isolated_manifest_raw),
            }
        )
    receipt = {
        "schema": "merlin.pi05_application_projection_scale_audit.v1",
        "scope": "seven_selected_generated_c_scale_zero_boundaries_vs_isolated_scaled_projection_fixtures",
        "compiled_application_manifest_sha256": sha(app_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_input_fixture_sha256": sha(source_raw),
        "selected_generated_c_conversion_checked_regions": len(rows),
        "selected_application_executed": False,
        "isolated_scale_converter_policy_differs": True,
        "rows": rows,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "regions": len(rows),
                "selected_to_isolated_error_ratios": [r["selected_to_isolated_error_ratio"] for r in rows],
            }
        )
    )


if __name__ == "__main__":
    main()
