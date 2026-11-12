#!/usr/bin/env python3
"""Attribute staged π₀.₅ output-projection error to P·V and FP8 operands."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from verify_real_matrix_receipt import unpack_output

from merlin.runtime.fp8_formats import codes_to_f32


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def error(actual: np.ndarray, reference: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    return {"rms": float(np.sqrt(np.mean(delta * delta))), "max_abs": float(np.max(np.abs(delta)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--operand-receipt", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--source-application-fixture", type=Path, required=True)
    parser.add_argument("--source-projection-fixture", type=Path, required=True)
    parser.add_argument("--isolated-o-operands", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    from npu_model.configs.numerics import RtlNumerics

    torch.set_num_threads(1)
    manifest_raw = (args.operands / "manifest.json").read_bytes()
    operand_raw, profile_raw, verification_raw = (
        args.operand_receipt.read_bytes(),
        args.profile.read_bytes(),
        args.verification.read_bytes(),
    )
    manifest, operand, profile, verification = map(
        json.loads, (manifest_raw, operand_raw, profile_raw, verification_raw)
    )
    if (
        operand["schema"] != "merlin.atlas_pi05_staged_o_projection_operands.v1"
        or operand["operand_manifest_sha256"] != sha(manifest_raw)
        or profile["real_operand_manifest_sha256"] != sha(manifest_raw)
        or verification["receipt_sha256"] != sha(profile_raw)
        or verification["operand_manifest_sha256"] != sha(manifest_raw)
        or manifest["activation_e8m0_code"] != 127
        or manifest["weight_e8m0_code"] != 127
    ):
        raise ValueError("selected staged O measurement differs")
    payloads = {}
    for name, record in manifest["files"].items():
        raw = (args.operands / name).read_bytes()
        if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
            raise ValueError(f"staged O operand differs: {name}")
        payloads[name] = raw
    staged_raw = (args.operands / "staged-activation-f32.bin").read_bytes()
    if sha(staged_raw) != manifest["staged_pv_activation_sha256"]:
        raise ValueError("staged P·V activation differs")
    staged = np.frombuffer(staged_raw, dtype="<f4").reshape(50, 2048)
    source = np.frombuffer(payloads["source-output-f32.bin"], dtype="<f4").reshape(50, 1024)
    selected_format = np.frombuffer(payloads["format-output-f32.bin"], dtype="<f4").reshape(50, 1024)
    q_a = codes_to_f32(np.frombuffer(payloads["activation-e4m3.bin"], dtype="u1").reshape(50, 2048), "fp8_e4m3")
    q_w = codes_to_f32(np.frombuffer(payloads["weight-e4m3.bin"], dtype="u1").reshape(1024, 2048), "fp8_e4m3")
    source_application_raw = (args.source_application_fixture / "manifest.json").read_bytes()
    source_projection_raw = (args.source_projection_fixture / "manifest.json").read_bytes()
    source_application, source_projection = json.loads(source_application_raw), json.loads(source_projection_raw)
    if (
        sha(source_application_raw) != manifest["application_fixture_sha256"]
        or sha(source_projection_raw) != manifest["projection_fixture_sha256"]
    ):
        raise ValueError("source fixture provenance differs")
    source_activation_record = source_projection["rows"]["self_attn.o_proj"]["activation"]
    source_activation_raw = (args.source_projection_fixture / source_activation_record["filename"]).read_bytes()
    weight_record = source_application["inputs"][5]
    weight_raw = (args.source_application_fixture / weight_record["filename"]).read_bytes()
    if (
        sha(source_activation_raw) != manifest["source_pv_activation_sha256"]
        or sha(weight_raw) != weight_record["sha256"]
        or weight_record["source_name"] != "self_attn.o_proj.weight"
    ):
        raise ValueError("source O activation or weight differs")
    source_activation = np.frombuffer(source_activation_raw, dtype="<f4").reshape(50, 2048)
    weight = np.frombuffer(weight_raw, dtype="<f4").reshape(1024, 2048)

    def dot(a: np.ndarray, w: np.ndarray) -> np.ndarray:
        return torch.matmul(torch.from_numpy(a.copy()), torch.from_numpy(w.T.copy())).numpy()

    if dot(source_activation, weight).tobytes() != source.tobytes():
        raise ValueError("source O projection does not reconstruct")
    if error(dot(q_a, q_w), selected_format)["max_abs"] > 1e-5:
        raise ValueError("selected O format witness differs")
    isolated_raw = (args.isolated_o_operands / "manifest.json").read_bytes()
    isolated = json.loads(isolated_raw)
    a_scale, w_scale = isolated["activation_e8m0_code"], isolated["weight_e8m0_code"]
    if isolated["source_activation_sha256"] != sha(source_activation_raw) or (a_scale, w_scale) != (120, 116):
        raise ValueError("isolated O scale contract differs")
    a_scaled = (
        RtlNumerics.from_fp8(RtlNumerics.to_fp8(torch.from_numpy(staged.copy()).to(torch.bfloat16), a_scale), a_scale)
        .float()
        .numpy()
    )
    w_scaled = (
        RtlNumerics.from_fp8(RtlNumerics.to_fp8(torch.from_numpy(weight.copy()).to(torch.bfloat16), w_scale), w_scale)
        .float()
        .numpy()
    )
    first = (args.outputs / profile["samples"][0]["output_file"]).read_bytes()
    second = (args.outputs / profile["samples"][1]["output_file"]).read_bytes()
    if (
        sha(first) != profile["samples"][0]["output_sha256"]
        or sha(second) != profile["samples"][1]["output_sha256"]
        or first != second
        or sha(first) != verification["output_sha256"]
    ):
        raise ValueError("measured O output differs")
    measured = unpack_output(first, 50, 1024)
    results = {
        "source_f32_reconstruction": error(dot(source_activation, weight), source),
        "measured_pv_with_f32_o_weight": error(dot(staged, weight), source),
        "selected_e4m3_o_activation_with_f32_weight": error(dot(q_a, weight), source),
        "measured_pv_with_selected_e4m3_o_weight": error(dot(staged, q_w), source),
        "selected_e4m3_both_operands_format_only": error(selected_format, source),
        "selected_e4m3_both_operands_npu_model": error(measured, source),
        "isolated_scaled_bf16_to_fp8_both_operands_format_only": error(dot(a_scaled, w_scaled), source),
    }
    if abs(results["selected_e4m3_both_operands_npu_model"]["rms"] - verification["error_vs_source_f32"]["rms"]) > 1e-6:
        raise ValueError("measured model error differs")
    report = {
        "schema": "merlin.pi05_staged_o_projection_analysis.v1",
        "scope": "measured_qk_score_scale_softmax_pv_then_selected_o_projection_separate_device_runs",
        "operand_manifest_sha256": sha(manifest_raw),
        "operand_receipt_sha256": sha(operand_raw),
        "profile_sha256": sha(profile_raw),
        "verification_sha256": sha(verification_raw),
        "source_application_fixture_sha256": sha(source_application_raw),
        "source_projection_fixture_sha256": sha(source_projection_raw),
        "isolated_o_operand_manifest_sha256": sha(isolated_raw),
        "staged_activation_sha256": sha(staged_raw),
        "model_output_sha256": sha(first),
        "model_cycles": verification["model_cycles"],
        "selected_input_scale_codes": [127, 127],
        "hypothetical_isolated_input_scale_codes": [a_scale, w_scale],
        "hypothetical_isolated_scales_compiled_or_measured_on_staged_input": False,
        "results": results,
        "composed_attention_or_layer_executed": False,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "model_cycles": report["model_cycles"],
                "model_error_rms": results["selected_e4m3_both_operands_npu_model"]["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
