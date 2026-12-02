#!/usr/bin/env python3
"""Stage measured π₀.₅ softmax probabilities and source V for eight P·V GEMMs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from prepare_pi05_attention_score_operands import checked_host_encode, generated_host_encoder
from probe_pi05_expert_softmax_prepare import checked_file

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--source-prepare", type=Path, required=True)
    parser.add_argument("--source-prepare-files", type=Path, required=True)
    parser.add_argument("--measured-softmax-profile", type=Path, required=True)
    parser.add_argument("--measured-softmax-verification", type=Path, required=True)
    parser.add_argument("--measured-softmax-output", type=Path, required=True)
    parser.add_argument("--compiled-application", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() or args.out.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    source_prepare_raw = args.source_prepare.read_bytes()
    profile_raw = args.measured_softmax_profile.read_bytes()
    verification_raw = args.measured_softmax_verification.read_bytes()
    projection, application, source_prepare, profile, verification = map(
        json.loads, (projection_raw, application_raw, source_prepare_raw, profile_raw, verification_raw)
    )
    if (
        projection["application_input_fixture_sha256"] != sha(application_raw)
        or source_prepare["application_fixture_sha256"] != sha(application_raw)
        or source_prepare["projection_fixture_sha256"] != sha(projection_raw)
        or verification["profile_sha256"] != sha(profile_raw)
        or profile["score_origin"] != "eight_measured_region_113_qk_outputs_then_measured_region_116_scale"
        or verification["score_origin"] != profile["score_origin"]
    ):
        raise ValueError("source or measured attention fixture provenance differs")
    measured_raw = args.measured_softmax_output.read_bytes()
    if len(measured_raw) != 8 * 50 * 1018 * 2 or sha(measured_raw) != profile["output_sha256"]:
        raise ValueError("measured softmax output differs from recorded model run")
    measured = (np.frombuffer(measured_raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    measured = measured.reshape(1, 8, 50, 1018)
    if not np.isfinite(measured).all():
        raise ValueError("measured probabilities contain nonfinite values")
    score_raw = (args.source_prepare_files / "source-scores-f32.bin").read_bytes()
    mask_raw = (args.source_prepare_files / "source-mask-f32.bin").read_bytes()
    for name, raw in (("source-scores-f32.bin", score_raw), ("source-mask-f32.bin", mask_raw)):
        record = source_prepare["files"][name]
        if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
            raise ValueError(f"{name} differs from source receipt")
    scores = np.frombuffer(score_raw, dtype="<f4").reshape(1, 8, 50, 1018)
    mask = np.frombuffer(mask_raw, dtype="<f4").reshape(1, 1, 50, 1018)
    source_prob = torch.softmax(torch.from_numpy(scores.copy()) + torch.from_numpy(mask.copy()), -1).numpy()
    value = checked_file(
        args.projection_fixture, projection["rows"]["self_attn.v_proj"]["source-output"], "<f4"
    ).reshape(1, 1, 50, 256)
    prefix_record = application["inputs"][16]
    if prefix_record["index"] != 16 or prefix_record["source_name"] != "prefix_value":
        raise ValueError("source prefix V input differs")
    prefix = checked_file(args.application_fixture, prefix_record, "<f4")
    all_values = np.broadcast_to(np.concatenate((prefix, value), axis=2), (1, 8, 1018, 256)).copy()
    source_product = torch.matmul(torch.from_numpy(source_prob.copy()), torch.from_numpy(all_values)).numpy()
    captured = checked_file(
        args.projection_fixture, projection["rows"]["self_attn.o_proj"]["activation"], "<f4"
    ).reshape(50, 2048)
    reconstructed = source_product.transpose(0, 2, 1, 3).reshape(50, 2048)
    if reconstructed.tobytes() != captured.tobytes():
        raise ValueError("source P·V differs from captured output projection activation")
    app_raw = (args.compiled_application / "manifest.json").read_bytes()
    app = json.loads(app_raw)
    region = next(item for item in app["regions"] if item["id"] == "region_140")
    if (
        region["description"]["kind"] != "contraction"
        or region["placement"] != "accelerator"
        or region["native_programs"] != ["segments/region_124"]
    ):
        raise ValueError("compiled P·V region differs")
    conversions = region["description"]["precision_plan"]["inputs"]
    spec_record = conversions[0]["matrix_conversion"]["conversion_spec"]
    if conversions[1]["matrix_conversion"]["conversion_spec"] != spec_record:
        raise ValueError("P·V operands select different E4M3 boundaries")
    spec = FloatBoundarySpec(
        spec_record["policy"],
        spec_record["format"],
        spec_record["direction"],
        max_normal_exponent_code=spec_record["max_normal_exponent_code"],
        flush_below_normal=spec_record["flush_below_normal"],
        admitted_code_ranges=tuple(map(tuple, spec_record["admitted_code_ranges"])),
        canonicalize_negative_zero=spec_record["canonicalize_negative_zero"],
    )
    if spec.record() != spec_record:
        raise ValueError("selected P·V boundary could not be reconstructed")
    program = (args.compiled_application / "segments/region_124/program.bin").read_bytes()
    segment = next(item for item in app["segments"] if item["path"] == "segments/region_124")
    if sha(program) != segment["binary_sha256"]:
        raise ValueError("compiled P·V program differs")
    c_source = args.compiled_application / "c-package/regions/region_124/region_124_batch.c"
    temporary, host_encoder = generated_host_encoder(c_source, args.out_dir.parent, region_name="region_124")
    args.out_dir.mkdir(parents=True)
    heads = []
    try:
        for head in range(8):
            folder = args.out_dir / f"head-{head:02d}"
            folder.mkdir()
            activation = np.ascontiguousarray(measured[0, head], dtype="<f4")
            weight = np.ascontiguousarray(all_values[0, head], dtype="<f4")
            activation_codes = spec.encode(activation)
            weight_codes = spec.encode(np.ascontiguousarray(weight.T))
            checked_host_encode(host_encoder.encode_q, activation, activation_codes)
            checked_host_encode(host_encoder.encode_k, weight, weight_codes)
            decoded_a = codes_to_f32(activation_codes, "fp8_e4m3")
            decoded_w = codes_to_f32(weight_codes, "fp8_e4m3")
            format_product = torch.matmul(torch.from_numpy(decoded_a), torch.from_numpy(decoded_w.T.copy())).numpy()
            payloads = {
                "activation-e4m3.bin": activation_codes.tobytes(),
                "weight-e4m3.bin": weight_codes.tobytes(),
                "source-output-f32.bin": np.ascontiguousarray(source_product[0, head], dtype="<f4").tobytes(),
                "format-output-f32.bin": np.ascontiguousarray(format_product, dtype="<f4").tobytes(),
            }
            files = {}
            for name, raw in payloads.items():
                (folder / name).write_bytes(raw)
                files[name] = {"filename": name, "bytes": len(raw), "sha256": sha(raw)}
            operand_kind = "".join(
                ("measured_bf16_softmax_probabilities_and_source_prefix_extended_v_e4m3; ", "scale_zero_diagnostic")
            )
            manifest = {
                "schema": "merlin.atlas_real_matrix_operands.v1",
                "scope": f"pi05_expert_layer_0_attention_value_product_head_{head}",
                "operand_kind": operand_kind,
                "scale_contract": "E8M0 code 127 for each operand; no dynamic scale; zero bias",
                "matrix_shape": [50, 256, 1018],
                "activation_e8m0_code": 127,
                "weight_e8m0_code": 127,
                "head_index": head,
                "program_sha256": sha(program),
                "projection_fixture_sha256": sha(projection_raw),
                "source_prepare_sha256": sha(source_prepare_raw),
                "measured_softmax_profile_sha256": sha(profile_raw),
                "measured_softmax_verification_sha256": sha(verification_raw),
                "measured_softmax_output_sha256": sha(measured_raw),
                "application_manifest_sha256": sha(app_raw),
                "input_conversion_spec": spec_record,
                "files": files,
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            heads.append(
                {"head": head, "manifest_sha256": sha((folder / "manifest.json").read_bytes()), "files": files}
            )
    finally:
        temporary.cleanup()
    receipt = {
        "schema": "merlin.atlas_pi05_value_product_operands.v1",
        "scope": "eight_measured_softmax_times_source_value_matrices_one_expert_layer",
        "projection_fixture_sha256": sha(projection_raw),
        "source_prepare_sha256": sha(source_prepare_raw),
        "measured_softmax_profile_sha256": sha(profile_raw),
        "measured_softmax_verification_sha256": sha(verification_raw),
        "measured_softmax_output_sha256": sha(measured_raw),
        "application_manifest_sha256": sha(app_raw),
        "program_sha256": sha(program),
        "generated_host_c_sha256": sha(c_source.read_bytes()),
        "source_output_projection_activation_sha256": sha(captured.tobytes()),
        "generated_host_c_input_conversion_checked_heads": 8,
        "matrix_shape_each_head": [50, 256, 1018],
        "heads": heads,
        "device_execution": False,
        "composed_attention_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"heads": len(heads), "shape": receipt["matrix_shape_each_head"]}))


if __name__ == "__main__":
    main()
