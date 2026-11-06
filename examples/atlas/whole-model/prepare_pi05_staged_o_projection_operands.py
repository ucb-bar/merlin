#!/usr/bin/env python3
"""Stage eight measured P·V heads as the selected application's O projection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from prepare_pi05_attention_score_operands import checked_host_encode, generated_host_encoder
from verify_real_matrix_receipt import unpack_output

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(root: Path, record: dict, dtype: str) -> np.ndarray:
    raw = (root / record["filename"]).read_bytes()
    if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
        raise ValueError(f"source file differs: {record['filename']}")
    return np.frombuffer(raw, dtype=dtype).reshape(record["shape"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--value-operands", type=Path, required=True)
    parser.add_argument("--value-profiles", type=Path, required=True)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--compiled-application", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out_dir.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    top_raw = (args.value_operands.parent / (args.value_operands.name + ".json")).read_bytes()
    top = json.loads(top_raw)
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    projection, application = json.loads(projection_raw), json.loads(application_raw)
    if (
        top["schema"] != "merlin.atlas_pi05_value_product_operands.v1"
        or top["projection_fixture_sha256"] != sha(projection_raw)
        or projection["application_input_fixture_sha256"] != sha(application_raw)
    ):
        raise ValueError("source and P·V fixture binding differs")
    physical_heads = []
    head_records = []
    for head in range(8):
        item = top["heads"][head]
        manifest_raw = (args.value_operands / f"head-{head:02d}/manifest.json").read_bytes()
        profile_path = args.value_profiles / f"pi05-value-product-head{head:02d}-profile-v1.json"
        profile_raw = profile_path.read_bytes()
        profile = json.loads(profile_raw)
        first = (args.value_profiles / f"pi05-value-product-head{head:02d}-output-v1/sample-00.bin").read_bytes()
        second = (args.value_profiles / f"pi05-value-product-head{head:02d}-output-v1/sample-01.bin").read_bytes()
        if (
            item["head"] != head
            or sha(manifest_raw) != item["manifest_sha256"]
            or profile["real_operand_manifest_sha256"] != sha(manifest_raw)
            or profile["program_sha256"] != top["program_sha256"]
            or len(profile["samples"]) != 2
            or sha(first) != profile["samples"][0]["output_sha256"]
            or sha(second) != profile["samples"][1]["output_sha256"]
            or first != second
        ):
            raise ValueError(f"P·V head {head} measured output differs")
        physical_heads.append(unpack_output(first, 50, 256))
        head_records.append(
            {
                "head": head,
                "profile_sha256": sha(profile_raw),
                "manifest_sha256": sha(manifest_raw),
                "physical_output_sha256": sha(first),
            }
        )
    staged = np.ascontiguousarray(np.stack(physical_heads).transpose(1, 0, 2).reshape(50, 2048), dtype="<f4")
    if not np.isfinite(staged).all():
        raise ValueError("staged P·V output is nonfinite")
    source_activation = checked(args.projection_fixture, projection["rows"]["self_attn.o_proj"]["activation"], "<f4")
    source_output = checked(args.projection_fixture, projection["rows"]["self_attn.o_proj"]["source-output"], "<f4")
    weight_record = application["inputs"][5]
    if weight_record["source_name"] != "self_attn.o_proj.weight":
        raise ValueError("source O weight differs")
    weight = checked(args.application_fixture, weight_record, "<f4")
    app_raw = (args.compiled_application / "manifest.json").read_bytes()
    app = json.loads(app_raw)
    region = next(item for item in app["regions"] if item["id"] == "region_149")
    if (
        region["context_index"] != 133
        or region["native_programs"] != ["segments/region_133"]
        or region["description"]["kind"] != "contraction"
    ):
        raise ValueError("selected O projection differs")
    conversions = region["description"]["precision_plan"]["inputs"]
    record = conversions[0]["conversion_spec"]
    if conversions[1]["conversion_spec"] != record:
        raise ValueError("selected O operand boundaries differ")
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
        raise ValueError("selected O boundary could not be reconstructed")
    program = (args.compiled_application / "segments/region_133/program.bin").read_bytes()
    segment = next(item for item in app["segments"] if item["path"] == "segments/region_133")
    if sha(program) != segment["binary_sha256"]:
        raise ValueError("selected O program differs")
    c_source = args.compiled_application / "c-package/regions/region_133/region_133.c"
    temporary, host_encoder = generated_host_encoder(c_source, args.out_dir.parent, region_name="region_133")
    try:
        a_code = spec.encode(staged)
        w_code = spec.encode(weight)
        checked_host_encode(host_encoder.encode_q, staged, a_code)
        checked_host_encode(host_encoder.encode_k, np.ascontiguousarray(weight.T), w_code)
    finally:
        temporary.cleanup()
    a_f32 = codes_to_f32(a_code, "fp8_e4m3")
    w_f32 = codes_to_f32(w_code, "fp8_e4m3")
    format_output = torch.matmul(torch.from_numpy(a_f32), torch.from_numpy(w_f32.T.copy())).numpy()
    args.out_dir.mkdir(parents=True)
    payloads = {
        "activation-e4m3.bin": a_code.tobytes(),
        "weight-e4m3.bin": w_code.tobytes(),
        "source-output-f32.bin": np.ascontiguousarray(source_output).tobytes(),
        "format-output-f32.bin": np.ascontiguousarray(format_output, dtype="<f4").tobytes(),
    }
    files = {}
    for name, raw in payloads.items():
        (args.out_dir / name).write_bytes(raw)
        files[name] = {"filename": name, "bytes": len(raw), "sha256": sha(raw)}
    staged_raw = staged.tobytes()
    (args.out_dir / "staged-activation-f32.bin").write_bytes(staged_raw)
    manifest = {
        "schema": "merlin.atlas_real_matrix_operands.v1",
        "scope": "pi05_expert_layer_0_staged_attention_o_projection_selected_scale_zero",
        "operand_kind": "measured_pv_activation_and_source_checkpoint_o_weight_e4m3; selected_application_scale_zero",
        "scale_contract": "selected application generated C E4M3 conversion, E8M0 code 127 each; no dynamic scale",
        "matrix_shape": [50, 1024, 2048],
        "activation_e8m0_code": 127,
        "weight_e8m0_code": 127,
        "program_sha256": sha(program),
        "source_pv_activation_sha256": sha(source_activation.tobytes()),
        "staged_pv_activation_sha256": sha(staged_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_fixture_sha256": sha(application_raw),
        "compiled_application_manifest_sha256": sha(app_raw),
        "value_product_operand_receipt_sha256": sha(top_raw),
        "value_product_heads": head_records,
        "generated_host_c_sha256": sha(c_source.read_bytes()),
        "selected_input_conversion_spec": record,
        "files": files,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    receipt = {
        "schema": "merlin.atlas_pi05_staged_o_projection_operands.v1",
        "scope": "measured_qk_score_scale_softmax_pv_then_selected_scale_zero_o_projection_operands",
        "operand_manifest_sha256": sha((args.out_dir / "manifest.json").read_bytes()),
        "staged_activation_sha256": sha(staged_raw),
        "source_activation_sha256": sha(source_activation.tobytes()),
        "source_output_sha256": sha(source_output.tobytes()),
        "program_sha256": sha(program),
        "generated_host_c_sha256": sha(c_source.read_bytes()),
        "host_conversion_checked_elements": [staged.size, weight.size],
        "device_execution": False,
        "composed_attention_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"shape": manifest["matrix_shape"], "staged_activation_sha256": sha(staged_raw)}))


if __name__ == "__main__":
    main()
