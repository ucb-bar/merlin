#!/usr/bin/env python3
"""Bind two compiled +3/+11 application GEMMs to captured π₀.₅ operands."""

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

CASES = (("q", "self_attn.q_proj", 41, 2), ("down", "mlp.down_proj", 174, 10))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(root: Path, record: dict) -> np.ndarray:
    raw = (root / record["filename"]).read_bytes()
    if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
        raise ValueError(f"source fixture differs: {record['filename']}")
    return np.frombuffer(raw, dtype="<f4").reshape(record["shape"])


def spec_from_record(record: dict) -> FloatBoundarySpec:
    spec = FloatBoundarySpec(
        record["policy"],
        record["format"],
        record["direction"],
        max_normal_exponent_code=record["max_normal_exponent_code"],
        flush_below_normal=record["flush_below_normal"],
        admitted_code_ranges=tuple(map(tuple, record["admitted_code_ranges"])),
        canonicalize_negative_zero=record["canonicalize_negative_zero"],
        pre_encode_scale_exponent=record["pre_encode_scale_exponent"],
    )
    if spec.record() != record:
        raise ValueError("compiled conversion record differs from reconstructed converter")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-application", type=Path, required=True)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() or args.out.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    app_raw = (args.compiled_application / "manifest.json").read_bytes()
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    app, projection, application = map(json.loads, (app_raw, projection_raw, application_raw))
    if projection["application_input_fixture_sha256"] != sha(application_raw):
        raise ValueError("projection fixture does not bind application inputs")
    args.out_dir.mkdir(parents=True)
    rows = []
    for short, name, index, weight_index in CASES:
        region = next(r for r in app["regions"] if r["context_index"] == index)
        if region["description"]["kind"] != "contraction" or len(region["native_programs"]) != 1:
            raise ValueError(f"compiled {short} contraction differs")
        native = region["native_programs"][0]
        segment = next(s for s in app["segments"] if s["path"] == native)
        program = (args.compiled_application / native / "program.bin").read_bytes()
        if sha(program) != segment["binary_sha256"]:
            raise ValueError(f"compiled {short} program differs")
        precision = region["description"]["precision_plan"]
        input_records = [i["conversion_spec"] for i in precision["inputs"]]
        if [r["pre_encode_scale_exponent"] for r in input_records] != [3, 11]:
            raise ValueError("compiled global scale pair differs")
        output_record = precision["output"]["conversion_spec"]
        if output_record["post_decode_scale_exponent"] != -14:
            raise ValueError("compiled output restore scale differs")
        specs = [spec_from_record(record) for record in input_records]
        source = projection["rows"][name]
        activation = np.ascontiguousarray(checked(args.projection_fixture, source["activation"]))
        expected = np.ascontiguousarray(checked(args.projection_fixture, source["source-output"]))
        weight_record = application["inputs"][weight_index]
        if weight_record["source_name"] != f"{name}.weight":
            raise ValueError(f"source {short} weight differs")
        weight = np.ascontiguousarray(checked(args.application_fixture, weight_record))
        if (
            list(activation.shape) != precision["inputs"][0]["source_window_shape"]
            or list(weight.T.shape) != precision["inputs"][1]["source_window_shape"]
        ):
            raise ValueError(f"source {short} dimensions differ from compiled region")
        a_code, w_code = specs[0].encode(activation), specs[1].encode(weight)
        c_source = args.compiled_application / "c-package/regions" / Path(native).name / f"{Path(native).name}.c"
        temporary, encoder = generated_host_encoder(c_source, args.out_dir, region_name=Path(native).name)
        try:
            checked_host_encode(encoder.encode_q, activation, a_code)
            checked_host_encode(encoder.encode_k, np.ascontiguousarray(weight.T), w_code)
        finally:
            temporary.cleanup()
        a_f32 = codes_to_f32(a_code, "fp8_e4m3")
        w_f32 = codes_to_f32(w_code, "fp8_e4m3")
        raw = torch.matmul(torch.from_numpy(a_f32), torch.from_numpy(w_f32.T.copy())).numpy()
        restored = np.ascontiguousarray(np.ldexp(raw.astype(np.float32), -14), dtype="<f4")
        folder = args.out_dir / short
        folder.mkdir()
        payloads = {
            "activation-e4m3.bin": a_code.tobytes(),
            "weight-e4m3.bin": w_code.tobytes(),
            "source-output-f32.bin": expected.tobytes(),
            "format-output-f32.bin": restored.tobytes(),
        }
        files = {}
        for filename, data in payloads.items():
            (folder / filename).write_bytes(data)
            files[filename] = {"filename": filename, "bytes": len(data), "sha256": sha(data)}
        delta = restored.astype(np.float64) - expected.astype(np.float64)
        manifest = {
            "schema": "merlin.atlas_real_matrix_operands.v1",
            "scope": f"pi05_expert_layer_0_{short}_compiled_diagnostic_global_scale_3_11",
            "operand_kind": "captured_source_activation_and_checkpoint_weight; generated_C_conversions_checked",
            "scale_contract": "compiled application E4M3 inputs 2**3, 2**11; BF16 output restored by 2**-14",
            "matrix_shape": [*expected.shape, activation.shape[1]],
            "activation_e8m0_code": 124,
            "weight_e8m0_code": 116,
            "program_sha256": sha(program),
            "source_activation_sha256": sha(activation.tobytes()),
            "source_weight_sha256": sha(weight.tobytes()),
            "projection_fixture_sha256": sha(projection_raw),
            "application_fixture_sha256": sha(application_raw),
            "compiled_application_manifest_sha256": sha(app_raw),
            "generated_host_c_sha256": sha(c_source.read_bytes()),
            "selected_input_conversion_specs": input_records,
            "selected_output_conversion_spec": output_record,
            "files": files,
        }
        manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (folder / "manifest.json").write_bytes(manifest_raw)
        rows.append(
            {
                "projection": short,
                "native_segment": native,
                "program_sha256": sha(program),
                "operand_manifest_sha256": sha(manifest_raw),
                "generated_host_c_sha256": sha(c_source.read_bytes()),
                "format_only_error_rms": float(np.sqrt(np.mean(delta * delta))),
                "source_output_rms": float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))),
                "activation_zero_fraction": float(np.mean(a_code == 0)),
                "weight_zero_fraction": float(np.mean(w_code == 0)),
                "host_conversion_checked_elements": [activation.size, weight.size],
            }
        )
    receipt = {
        "schema": "merlin.pi05_scaled_application_projection_operands.v1",
        "scope": "two_captured_projection_operands_bound_to_compiled_global_3_11_diagnostic_application",
        "compiled_application_manifest_sha256": sha(app_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_fixture_sha256": sha(application_raw),
        "rows": rows,
        "device_execution": False,
        "complete_layer_execution": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({r["projection"]: r["format_only_error_rms"] for r in rows}))


if __name__ == "__main__":
    main()
