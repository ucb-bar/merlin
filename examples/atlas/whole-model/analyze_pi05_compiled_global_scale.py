#!/usr/bin/env python3
"""Bind compiled +3/+11 π₀.₅ Q/down GEMM receipts to one exact evidence set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
CASES = (
    ("q", "region_041", "pi05-scaled-q-profile-v2.json"),
    ("down", "region_174", "pi05-scaled-down-profile-v1.json"),
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(root: Path, path: str, files: dict) -> dict:
    raw = (root / path).read_bytes()
    files[path] = sha(raw)
    return json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    root = args.evidence_root
    files: dict[str, str] = {}
    app_report = checked(root, "pi05-global311-application-v4.json", files)
    app = checked(root, "pi05-global311-application-v4/manifest.json", files)
    operands = checked(root, "pi05-scaled-application-projection-operands-v1.json", files)
    if (
        app_report["status"] != "emitted_diagnostic"
        or app_report["contraction_scale_exponents"] != [3, 11]
        or app_report["program_count"] != 48
        or app_report["model_execution"]
        or app_report["numerical_qualification"]
        or operands["compiled_application_manifest_sha256"] != files["pi05-global311-application-v4/manifest.json"]
        or len(operands["rows"]) != 2
    ):
        raise ValueError("compiled diagnostic application or operand receipt differs")
    rows = []
    for short, segment_name, profile_name in CASES:
        operand_base = f"pi05-scaled-application-projection-operands-v1/{short}"
        operand = checked(root, f"{operand_base}/manifest.json", files)
        item = next(row for row in operands["rows"] if row["projection"] == short)
        native = f"segments/{segment_name}"
        region = next(row for row in app["regions"] if row["native_programs"] == [native])
        segment = next(row for row in app["segments"] if row["path"] == native)
        profile = checked(root, profile_name, files)
        verify_name = f"pi05-scaled-{short}-verification-v1.json"
        verify = checked(root, verify_name, files)
        binary_path = f"pi05-global311-application-v4/{native}/program.bin"
        c_path = f"pi05-global311-application-v4/c-package/regions/{segment_name}/{segment_name}.c"
        files[binary_path] = sha((root / binary_path).read_bytes())
        files[c_path] = sha((root / c_path).read_bytes())
        for filename in ("manifest.json", "source-request.json", "execution_plan.json", "looped-mnk-tiling.json"):
            path = f"pi05-global311-application-v4/{native}/{filename}"
            files[path] = sha((root / path).read_bytes())
        if (
            item["operand_manifest_sha256"] != files[f"{operand_base}/manifest.json"]
            or not (operand["program_sha256"] == segment["binary_sha256"] == files[binary_path])
            or operand["generated_host_c_sha256"] != files[c_path]
            or operand["compiled_application_manifest_sha256"] != files["pi05-global311-application-v4/manifest.json"]
            or profile["program_sha256"] != files[binary_path]
            or profile["execution_plan_sha256"] != files[f"pi05-global311-application-v4/{native}/execution_plan.json"]
            or profile["real_operand_manifest_sha256"] != files[f"{operand_base}/manifest.json"]
            or profile["model_revision"] != MODEL_REVISION
            or profile["memory_contract"]["curve_sha256"] != CURVE_SHA256
            or profile["memory_contract"]["backend"] != "CurveMemoryBackend"
            or profile["memory_contract"]["numerics"] != "rtl"
            or len(profile["samples"]) != 2
            or not profile["repeatability"]["passed"]
            or verify["receipt_sha256"] != files[profile_name]
            or verify["operand_manifest_sha256"] != files[f"{operand_base}/manifest.json"]
            or verify["program_sha256"] != files[binary_path]
            or verify["model_cycles"] != [s["device_cycles"] for s in profile["samples"]]
            or verify["rtl_fma_sampled_mac_checks"] < 4
            or region["description"]["precision_plan"]["output"]["conversion_spec"]["post_decode_scale_exponent"] != -14
            or [
                i["conversion_spec"]["pre_encode_scale_exponent"]
                for i in region["description"]["precision_plan"]["inputs"]
            ]
            != [3, 11]
        ):
            raise ValueError(f"compiled {short} evidence differs")
        if operand["activation_e8m0_code"] != 124 or operand["weight_e8m0_code"] != 116:
            raise ValueError(f"compiled {short} scale differs")
        for filename, record in operand["files"].items():
            path = f"{operand_base}/{filename}"
            raw = (root / path).read_bytes()
            if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
                raise ValueError(f"compiled {short} operand differs: {filename}")
            files[path] = sha(raw)
        outputs = []
        for i, sample in enumerate(profile["samples"]):
            path = f"pi05-scaled-{short}-output-v{2 if short == 'q' else 1}/sample-{i:02d}.bin"
            files[path] = sha((root / path).read_bytes())
            if files[path] != sample["output_sha256"]:
                raise ValueError(f"compiled {short} output differs")
            outputs.append(files[path])
        if outputs != [outputs[0]] * 2 or verify["output_sha256"] != outputs[0]:
            raise ValueError(f"compiled {short} output repeatability differs")
        rows.append(
            {
                "projection": short,
                "source_shape": operand["matrix_shape"],
                "program_sha256": files[binary_path],
                "generated_host_c_sha256": files[c_path],
                "model_cycles": verify["model_cycles"],
                "source_rms": verify["source_rms_f32"],
                "format_only_error_rms": verify["format_only_vs_source_f32"]["rms"],
                "model_error_rms": verify["error_vs_source_f32"]["rms"],
                "model_vs_format_error_rms": verify["error_vs_format_only_f32"]["rms"],
                "format_only_relative_rms": verify["format_only_vs_source_f32"]["rms"] / verify["source_rms_f32"],
                "model_relative_rms": verify["error_vs_source_f32"]["rms"] / verify["source_rms_f32"],
                "rtl_fma_sampled_mac_checks": verify["rtl_fma_sampled_mac_checks"],
                "output_sha256": outputs[0],
            }
        )
    mxu1_root = "pi05-scaled-q-mxu1-full-v1"
    mxu1 = checked(root, f"{mxu1_root}/matrix-body.json", files)
    mxu1_verify = checked(root, "pi05-scaled-q-mxu1-verification-v1.json", files)
    q = rows[0]
    if (
        mxu1["schema"] != "merlin.atlas_pi05_real_expert_q_mxu1_matrix.v1"
        or not mxu1["complete"]
        or mxu1["tiles_measured"] != 128
        or mxu1["aggregate_model_cycles"] != [7_410_048, 7_410_048]
        or mxu1["operand_manifest_sha256"] != files["pi05-scaled-application-projection-operands-v1/q/manifest.json"]
        or mxu1["native_program_sha256"] != q["program_sha256"]
        or mxu1["native_output_sha256"] != q["output_sha256"]
        or mxu1["model_revision"] != MODEL_REVISION
        or mxu1["memory_contract"]["curve_sha256"] != CURVE_SHA256
        or mxu1["memory_contract"]["numerics"] != "rtl"
        or not mxu1["same_physical_e4m3_input_bytes"]
        or mxu1["rtl_simulated"]
        or mxu1["source_layer_equivalence_qualified"]
        or mxu1_verify["matrix_receipt_sha256"] != files[f"{mxu1_root}/matrix-body.json"]
        or mxu1_verify["operand_manifest_sha256"]
        != files["pi05-scaled-application-projection-operands-v1/q/manifest.json"]
        or mxu1_verify["native_profile_sha256"] != files["pi05-scaled-q-profile-v2.json"]
        or mxu1_verify["tiles_checked"] != 128
        or mxu1_verify["rtl_arithmetic_cells_checked"] != 640
        or mxu1_verify["semantic_mxu1_selected"]
        or mxu1_verify["rtl_simulated"]
        or mxu1_verify["mxu1_error_vs_source_f32"] != mxu1["mxu1_error_vs_source_f32"]
        or mxu1_verify["native_mxu0_error_vs_source_f32"]["rms"] != q["model_error_rms"]
    ):
        raise ValueError("same-byte MXU1 Q diagnostic differs")
    expected_files = {
        "program.bin": mxu1["mxu1_program_sha256"],
        "native-activation-tiles.bin": mxu1_verify["native_activation_tiles_sha256"],
        "native-weight-tiles.bin": mxu1_verify["native_weight_tiles_sha256"],
        "full-output-sample-00.bin": mxu1["mxu1_output_sha256"],
        "full-output-sample-01.bin": mxu1["mxu1_output_sha256"],
    }
    for filename, expected in expected_files.items():
        path = f"{mxu1_root}/{filename}"
        files[path] = sha((root / path).read_bytes())
        if files[path] != expected:
            raise ValueError(f"same-byte MXU1 Q file differs: {filename}")
    for filename in ("mxu1-expert-q-tile.mlir", "mxu1-expert-q-tile.S"):
        path = f"{mxu1_root}/{filename}"
        files[path] = sha((root / path).read_bytes())
    for tile in mxu1["tiles"]:
        folder = f"tile-m{tile['m_start']:02d}-n{tile['n_start']:04d}"
        for repeat in (0, 1):
            path = f"{mxu1_root}/{folder}/mxu1-sample-{repeat:02d}.bin"
            files[path] = sha((root / path).read_bytes())
            if files[path] != tile["output_sha256"]:
                raise ValueError(f"same-byte MXU1 Q tile differs: {folder}")
    q_mxu1 = {
        "model_cycles": mxu1["aggregate_model_cycles"],
        "model_error_rms": mxu1_verify["mxu1_error_vs_source_f32"]["rms"],
        "model_vs_format_error_rms": mxu1_verify["mxu1_error_vs_format_only_f32"]["rms"],
        "model_relative_rms": mxu1_verify["mxu1_error_vs_source_f32"]["rms"] / q["source_rms"],
        "rtl_arithmetic_cells_checked": 640,
        "same_physical_e4m3_input_bytes": True,
        "semantic_mxu1_selected": False,
    }
    receipt = {
        "schema": "merlin.pi05_compiled_global_scale_diagnostic.v1",
        "scope": "two_separate_captured_projection_matrix_bodies_from_compiled_global_3_11_application",
        "compiled_application_programs": app_report["program_count"],
        "model_revision": MODEL_REVISION,
        "memory_curve_sha256": CURVE_SHA256,
        "numerics": "rtl",
        "complete_layer_executed": False,
        "rtl_simulated": False,
        "model_quality_qualified": False,
        "rows": rows,
        "q_mxu1": q_mxu1,
        "files": files,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({row["projection"]: row["model_relative_rms"] for row in rows}))


if __name__ == "__main__":
    main()
