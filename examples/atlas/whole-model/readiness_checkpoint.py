#!/usr/bin/env python3
"""Build a deterministic Atlas full-model readiness checkpoint from reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SPEC = Path(__file__).with_name("shape_contracts.json")
PI05_MANIFEST = Path(__file__).with_name("pi05_checkpoint_manifest.json")
PI05_OBSERVATION = Path(__file__).with_name("pi05_public_observation.json")
REQUIRED = (
    "demand",
    "gemm_sweep",
    "attention_sweep",
    "gemma_prefill_observed",
    "gemma_decode_observed",
    "pi05_observed",
    "gemma_prefill_frontend",
    "gemma_decode_frontend",
    "pi05_frontend",
    "gemma_prefill_semantic",
    "gemma_decode_semantic",
    "pi05_semantic",
    "gemma_prefill_application",
    "gemma_decode_application",
    "pi05_application",
    "pi05_checkpoint_receipt",
    "pi05_weight_probe",
    "pi05_observation_receipt",
    "pi05_vision_probe",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(inputs: dict[str, object], spec: dict) -> dict:
    if set(inputs) != {*REQUIRED, "npu_profiles"} or not isinstance(inputs["npu_profiles"], list):
        raise ValueError("readiness inputs need every named report and an npu_profiles list")
    paths = {key: Path(inputs[key]) for key in REQUIRED}
    reports = {key: json.loads(path.read_text()) for key, path in paths.items()}
    profiles = [json.loads(Path(path).read_text()) for path in inputs["npu_profiles"]]
    contract = _sha(SPEC)
    for key in (
        "demand",
        "gemma_prefill_observed",
        "gemma_decode_observed",
        "pi05_observed",
        "gemma_prefill_frontend",
        "gemma_decode_frontend",
        "pi05_frontend",
    ):
        if reports[key]["source_contract_sha256"] != contract:
            raise ValueError(f"{key} differs from the pinned source contract")
    if reports["gemm_sweep"]["demand_source_contract_sha256"] != contract:
        raise ValueError("GEMM sweep differs from the source contract")
    if reports["attention_sweep"]["source_contract_sha256"] != contract:
        raise ValueError("attention sweep differs from the source contract")
    for name in ("gemma_prefill", "gemma_decode", "pi05"):
        if reports[f"{name}_semantic"]["linalg_sha256"] != reports[f"{name}_frontend"]["linalg_sha256"]:
            raise ValueError(f"{name} semantic probe differs from its frontend MLIR")
    for name in ("gemma_prefill", "gemma_decode", "pi05"):
        if reports[f"{name}_application"]["linalg_sha256"] != reports[f"{name}_frontend"]["linalg_sha256"]:
            raise ValueError(f"{name} application probe differs from its frontend MLIR")
    gemm = reports["gemm_sweep"]
    attention = reports["attention_sweep"]
    checkpoint = reports["pi05_checkpoint_receipt"]
    weight_probe = reports["pi05_weight_probe"]
    observation = reports["pi05_observation_receipt"]
    vision_probe = reports["pi05_vision_probe"]
    checkpoint_manifest = json.loads(PI05_MANIFEST.read_text())
    if (
        checkpoint["source_manifest_sha256"] != _sha(PI05_MANIFEST)
        or not checkpoint["complete"]
        or checkpoint["verified_bytes"] != sum(int(row["size"]) for row in checkpoint_manifest["objects"])
        or set(checkpoint["verified_objects"]) != {row["name"] for row in checkpoint_manifest["objects"]}
        or weight_probe["checkpoint_manifest_sha256"] != _sha(PI05_MANIFEST)
        or weight_probe["checkpoint_receipt_sha256"] != _sha(paths["pi05_checkpoint_receipt"])
        or weight_probe["openpi_commit"] != spec["sources"]["openpi_commit"]
        or weight_probe["representative_calibration"]
        or weight_probe["model_execution"]
    ):
        raise ValueError("pi0.5 real-weight evidence differs from the pinned checkpoint")
    observation_manifest = json.loads(PI05_OBSERVATION.read_text())
    if (
        observation["manifest_sha256"] != _sha(PI05_OBSERVATION)
        or observation["dataset_revision"] != observation_manifest["dataset_revision"]
        or set(observation["verified_cameras"]) != {image["camera"] for image in observation_manifest["images"]}
        or not observation["normalization_asset_verified"]
        or vision_probe["observation_manifest_sha256"] != _sha(PI05_OBSERVATION)
        or vision_probe["observation_receipt_sha256"] != _sha(paths["pi05_observation_receipt"])
        or vision_probe["checkpoint_receipt_sha256"] != _sha(paths["pi05_checkpoint_receipt"])
        or vision_probe["openpi_commit"] != spec["sources"]["openpi_commit"]
        or vision_probe["representative_calibration"]
        or vision_probe["model_execution"]
    ):
        raise ValueError("pi0.5 public vision evidence differs from the pinned observation")
    revisions = {row["model_revision"] for row in profiles}
    if not profiles or revisions != {"47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"}:
        raise ValueError("individual profiles do not use the pinned npu_model revision")
    exact = [
        row
        for row in profiles
        if row.get("correctness") == "passed"
        and row.get("checks", {}).get("output") == "exact"
        and row.get("checks", {}).get("inputs_and_guards") == "unchanged"
    ]
    return {
        "schema": "merlin.atlas_full_model_readiness.v1",
        "source_contract_sha256": contract,
        "model2mlir_commit": spec["sources"]["model2mlir_commit"],
        "atlas_commit": gemm["atlas_commit"],
        "report_sha256": {key: _sha(path) for key, path in paths.items()},
        "npu_profile_sha256": [_sha(Path(path)) for path in inputs["npu_profiles"]],
        "observed": {
            name: {
                "call_count": len(reports[f"{name}_observed"]["nodes"]),
                "group_count": len(reports[f"{name}_observed"]["groups"]),
                "frontend_status": reports[f"{name}_frontend"]["status"],
                "frontend_summary": reports[f"{name}_frontend"]["diagnostics"][-1],
                "semantic_status": reports[f"{name}_semantic"]["status"],
                "semantic_reason": reports[f"{name}_semantic"].get("reason"),
            }
            for name in ("gemma_prefill", "gemma_decode", "pi05")
        },
        "full_applications": {
            name: {
                "status": reports[f"{name}_application"]["status"],
                "reason": reports[f"{name}_application"].get("reason"),
                "precision_evidence": reports[f"{name}_application"]["precision_evidence"],
            }
            for name in ("gemma_prefill", "gemma_decode", "pi05")
        },
        "compiler_sweep": {
            "gemm": dict(Counter(row["status"] for row in gemm["cases"])),
            "attention_matrix": dict(Counter(row["status"] for row in attention["matrix_bodies"])),
            "softmax_row": dict(Counter(row["status"] for row in attention["softmax_rows"])),
            "patch_convolution": attention["patch_convolution"]["status"],
        },
        "npu_model": {
            "profile_count": len(profiles),
            "pinned_revision": profiles[0]["model_revision"] if profiles else None,
            "bit_exact_profiles": len(exact),
            "cycle_scope": "individual_model_cycles_not_RTL_or_full_model_latency",
        },
        "pi05_real_weight_probe": {
            "projection": weight_probe["projection"],
            "weight_shape": weight_probe["source_weight_shape"],
            "activation": weight_probe["activation"],
            "weight_saturation_candidates": weight_probe["weight_quantization"]["saturation_candidates"],
            "weight_flushed_nonzero": weight_probe["weight_quantization"]["flushed_nonzero"],
            "format_only_output_error": weight_probe["format_only_output_error"],
            "representative_calibration": False,
        },
        "pi05_public_vision_probe": {
            "dataset_revision": vision_probe["dataset_revision"],
            "row_index": vision_probe["row_index"],
            "camera": vision_probe["camera"],
            "weight_shape": vision_probe["source_weight_shape"],
            "image_saturation_candidates": vision_probe["image_quantization"]["saturation_candidates"],
            "weight_saturation_candidates": vision_probe["weight_quantization"]["saturation_candidates"],
            "weight_flushed_nonzero": vision_probe["weight_quantization"]["flushed_nonzero"],
            "bf16_input_output_error": vision_probe["bf16_input_output_error"],
            "format_only_output_error": vision_probe["format_only_output_error"],
            "representative_calibration": False,
        },
        "calibration": {
            "gemma_checkpoint": "google/gemma-2-2b-it is gated; authenticated weights were not supplied",
            "pi05_checkpoint": "20 public Orbax objects verified; action_in_proj restored for an isolated weight probe",
            "activation_inputs": "one public ALOHA camera/state row; no representative calibration set",
            "scale_contract": "two pi0.5 real-weight E4M3/E8M0 probes; no calibrated model scales",
        },
        "ranked_blockers": [
            "Obtain authenticated Gemma weights and representative Gemma and robot input sets, then pin Atlas "
            "FP8 E4M3/E8M0/BF16 layer calibration and saturation/error receipts",
            "Select a numerically justified route for Gemma's source-f32 attention softcap tanh; "
            "both full application attempts refuse there",
            "Capture pi0.5 on a proved CPU device or otherwise qualify floating cumsum ordering; "
            "its Meta graph retains one opaque call",
            "Add full attention and exact pi0.5 patch-convolution compiler routes; matrix/softmax bodies "
            "alone do not cover the fused operators",
            "Bind generated applications to real parameter archives, host dispatch, ELF/QEMU replay and "
            "board support; no new full model execution evidence exists",
        ],
        "model_execution": False,
        "full_application_emitted": False,
    }


def render(report: dict) -> str:
    lines = [
        "# Atlas full-model readiness checkpoint",
        "",
        f"Source contract: `{report['source_contract_sha256']}`. "
        f"model2MLIR: `{report['model2mlir_commit']}`. Atlas: `{report['atlas_commit']}`.",
        "",
        "| Graph | Observed calls | FX groups | Frontend | Semantic source |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for name, row in report["observed"].items():
        lines.append(
            f"| {name} | {row['call_count']} | {row['group_count']} | "
            f"{row['frontend_summary']} | {row['semantic_status']} |"
        )
    lines.extend(["", "## Compiler evidence", ""])
    for family, statuses in report["compiler_sweep"].items():
        lines.append(f"- {family}: `{statuses}`")
    lines.append(
        f"- Pinned npu_model: {report['npu_model']['bit_exact_profiles']} bit-exact individual profiles "
        f"of {report['npu_model']['profile_count']}; cycles are model cycles."
    )
    weight = report["pi05_real_weight_probe"]
    lines.extend(
        [
            "",
            "## Real-weight format probe",
            "",
            f"- pi0.5 `{weight['projection']}` {weight['weight_shape']}: "
            f"{weight['weight_saturation_candidates']} weight saturation candidates, "
            f"{weight['weight_flushed_nonzero']} nonzero weights flushed; "
            f"format-only output mean absolute error "
            f"{weight['format_only_output_error']['mean_abs']:.6g}.",
            f"- Activation: {weight['activation']}. This is not representative-input calibration.",
        ]
    )
    vision = report["pi05_public_vision_probe"]
    lines.extend(
        [
            f"- pi0.5 patch embedding {vision['weight_shape']} on public {vision['camera']} row "
            f"{vision['row_index']}: {vision['weight_saturation_candidates']} weight saturation "
            f"candidates, {vision['weight_flushed_nonzero']} nonzero weights flushed; "
            f"format-only output mean absolute error {vision['format_only_output_error']['mean_abs']:.6g}.",
            "- This one public image is a source-input sample, not a representative calibration set "
            "or a compiled Atlas convolution.",
        ]
    )
    lines.extend(["", "## Full applications", ""])
    for name, row in report["full_applications"].items():
        lines.append(f"- {name}: `{row['status']}` — {row['reason']}")
    lines.extend(["", "## Remaining blockers, in order", ""])
    lines.extend(f"{index}. {item}" for index, item in enumerate(report["ranked_blockers"], 1))
    lines.extend(["", "No full-model execution or application artifact is claimed.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    markdown = args.out.with_suffix(".md")
    if args.out.exists() or markdown.exists():
        parser.error("fresh report paths required")
    report = build(json.loads(args.inputs.read_text()), json.loads(SPEC.read_text()))
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown.write_text(render(report))
    print(f"wrote {args.out} and {markdown}")


if __name__ == "__main__":
    main()
