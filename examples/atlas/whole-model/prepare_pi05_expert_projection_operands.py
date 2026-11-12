#!/usr/bin/env python3
"""Prepare real-weight π₀.₅ expert projection operands for compiled Atlas GEMMs.

The activation comes from the pinned PyTorch source layer with seeded synthetic
hidden state and condition. The weight comes from the public Orbax checkpoint.
The outputs are source F32 and format-only references, not device results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from probe_pi05_weight_quant import NPU_SHA256, _sha

APPLICATION_CONTRACTION_IDS = {
    "q": "op80r0",
    "k": "op93r0",
    "v": "op106r0",
    "o": "op237r0",
    "gate": "op290r0",
    "up": "op301r0",
    "down": "op312r0",
}


def _load(fixture: Path, record: dict) -> bytes:
    payload = (fixture / record["filename"]).read_bytes()
    if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"source fixture input changed: {record['filename']}")
    return payload


def prepare(args: argparse.Namespace) -> dict:
    projection_name, weight_index, width, reduction = {
        "q": ("self_attn.q_proj", 2, 2048, 1024),
        "k": ("self_attn.k_proj", 3, 256, 1024),
        "v": ("self_attn.v_proj", 4, 256, 1024),
        "o": ("self_attn.o_proj", 5, 1024, 2048),
        "gate": ("mlp.gate_proj", 8, 4096, 1024),
        "up": ("mlp.up_proj", 9, 4096, 1024),
        "down": ("mlp.down_proj", 10, 1024, 4096),
    }[args.projection]
    source = json.loads(args.source_report.read_text())
    fixture_path = args.source_fixture / "manifest.json"
    fixture = json.loads(fixture_path.read_text())
    if (
        fixture["schema"] != "merlin.atlas_pi05_expert_application_input_fixture.v1"
        or _sha(fixture_path) != source["application_input_fixture"]["manifest_sha256"]
        or source["npu_model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
    ):
        raise ValueError("source report or input fixture differs")
    for relative, expected in NPU_SHA256.items():
        if _sha(args.npu_model_source / relative) != expected:
            raise ValueError(f"npu_model source differs: {relative}")
    sys.path.insert(0, str(args.openpi_source / "src"))
    sys.path.insert(0, str(args.npu_model_source))
    from npu_model.configs.numerics import RtlNumerics

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    records = fixture["inputs"]
    expected_names = {
        0: "input_layernorm.dense.weight",
        1: "input_layernorm.dense.bias",
        weight_index: f"{projection_name}.weight",
        12: "hidden",
        17: "condition",
    }
    for index, name in expected_names.items():
        if records[index]["source_name"] != name:
            raise ValueError(f"source fixture arg{index} differs")

    def tensor(index: int) -> torch.Tensor:
        record = records[index]
        dtype = "<f4" if record["dtype"] == "f32" else "<i8"
        value = np.frombuffer(_load(args.source_fixture, record), dtype=dtype).copy().reshape(record["shape"])
        return torch.from_numpy(value)

    projection_fixture_sha = None
    if args.projection_fixture is not None:
        staged_manifest_path = args.projection_fixture / "manifest.json"
        staged = json.loads(staged_manifest_path.read_text())
        if (
            staged["schema"] != "merlin.atlas_pi05_expert_projection_source_fixture.v1"
            or staged["source_report_sha256"] != _sha(args.source_report)
            or staged["application_input_fixture_sha256"] != _sha(fixture_path)
        ):
            raise ValueError("source projection fixture differs")
        files = staged["rows"][projection_name]

        def staged_tensor(kind: str, shape: list[int]) -> torch.Tensor:
            record = files[kind]
            payload = (args.projection_fixture / record["filename"]).read_bytes()
            if (
                record["shape"] != shape
                or len(payload) != record["bytes"]
                or hashlib.sha256(payload).hexdigest() != record["sha256"]
            ):
                raise ValueError(f"source projection {kind} differs")
            return torch.from_numpy(np.frombuffer(payload, dtype="<f4").copy().reshape(shape))

        activation = staged_tensor("activation", [50, reduction])
        staged_output = staged_tensor("source-output", [50, width])
        projection_fixture_sha = _sha(staged_manifest_path)
    elif args.projection in ("q", "k", "v"):
        from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

        norm = GemmaRMSNorm(1024, eps=1e-6, cond_dim=1024).eval()
        norm.load_state_dict({"dense.weight": tensor(0), "dense.bias": tensor(1)}, strict=True)
        activation = norm(tensor(12), tensor(17))[0].reshape(50, 1024)
        staged_output = None
    else:
        raise ValueError("O and MLP projections require a source projection fixture")
    activation_hash = hashlib.sha256(activation.numpy().tobytes()).hexdigest()
    projection_record = source["format_ablation"][projection_name]
    if activation_hash != projection_record["activation_sha256"]:
        raise ValueError("reconstructed projection activation differs from source layer")
    weight = tensor(weight_index)
    if list(weight.shape) != [width, reduction]:
        raise ValueError("checkpoint projection weight shape differs")
    if hashlib.sha256(weight.numpy().tobytes()).hexdigest() != source["weight_sha256"][f"{projection_name}.weight"]:
        raise ValueError("checkpoint projection weight differs from source report")
    baseline = next(row for row in projection_record["rows"] if row["axis"] == "baseline")
    a_code = baseline["activation"]["e8m0_code"]
    w_code = baseline["weight"]["e8m0_code"]
    selection_sha = None
    selection_node = None
    if args.scale_selection is not None:
        if args.linalg is None:
            raise ValueError("selected E8M0 scales require the source Linalg artifact")
        selected_raw = args.scale_selection.read_bytes()
        selected = json.loads(selected_raw)
        selection_node = APPLICATION_CONTRACTION_IDS[args.projection]
        if (
            selected.get("schema") != "merlin.atlas_e8m0_application_selection.v1"
            or selected.get("scope") != "pi05_one_expert_layer_diagnostic"
            or selected.get("source_sha256") != _sha(args.linalg)
            or selection_node not in selected.get("scale_codes_by_node", {})
        ):
            raise ValueError("selected E8M0 scales do not bind this source contraction")
        a_code, w_code = selected["scale_codes_by_node"][selection_node]
        if any(type(code) is not int or not 95 <= code <= 159 for code in (a_code, w_code)):
            raise ValueError("selected E8M0 code pair is invalid")
        selection_sha = hashlib.sha256(selected_raw).hexdigest()
    a_fp8 = RtlNumerics.to_fp8(activation.to(torch.bfloat16), a_code)
    w_fp8 = RtlNumerics.to_fp8(weight.to(torch.bfloat16), w_code)
    if selection_sha is not None:
        for role, packed in (("activation", a_fp8), ("weight", w_fp8)):
            codes = packed.view(torch.uint8)
            finite_normal = (codes == 0) | ((codes >= 8) & (codes <= 119)) | ((codes >= 136) & (codes <= 247))
            if not bool(finite_normal.all()):
                raise ValueError(f"selected {role} FP8 bytes exceed the compiler's finite-normal domain")
    restored_a = RtlNumerics.from_fp8(a_fp8, a_code).float()
    restored_w = RtlNumerics.from_fp8(w_fp8, w_code).float()
    source_output = torch.nn.functional.linear(activation, weight)
    if staged_output is not None and not torch.equal(source_output, staged_output):
        raise ValueError("recomputed projection output differs from source capture")
    format_output = torch.nn.functional.linear(restored_a, restored_w)
    difference = format_output - source_output
    rms = float(difference.square().mean().sqrt())
    if selection_sha is None and abs(rms - baseline["output_error"]["rms"]) > 1e-6:
        raise ValueError("format-only projection error differs from source report")
    payloads = {
        "activation-e4m3.bin": a_fp8.view(torch.uint8).numpy().tobytes(),
        "weight-e4m3.bin": w_fp8.view(torch.uint8).numpy().tobytes(),
        "source-output-f32.bin": source_output.numpy().tobytes(),
        "format-output-f32.bin": format_output.numpy().tobytes(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, payload in payloads.items():
        (args.out_dir / name).write_bytes(payload)
    manifest = {
        "schema": "merlin.atlas_real_projection_operands.v1",
        "scope": f"pi05_expert_layer_0_{args.projection}_projection_real_checkpoint_weight_seeded_source_activation",
        "source_fixture_sha256": _sha(fixture_path),
        "source_report_sha256": _sha(args.source_report),
        "npu_model_revision": source["npu_model_revision"],
        "matrix_shape": [50, width, reduction],
        "activation_e8m0_code": a_code,
        "weight_e8m0_code": w_code,
        "source_activation_sha256": activation_hash,
        "source_output_rms": float(source_output.square().mean().sqrt()),
        "format_error_rms": rms,
        "files": {
            name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in sorted(payloads.items())
        },
        "atlas_execution": False,
        "source_layer_equivalence_qualified": False,
    }
    if selection_sha is not None:
        manifest["scale_selection_sha256"] = selection_sha
        manifest["scale_selection_node_id"] = selection_node
        manifest["scale_selection_qualification"] = "format_only; model_quality_unmeasured"
    if projection_fixture_sha is not None:
        manifest["projection_fixture_sha256"] = projection_fixture_sha
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", required=True, type=Path)
    parser.add_argument("--projection", choices=("q", "k", "v", "o", "gate", "up", "down"), default="q")
    parser.add_argument("--projection-fixture", type=Path)
    parser.add_argument("--scale-selection", type=Path)
    parser.add_argument("--linalg", type=Path)
    parser.add_argument("--source-fixture", required=True, type=Path)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--npu-model-source", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("fresh output directory required")
    report = prepare(args)
    print(json.dumps({"matrix_shape": report["matrix_shape"], "format_error_rms": report["format_error_rms"]}))


if __name__ == "__main__":
    main()
