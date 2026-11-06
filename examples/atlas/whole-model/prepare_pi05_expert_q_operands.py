#!/usr/bin/env python3
"""Prepare real-weight π₀.₅ expert Q operands for one compiled Atlas GEMM.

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


def _load(fixture: Path, record: dict) -> bytes:
    payload = (fixture / record["filename"]).read_bytes()
    if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"source fixture input changed: {record['filename']}")
    return payload


def prepare(args: argparse.Namespace) -> dict:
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
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    records = fixture["inputs"]
    expected_names = {
        0: "input_layernorm.dense.weight",
        1: "input_layernorm.dense.bias",
        2: "self_attn.q_proj.weight",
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

    norm = GemmaRMSNorm(1024, eps=1e-6, cond_dim=1024).eval()
    norm.load_state_dict({"dense.weight": tensor(0), "dense.bias": tensor(1)}, strict=True)
    activation = norm(tensor(12), tensor(17))[0].reshape(50, 1024)
    activation_hash = hashlib.sha256(activation.numpy().tobytes()).hexdigest()
    q_record = source["format_ablation"]["self_attn.q_proj"]
    if activation_hash != q_record["activation_sha256"]:
        raise ValueError("reconstructed Q activation differs from source layer")
    weight = tensor(2)
    baseline = next(row for row in q_record["rows"] if row["axis"] == "baseline")
    a_code = baseline["activation"]["e8m0_code"]
    w_code = baseline["weight"]["e8m0_code"]
    a_fp8 = RtlNumerics.to_fp8(activation.to(torch.bfloat16), a_code)
    w_fp8 = RtlNumerics.to_fp8(weight.to(torch.bfloat16), w_code)
    restored_a = RtlNumerics.from_fp8(a_fp8, a_code).float()
    restored_w = RtlNumerics.from_fp8(w_fp8, w_code).float()
    source_output = torch.nn.functional.linear(activation, weight)
    format_output = torch.nn.functional.linear(restored_a, restored_w)
    difference = format_output - source_output
    rms = float(difference.square().mean().sqrt())
    if abs(rms - baseline["output_error"]["rms"]) > 1e-6:
        raise ValueError("format-only Q error differs from source report")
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
        "scope": "pi05_expert_layer_0_q_projection_real_checkpoint_weight_seeded_source_activation",
        "source_fixture_sha256": _sha(fixture_path),
        "source_report_sha256": _sha(args.source_report),
        "npu_model_revision": source["npu_model_revision"],
        "matrix_shape": [50, 2048, 1024],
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
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", required=True, type=Path)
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
