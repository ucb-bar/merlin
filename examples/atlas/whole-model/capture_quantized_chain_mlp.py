#!/usr/bin/env python3
"""Capture all expert layer-0 MLP operands after the pinned TorchAO chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import bf16_words, independent_pack
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization

PREFIX = "vlm_with_expert.lm_expert.layers.0.mlp"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gate-fixture", type=Path, required=True)
    parser.add_argument("--gate-receipt", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("capture output directory must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan = json.loads(args.plan.read_text())
    gate_receipt = json.loads(args.gate_receipt.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["selected_linear_count"] != 302
        or gate_receipt["schema"] != "smolvla.atlas_quantized_chain_gate_fixture.v1"
        or gate_receipt["quantization_id"] != plan["quantization_id"]
        or sha(args.gate_fixture.read_bytes()) != gate_receipt["fixture_sha256"]
    ):
        raise ValueError("pinned quantized-chain plan or gate fixture differs")
    codes = {kind: plan["selected_scale_codes"][f"{PREFIX}.{kind}_proj"] for kind in ("gate", "up", "down")}
    if any(pair != [121, 115] for pair in codes.values()):
        raise ValueError("expert MLP gate/up/down E8M0 policy differs")
    torch.manual_seed(int(plan["source"]["seed"]))
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    actual_input_hashes = [
        sha(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()) for value in capture.inputs
    ]
    if actual_input_hashes != [row["sha256"] for row in plan["source"]["input_tensors"]]:
        raise ValueError("quantized-chain source inputs differ")
    quant = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={
            "scale_codes_by_module": plan["selected_scale_codes"],
            "unselected_modules": plan["unselected_linear_sites"],
        },
    )
    capture.model = apply_quantization(capture.model, quant)
    modules = dict(capture.model.named_modules())
    linear = {kind: modules[f"{PREFIX}.{kind}_proj"] for kind in ("gate", "up", "down")}
    if any(not isinstance(module, AtlasE8M0Linear) for module in linear.values()):
        raise TypeError("the fully transformed model omitted an expert MLP projection")
    observed: dict[str, list[torch.Tensor]] = {name: [] for name in ("activation", "gate", "up", "product", "down")}
    handles = [
        linear["gate"].register_forward_pre_hook(
            lambda _module, inputs: observed["activation"].append(inputs[0].detach().cpu().clone())
        ),
        linear["gate"].register_forward_hook(
            lambda _module, _inputs, output: observed["gate"].append(output.detach().cpu().clone())
        ),
        linear["up"].register_forward_hook(
            lambda _module, _inputs, output: observed["up"].append(output.detach().cpu().clone())
        ),
        linear["down"].register_forward_pre_hook(
            lambda _module, inputs: observed["product"].append(inputs[0].detach().cpu().clone())
        ),
        linear["down"].register_forward_hook(
            lambda _module, _inputs, output: observed["down"].append(output.detach().cpu().clone())
        ),
    ]
    try:
        with torch.inference_mode():
            flow = capture.external_runtime_session().programs[1]
            flow.module(*flow.inputs)
    finally:
        for handle in handles:
            handle.remove()
    shapes = {
        "activation": (1, 50, 720),
        "gate": (1, 50, 2048),
        "up": (1, 50, 2048),
        "product": (1, 50, 2048),
        "down": (1, 50, 720),
    }
    if any(len(observed[name]) != 1 or tuple(observed[name][0].shape) != shape for name, shape in shapes.items()):
        raise ValueError("quantized-chain first-flow MLP shape or call count changed")
    arrays = {
        "activation_bf16_words": bf16_words(observed["activation"][0].reshape(50, 720).float().numpy()),
        "activation_fp8": atlas_fp8pack_tensor(observed["activation"][0].reshape(50, 720).float(), 121)
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .copy(),
    }
    for kind in ("gate", "up", "down"):
        arrays[f"{kind}_weight_fp8"] = linear[kind].weight_fp8.contiguous().view(torch.uint8).cpu().numpy().copy()
        arrays[f"{kind}_output_fp32"] = observed[kind][0].reshape(shapes[kind][1:]).float().numpy().copy()
    arrays["product_fp32"] = observed["product"][0].reshape(50, 2048).float().numpy().copy()
    arrays["down_input_fp8"] = (
        atlas_fp8pack_tensor(observed["product"][0].reshape(50, 2048).float(), 121)
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .copy()
    )
    with np.load(args.gate_fixture, allow_pickle=False) as gate:
        for name, full in (
            ("activation_bf16_words", arrays["activation_bf16_words"]),
            ("activation_fp8", arrays["activation_fp8"]),
        ):
            if not np.array_equal(full, gate[name]):
                raise ValueError(f"MLP {name} differs from pinned true-chain gate fixture")
        if not np.array_equal(arrays["gate_weight_fp8"][:128], gate["weight_fp8"]):
            raise ValueError("MLP gate packed weights differ from pinned first N128")
        if not np.array_equal(arrays["gate_output_fp32"][:, :128], gate["quantized_gate_output_fp32"]):
            raise ValueError("MLP gate TorchAO output differs from pinned first N128")
    if not np.array_equal(
        arrays["activation_fp8"], independent_pack(observed["activation"][0].reshape(50, 720).float().numpy(), 121)
    ):
        raise ValueError("MLP activation TorchAO pack differs from independent code")
    prefix_cache = flow.inputs[1].detach().contiguous().cpu().numpy()
    captured_inputs = args.captured_session / "stages/flow_denoise/inputs.npz"
    with np.load(captured_inputs, allow_pickle=False) as exported:
        if not np.array_equal(prefix_cache, exported["in1"]):
            raise ValueError("MLP prefix cache differs from captured quantized flow input")
    if any(not np.isfinite(value).all() for name, value in arrays.items() if name.endswith("_fp32")):
        raise ValueError("MLP source reference contains nonfinite value")
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "mlp.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1",
        "evidence": "first_flow_expert_layer0_mlp_after_302_torchao_linear_transforms_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_modules": {kind: f"{PREFIX}.{kind}_proj" for kind in ("gate", "up", "down")},
        "scale_codes": codes,
        "flow_step": 0,
        "source_gate_fixture_sha256": gate_receipt["fixture_sha256"],
        "source_gate_receipt_sha256": sha(args.gate_receipt.read_bytes()),
        "prefix_cache_sha256": sha(prefix_cache.tobytes()),
        "captured_flow_inputs_sha256": sha(captured_inputs.read_bytes()),
        "source_shapes": {name: list(shape) for name, shape in shapes.items()},
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": sha(np.ascontiguousarray(value).tobytes()),
            }
            for name, value in arrays.items()
        },
        "fixture_sha256": sha(fixture.read_bytes()),
        "atlas_execution_verified": False,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"fixture_sha256": receipt["fixture_sha256"], "array_count": len(arrays)}))


if __name__ == "__main__":
    main()
