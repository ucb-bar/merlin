#!/usr/bin/env python3
"""Capture SmolLM2 (VLM text) decoder layer-0 MLP operands after the pinned TorchAO chain.

The VLM text layers run only in the prefix program. The capture first builds
the exact three-program session (which evaluates the prefix once to seed the
flow inputs), then hooks the layer-0 MLP projections and re-runs only the
prefix program, so exactly one call per projection is observed. The prefix
inputs and the produced prefix KV cache must equal the captured quantized
session's bytes.
"""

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

PREFIX = "vlm_with_expert.vlm.model.text_model.layers.0.mlp"
HIDDEN = 960
INTERMEDIATE = 2560


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("capture output directory must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan_raw = args.plan.read_bytes()
    plan = json.loads(plan_raw)
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["selected_linear_count"] != 302
    ):
        raise ValueError("pinned quantized-chain plan differs")
    codes = {kind: list(plan["selected_scale_codes"][f"{PREFIX}.{kind}_proj"]) for kind in ("gate", "up", "down")}
    if codes["gate"][0] != codes["up"][0]:
        raise ValueError("gate/up activation codes differ; one shared FP8 activation pack is not source-exact")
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
        raise TypeError("the fully transformed model omitted a VLM text MLP projection")
    if any([module.activation_code, module.weight_code] != codes[kind] for kind, module in linear.items()):
        raise ValueError("transformed projection codes differ from the plan")
    session = capture.external_runtime_session()
    prefix = session.programs[0]
    if prefix.name != "prefix_encode" or len(prefix.inputs) != 5:
        raise ValueError("session program 0 is not the five-input prefix encoder")
    observed: dict[str, list[torch.Tensor]] = {name: [] for name in ("activation", "gate", "up", "product", "down")}
    handles = [
        linear["gate"].register_forward_pre_hook(
            lambda _module, inputs: observed["activation"].append(inputs[0].detach().cpu().clone())
        ),
        linear["up"].register_forward_pre_hook(
            lambda _module, inputs: observed.setdefault("up_input", []).append(inputs[0].detach().cpu().clone())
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
            prefix_outputs = prefix.module(*prefix.inputs)
    finally:
        for handle in handles:
            handle.remove()
    rows = int(observed["activation"][0].shape[1]) if observed["activation"] else 0
    shapes = {
        "activation": (1, rows, HIDDEN),
        "gate": (1, rows, INTERMEDIATE),
        "up": (1, rows, INTERMEDIATE),
        "product": (1, rows, INTERMEDIATE),
        "down": (1, rows, HIDDEN),
    }
    if any(len(observed[name]) != 1 or tuple(observed[name][0].shape) != shape for name, shape in shapes.items()):
        raise ValueError("quantized-chain prefix VLM text MLP shape or call count changed")
    if not torch.equal(observed["up_input"][0], observed["activation"][0]):
        raise ValueError("gate and up source activations differ")
    prefix_masks = prefix_outputs[0].detach().contiguous().cpu().numpy()
    prefix_cache = prefix_outputs[1].detach().contiguous().cpu().numpy()
    if rows != prefix_masks.shape[1] or rows != prefix_cache.shape[3]:
        raise ValueError("MLP rows differ from the prefix token count")
    session_dir = args.captured_session / "stages"
    with np.load(session_dir / "prefix_encode/inputs.npz", allow_pickle=False) as exported:
        for index, value in enumerate(prefix.inputs):
            if not np.array_equal(value.detach().cpu().numpy(), exported[f"in{index}"]):
                raise ValueError(f"prefix input {index} differs from captured quantized session")
    with np.load(session_dir / "flow_denoise/inputs.npz", allow_pickle=False) as exported:
        if not np.array_equal(prefix_masks, exported["in0"]) or not np.array_equal(prefix_cache, exported["in1"]):
            raise ValueError("re-run prefix outputs differ from captured quantized flow inputs")
    activation = observed["activation"][0].reshape(rows, HIDDEN).float()
    arrays = {
        "activation_bf16_words": bf16_words(activation.numpy()),
        "activation_fp8": atlas_fp8pack_tensor(activation, codes["gate"][0])
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .copy(),
    }
    if not np.array_equal(arrays["activation_fp8"], independent_pack(activation.numpy(), codes["gate"][0])):
        raise ValueError("MLP activation TorchAO pack differs from independent code")
    for kind in ("gate", "up", "down"):
        arrays[f"{kind}_weight_fp8"] = linear[kind].weight_fp8.contiguous().view(torch.uint8).cpu().numpy().copy()
        arrays[f"{kind}_output_fp32"] = observed[kind][0].reshape(shapes[kind][1:]).float().numpy().copy()
    product = observed["product"][0].reshape(rows, INTERMEDIATE).float()
    arrays["product_fp32"] = product.numpy().copy()
    arrays["down_input_fp8"] = (
        atlas_fp8pack_tensor(product, codes["down"][0]).contiguous().view(torch.uint8).numpy().copy()
    )
    if any(not np.isfinite(value).all() for name, value in arrays.items() if name.endswith("_fp32")):
        raise ValueError("MLP source reference contains nonfinite value")
    weight_shapes = {"gate": (INTERMEDIATE, HIDDEN), "up": (INTERMEDIATE, HIDDEN), "down": (HIDDEN, INTERMEDIATE)}
    if any(arrays[f"{kind}_weight_fp8"].shape != shape for kind, shape in weight_shapes.items()):
        raise ValueError("VLM text MLP weight geometry differs")
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "mlp.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_lm_mlp_fixture.v1",
        "evidence": "prefix_vlm_text_layer0_mlp_after_302_torchao_linear_transforms_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "plan_sha256": sha(plan_raw),
        "source_modules": {kind: f"{PREFIX}.{kind}_proj" for kind in ("gate", "up", "down")},
        "scale_codes": codes,
        "scale_code_order": ["activation", "weight"],
        "source_program": "prefix_encode",
        "prefix_rows": rows,
        "input_tensor_sha256": actual_input_hashes,
        "prefix_pad_masks_sha256": sha(prefix_masks.tobytes()),
        "prefix_cache_sha256": sha(prefix_cache.tobytes()),
        "captured_prefix_inputs_sha256": sha((session_dir / "prefix_encode/inputs.npz").read_bytes()),
        "captured_flow_inputs_sha256": sha((session_dir / "flow_denoise/inputs.npz").read_bytes()),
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
    print(json.dumps({"fixture_sha256": receipt["fixture_sha256"], "rows": rows, "codes": codes}))


if __name__ == "__main__":
    main()
