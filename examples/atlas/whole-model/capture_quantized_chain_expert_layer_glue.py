#!/usr/bin/env python3
"""Capture the layer-0 glue between the attention and MLP halves.

``--layer expert`` uses the action expert in the first flow step; ``--layer
lm`` uses SmolLM2 (VLM text) layer 0 in a re-run of only the prefix program.
The same pinned 302-site TorchAO run as the attention and MLP fixtures
records post_attention_layernorm (input, weight, epsilon and FP32 output) and
the layer-0 output after the MLP residual add, observed as the input of layer
1's input_layernorm. Every tensor is cross-checked against the committed
attention-half and MLP fixtures, so the three fixtures form one provenance
chain. The capture is source evidence only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import bf16_words
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization

LAYERS = {
    "expert": {
        "layer": "vlm_with_expert.lm_expert.layers",
        "rows": 50,
        "hidden": 720,
        "program": 1,
        "kind": "expert",
        "schema": "smolvla.atlas_quantized_chain_expert_layer_glue_fixture.v1",
        "evidence": "first_flow_expert_layer0_post_attention_norm_and_mlp_residual_not_atlas_execution",
        "invocation": {"flow_step": 0},
    },
    "lm": {
        "layer": "vlm_with_expert.vlm.model.text_model.layers",
        "rows": 113,
        "hidden": 960,
        "program": 0,
        "kind": "lm",
        "schema": "smolvla.atlas_quantized_chain_lm_layer_glue_fixture.v1",
        "evidence": "prefix_vlm_text_layer0_post_attention_norm_and_mlp_residual_not_atlas_execution",
        "invocation": {"source_program": "prefix_encode"},
    },
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load(path: Path, receipt_path: Path, schema: str) -> tuple[dict, dict[str, np.ndarray]]:
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema") != schema or sha(path.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError(f"fixture {path} differs from its receipt")
    with np.load(path, allow_pickle=False) as source:
        return receipt, {name: source[name].copy() for name in source.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "attention-fixture", "attention-receipt", "mlp-fixture", "mlp-receipt", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", choices=sorted(LAYERS), default="expert")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    spec = LAYERS[args.layer]
    layers, rows, hidden = spec["layer"], spec["rows"], spec["hidden"]
    if args.out_dir.exists():
        parser.error("capture output directory must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan = json.loads(args.plan.read_text())
    attention_receipt, attention = load(
        args.attention_fixture,
        args.attention_receipt,
        f"smolvla.atlas_quantized_chain_{spec['kind']}_attention_fixture.v1",
    )
    mlp_receipt, mlp = load(
        args.mlp_fixture, args.mlp_receipt, f"smolvla.atlas_quantized_chain_{spec['kind']}_mlp_fixture.v1"
    )
    if not (
        plan["quantization_id"] == attention_receipt["quantization_id"] == mlp_receipt["quantization_id"]
        and attention_receipt["prefix_cache_sha256"] == mlp_receipt["prefix_cache_sha256"]
    ):
        raise ValueError("attention and MLP fixtures are not one provenance chain")
    torch.manual_seed(int(plan["source"]["seed"]))
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    if [sha(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()) for v in capture.inputs] != [
        row["sha256"] for row in plan["source"]["input_tensors"]
    ]:
        raise ValueError("quantized-chain source inputs differ")
    capture.model = apply_quantization(
        capture.model,
        QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={
                "scale_codes_by_module": plan["selected_scale_codes"],
                "unselected_modules": plan["unselected_linear_sites"],
            },
        ),
    )
    modules = dict(capture.model.named_modules())
    post_norm = modules[f"{layers}.0.post_attention_layernorm"]
    program = capture.external_runtime_session().programs[spec["program"]]
    observed: dict[str, list[torch.Tensor]] = {"post_in": [], "post_out": [], "mlp_out": [], "layer_out": []}
    handles = [
        post_norm.register_forward_pre_hook(lambda _m, inputs: observed["post_in"].append(inputs[0].detach().clone())),
        post_norm.register_forward_hook(lambda _m, _i, output: observed["post_out"].append(output.detach().clone())),
        modules[f"{layers}.0.mlp"].register_forward_hook(
            lambda _m, _i, output: observed["mlp_out"].append(output.detach().clone())
        ),
        modules[f"{layers}.1.input_layernorm"].register_forward_pre_hook(
            lambda _m, inputs: observed["layer_out"].append(inputs[0].detach().clone())
        ),
    ]
    try:
        with torch.inference_mode():
            program.module(*program.inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != 1 or tuple(values[0].shape) != (1, rows, hidden) for values in observed.values()):
        raise ValueError(f"{args.layer} layer-0 glue call count or shape changed")
    post_in, post_out, mlp_out, layer_out = (observed[name][0].reshape(rows, hidden).float() for name in observed)
    eps = float(post_norm.variance_epsilon)
    weight = post_norm.weight.detach().float()
    if not torch.equal(weight * (post_in * torch.rsqrt(post_in.pow(2).mean(-1, keepdim=True) + eps)), post_out):
        raise ValueError("post_attention_layernorm expression differs from the source module")
    if not torch.equal(post_in + mlp_out, layer_out):
        raise ValueError("layer output is not the attention-half output plus the MLP output")
    if not np.array_equal(post_in.numpy(), attention["attention_half_output_fp32"]):
        raise ValueError("post-norm input differs from the attention-half fixture output")
    if not np.array_equal(bf16_words(post_out.numpy()), mlp["activation_bf16_words"]):
        raise ValueError("post-norm output differs from the MLP fixture activation")
    if not np.array_equal(mlp_out.numpy(), mlp["down_output_fp32"]):
        raise ValueError("MLP output differs from the MLP fixture down output")
    arrays = {
        "post_attention_norm_input_fp32": post_in.numpy().copy(),
        "post_attention_norm_weight_fp32": weight.numpy().copy(),
        "post_attention_norm_output_fp32": post_out.numpy().copy(),
        "post_attention_norm_output_bf16_words": bf16_words(post_out.numpy()),
        "mlp_output_fp32": mlp_out.numpy().copy(),
        "layer_output_fp32": layer_out.numpy().copy(),
    }
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "glue.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": spec["schema"],
        "evidence": spec["evidence"],
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_modules": {
            "post_attention_layernorm": f"{layers}.0.post_attention_layernorm",
            "mlp_residual_observed_at": f"{layers}.1.input_layernorm (forward pre-hook input)",
        },
        **spec["invocation"],
        "rms_norm_eps": eps,
        "attention_fixture_sha256": attention_receipt["fixture_sha256"],
        "mlp_fixture_sha256": mlp_receipt["fixture_sha256"],
        "cross_checks": {
            "post_norm_input_equals_attention_half_output": True,
            "post_norm_output_bf16_equals_mlp_activation": True,
            "mlp_output_equals_mlp_fixture_down_output": True,
            "layer_output_equals_fp32_post_norm_input_plus_mlp_output": True,
        },
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
            for name, value in arrays.items()
        },
        "fixture_sha256": sha(fixture.read_bytes()),
        "atlas_execution_verified": False,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"fixture_sha256": receipt["fixture_sha256"], "weight_all_ones": bool((weight == 1).all())}))


if __name__ == "__main__":
    main()
