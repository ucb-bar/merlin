#!/usr/bin/env python3
"""Capture expert layer-0 attention-half operands after the pinned TorchAO chain.

The fully transformed (302 AtlasE8M0Linear sites) pretrained SmolVLA runs one
first-flow-step denoise call of the exported e2e session. Hooks on expert
layer 0 record the pre-norm residual input, the input RMSNorm output, packed
FP8 q/k/v/o weights, the exact prefix K/V cache rows the layer attends to,
RoPE positions and tables, the attention mask, and every TorchAO reference
(q/k/v projections, RoPE'd q/k, probabilities, attention output, o_proj and
the residual sum consumed by post_attention_layernorm). The capture is source
evidence only; it does not execute Atlas.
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

PREFIX = "vlm_with_expert.lm_expert.layers.0"
QUERIES, PREFIX_KEYS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 50, 113, 720, 15, 5, 64


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlp-fixture", type=Path, required=True)
    parser.add_argument("--mlp-receipt", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("capture output directory must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan = json.loads(args.plan.read_text())
    mlp_receipt = json.loads(args.mlp_receipt.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["selected_linear_count"] != 302
        or mlp_receipt["schema"] != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or mlp_receipt["quantization_id"] != plan["quantization_id"]
        or sha(args.mlp_fixture.read_bytes()) != mlp_receipt["fixture_sha256"]
    ):
        raise ValueError("pinned quantized-chain plan or MLP fixture differs")
    kinds = ("q", "k", "v", "o")
    codes = {kind: plan["selected_scale_codes"][f"{PREFIX}.self_attn.{kind}_proj"] for kind in kinds}
    if codes != {"q": [121, 115], "k": [121, 115], "v": [121, 115], "o": [120, 115]}:
        raise ValueError(f"expert attention E8M0 policy differs: {codes}")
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
    linear = {kind: modules[f"{PREFIX}.self_attn.{kind}_proj"] for kind in kinds}
    if any(not isinstance(module, AtlasE8M0Linear) for module in linear.values()):
        raise TypeError("the fully transformed model omitted an expert attention projection")
    if any(module.bias is not None for module in linear.values()):
        raise ValueError("expert attention projections gained a bias")
    input_norm = modules[f"{PREFIX}.input_layernorm"]
    post_norm = modules[f"{PREFIX}.post_attention_layernorm"]
    vlm_with_expert = capture.model.vlm_with_expert
    if (
        vlm_with_expert.num_attention_heads != HEADS
        or vlm_with_expert.num_key_value_heads != KV_HEADS
        or vlm_with_expert.self_attn_every_n_layers != 2
    ):
        raise ValueError("expert attention geometry differs")
    session = capture.external_runtime_session()
    flow = session.programs[1]
    observed: dict[str, list] = {
        name: [] for name in ("residual", "norm", "q", "k", "v", "o_in", "o", "post_in", "post_out", "eager", "layer")
    }

    def save(name: str):
        return lambda _module, _inputs, output: observed[name].append(output.detach().cpu().clone())

    def save_input(name: str):
        return lambda _module, inputs: observed[name].append(inputs[0].detach().cpu().clone())

    original_eager = vlm_with_expert.eager_attention_forward
    original_layer = vlm_with_expert.forward_attn_layer

    def eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        output = original_eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states)
        # The probabilities repeat the eager implementation's FP32 expressions exactly.
        groups = HEADS // KV_HEADS
        keys = key_states[:, :, :, None, :].expand(batch_size, key_states.shape[1], KV_HEADS, groups, head_dim)
        keys = keys.reshape(batch_size, key_states.shape[1], HEADS, head_dim).to(torch.float32).transpose(1, 2)
        query = query_states.to(torch.float32).transpose(1, 2)
        weights = torch.matmul(query, keys.transpose(2, 3))
        weights *= head_dim**-0.5
        weights = weights.to(dtype=torch.float32)
        masked = torch.where(attention_mask[:, None, :, :], weights, torch.finfo(weights.dtype).min)
        probs = torch.nn.functional.softmax(masked, dim=-1)
        observed["eager"].append(
            {
                "mask": attention_mask.detach().cpu().clone(),
                "query": query_states.detach().cpu().clone(),
                "key": key_states.detach().cpu().clone(),
                "value": value_states.detach().cpu().clone(),
                "probs": probs.detach().cpu().clone(),
                "output": output.detach().cpu().clone(),
            }
        )
        return output

    def layer(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *rest, **kwargs):
        if layer_idx == 0:
            observed["layer"].append(
                {"position_ids": position_ids.detach().cpu().clone(), "attention_mask": attention_mask.detach().cpu()}
            )
        return original_layer(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *rest, **kwargs)

    handles = [
        input_norm.register_forward_pre_hook(save_input("residual")),
        input_norm.register_forward_hook(save("norm")),
        linear["q"].register_forward_hook(save("q")),
        linear["k"].register_forward_hook(save("k")),
        linear["v"].register_forward_hook(save("v")),
        linear["o"].register_forward_pre_hook(save_input("o_in")),
        linear["o"].register_forward_hook(save("o")),
        post_norm.register_forward_pre_hook(save_input("post_in")),
        post_norm.register_forward_hook(save("post_out")),
    ]
    vlm_with_expert.eager_attention_forward = eager
    vlm_with_expert.forward_attn_layer = layer
    try:
        with torch.inference_mode():
            flow.module(*flow.inputs)
    finally:
        for handle in handles:
            handle.remove()
        del vlm_with_expert.eager_attention_forward
        del vlm_with_expert.forward_attn_layer
    shapes = {
        "residual": (1, QUERIES, HIDDEN),
        "norm": (1, QUERIES, HIDDEN),
        "q": (1, QUERIES, HEADS * HEAD_DIM),
        "k": (1, QUERIES, KV_HEADS * HEAD_DIM),
        "v": (1, QUERIES, KV_HEADS * HEAD_DIM),
        "o_in": (1, QUERIES, HEADS * HEAD_DIM),
        "o": (1, QUERIES, HIDDEN),
        "post_in": (1, QUERIES, HIDDEN),
        "post_out": (1, QUERIES, HIDDEN),
    }
    if any(len(observed[name]) != 1 or tuple(observed[name][0].shape) != shape for name, shape in shapes.items()):
        raise ValueError("quantized-chain first-flow attention shape or call count changed")
    if len(observed["layer"]) != 1 or not observed["eager"]:
        raise ValueError("expert layer-0 self-attention call was not observed")
    eager_call = observed["eager"][0]
    if tuple(eager_call["query"].shape) != (1, QUERIES, HEADS, HEAD_DIM) or tuple(eager_call["key"].shape) != (
        1,
        PREFIX_KEYS + QUERIES,
        KV_HEADS,
        HEAD_DIM,
    ):
        raise ValueError("first eager attention call is not expert layer 0")
    prefix_masks = flow.inputs[0].detach().cpu()
    prefix_cache = flow.inputs[1].detach().contiguous().cpu()
    if tuple(prefix_cache.shape[:4]) != (2, 16, 1, PREFIX_KEYS) or tuple(prefix_masks.shape) != (1, PREFIX_KEYS):
        raise ValueError("prefix cache geometry differs")
    if sha(prefix_cache.numpy().tobytes()) != mlp_receipt["prefix_cache_sha256"]:
        raise ValueError("prefix cache differs from the MLP fixture provenance chain")
    captured_inputs = args.captured_session / "stages/flow_denoise/inputs.npz"
    if sha(captured_inputs.read_bytes()) != mlp_receipt["captured_flow_inputs_sha256"]:
        raise ValueError("captured quantized flow inputs differ from the MLP fixture provenance chain")
    with np.load(captured_inputs, allow_pickle=False) as exported:
        if not np.array_equal(prefix_cache.numpy(), exported["in1"]):
            raise ValueError("prefix cache differs from captured quantized flow input")
    key_all = eager_call["key"][0]
    value_all = eager_call["value"][0]
    if not torch.equal(key_all[:PREFIX_KEYS], prefix_cache[0, 0, 0]) or not torch.equal(
        value_all[:PREFIX_KEYS], prefix_cache[1, 0, 0]
    ):
        raise ValueError("layer-0 prefix keys/values differ from the cached prefix tensor")
    positions = observed["layer"][0]["position_ids"].reshape(-1)
    mask = eager_call["mask"].reshape(QUERIES, PREFIX_KEYS + QUERIES)
    if tuple(positions.shape) != (QUERIES,) or not torch.equal(
        observed["layer"][0]["attention_mask"].reshape(QUERIES, -1), mask
    ):
        raise ValueError("expert layer-0 positions or mask differ between calls")
    # Recompute the RoPE tables with the exact apply_rope FP32 expressions.
    d_half = HEAD_DIM // 2
    exponents = (2.0 / HEAD_DIM) * torch.arange(d_half, dtype=torch.float32)
    timescale = 10_000**exponents
    radians = positions[:, None].to(torch.float32) / timescale[None, :].to(torch.float32)
    cos, sin = torch.cos(radians), torch.sin(radians)

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :d_half], x[..., d_half:]
        return torch.cat((x1 * cos[:, None, :] - x2 * sin[:, None, :], x2 * cos[:, None, :] + x1 * sin[:, None, :]), -1)

    q_rope = rope(observed["q"][0].reshape(QUERIES, HEADS, HEAD_DIM))
    k_rope = rope(observed["k"][0].reshape(QUERIES, KV_HEADS, HEAD_DIM))
    if not torch.equal(q_rope, eager_call["query"][0]) or not torch.equal(k_rope, key_all[PREFIX_KEYS:]):
        raise ValueError("recomputed RoPE tables do not reproduce the source q/k")
    if not torch.equal(observed["v"][0].reshape(QUERIES, KV_HEADS, HEAD_DIM), value_all[PREFIX_KEYS:]):
        raise ValueError("expert V differs from the attended value rows")
    attention_output = eager_call["output"].reshape(QUERIES, HEADS * HEAD_DIM)
    if not torch.equal(attention_output, observed["o_in"][0].reshape(QUERIES, -1)):
        raise ValueError("o_proj input differs from the eager attention output")
    residual = observed["residual"][0].reshape(QUERIES, HIDDEN)
    o_out = observed["o"][0].reshape(QUERIES, HIDDEN)
    post_in = observed["post_in"][0].reshape(QUERIES, HIDDEN)
    if not torch.equal(o_out + residual, post_in):
        raise ValueError("attention-half residual sum differs from o_proj + residual")
    normed = observed["norm"][0].reshape(QUERIES, HIDDEN)
    eps = float(input_norm.variance_epsilon)
    recomputed = input_norm.weight.detach().float() * (
        residual * torch.rsqrt(residual.pow(2).mean(-1, keepdim=True) + eps)
    )
    if not torch.equal(recomputed, normed):
        raise ValueError("input RMSNorm expression differs from the source module")
    arrays = {
        "residual_input_fp32": residual.numpy().copy(),
        "residual_input_bf16_words": bf16_words(residual.numpy()),
        "input_norm_weight_fp32": input_norm.weight.detach().float().numpy().copy(),
        "attention_input_fp32": normed.numpy().copy(),
        "attention_input_bf16_words": bf16_words(normed.numpy()),
        "attention_input_fp8": atlas_fp8pack_tensor(normed.float(), 121).contiguous().view(torch.uint8).numpy().copy(),
        "prefix_key_fp32": key_all[:PREFIX_KEYS].numpy().copy(),
        "prefix_value_fp32": value_all[:PREFIX_KEYS].numpy().copy(),
        "prefix_pad_mask": prefix_masks.reshape(-1).numpy().copy(),
        "attention_mask": mask.numpy().copy(),
        "position_ids": positions.numpy().astype(np.int64),
        "rope_cos_fp32": cos.numpy().copy(),
        "rope_sin_fp32": sin.numpy().copy(),
        "q_proj_output_fp32": observed["q"][0].reshape(QUERIES, -1).numpy().copy(),
        "k_proj_output_fp32": observed["k"][0].reshape(QUERIES, -1).numpy().copy(),
        "v_proj_output_fp32": observed["v"][0].reshape(QUERIES, -1).numpy().copy(),
        "q_rope_fp32": q_rope.numpy().copy(),
        "k_rope_fp32": k_rope.numpy().copy(),
        "probabilities_fp32": eager_call["probs"][0].numpy().copy(),
        "attention_output_fp32": attention_output.numpy().copy(),
        "o_proj_output_fp32": o_out.numpy().copy(),
        "attention_half_output_fp32": post_in.numpy().copy(),
    }
    for kind in kinds:
        arrays[f"{kind}_weight_fp8"] = linear[kind].weight_fp8.contiguous().view(torch.uint8).cpu().numpy().copy()
    if not np.array_equal(arrays["attention_input_fp8"], independent_pack(arrays["attention_input_fp32"], 121)):
        raise ValueError("attention input TorchAO pack differs from independent code")
    with np.load(args.mlp_fixture, allow_pickle=False) as mlp:
        mlp_activation = mlp["activation_bf16_words"].copy()
    if not np.array_equal(bf16_words(observed["post_out"][0].reshape(QUERIES, HIDDEN).numpy()), mlp_activation):
        raise ValueError("post-attention RMSNorm output differs from the pinned MLP fixture activation")
    if any(not np.isfinite(value).all() for name, value in arrays.items() if name.endswith("_fp32")):
        raise ValueError("attention source reference contains nonfinite value")
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "attention.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_expert_attention_fixture.v1",
        "evidence": "first_flow_expert_layer0_attention_half_after_302_torchao_linear_transforms_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_layer": PREFIX,
        "source_modules": {kind: f"{PREFIX}.self_attn.{kind}_proj" for kind in kinds},
        "scale_codes": codes,
        "flow_step": 0,
        "geometry": {
            "queries": QUERIES,
            "prefix_keys": PREFIX_KEYS,
            "keys": PREFIX_KEYS + QUERIES,
            "hidden": HIDDEN,
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
        },
        "rms_norm_eps": eps,
        "softmax_scale": HEAD_DIM**-0.5,
        "reference_arithmetic": "FP32 TorchAO AtlasE8M0Linear projections, FP32 RoPE/softmax/PV/residual",
        "position_range": [int(positions.min()), int(positions.max())],
        "attention_mask_true_count": int(mask.sum()),
        "source_mlp_fixture_sha256": mlp_receipt["fixture_sha256"],
        "source_mlp_receipt_sha256": sha(args.mlp_receipt.read_bytes()),
        "mlp_activation_equals_post_attention_norm_output": True,
        "prefix_cache_sha256": sha(prefix_cache.numpy().tobytes()),
        "captured_flow_inputs_sha256": sha(captured_inputs.read_bytes()),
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
