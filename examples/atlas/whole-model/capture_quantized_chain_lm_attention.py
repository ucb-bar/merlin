#!/usr/bin/env python3
"""Capture SmolLM2 (VLM text) decoder layer-0 attention-half operands after the TorchAO chain.

The VLM text layers run only in the prefix program. The exact three-program
session is built first (which evaluates the prefix once to seed the flow
inputs); then layer-0 hooks are installed and only the prefix program is
re-run, so each hook observes exactly one call. The capture records the
pre-norm residual input, the input RMSNorm (output and weight), packed FP8
q/k/v/o weights, the RoPE positions and tables, the source attention mask,
and FP32 TorchAO references through the residual sum consumed by
post_attention_layernorm. The re-run prefix inputs, the produced prefix KV
cache and the layer-0 cache rows must equal the captured quantized session,
and the post-attention RMSNorm output must equal the committed SmolLM2 MLP
fixture activation. The capture is source evidence only.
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

PREFIX = "vlm_with_expert.vlm.model.text_model.layers.0"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 960, 15, 5, 64


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "mlp-fixture", "mlp-receipt", "captured-session", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("capture output directory must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan_raw = args.plan.read_bytes()
    plan = json.loads(plan_raw)
    mlp_receipt = json.loads(args.mlp_receipt.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["selected_linear_count"] != 302
        or mlp_receipt["schema"] != "smolvla.atlas_quantized_chain_lm_mlp_fixture.v1"
        or mlp_receipt["quantization_id"] != plan["quantization_id"]
        or sha(args.mlp_fixture.read_bytes()) != mlp_receipt["fixture_sha256"]
    ):
        raise ValueError("pinned quantized-chain plan or SmolLM2 MLP fixture differs")
    kinds = ("q", "k", "v", "o")
    codes = {kind: list(plan["selected_scale_codes"][f"{PREFIX}.self_attn.{kind}_proj"]) for kind in kinds}
    if len({codes[kind][0] for kind in ("q", "k", "v")}) != 1:
        raise ValueError("q/k/v activation codes differ; one shared FP8 input pack is not source-exact")
    torch.manual_seed(int(plan["source"]["seed"]))
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    input_hashes = [
        sha(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()) for value in capture.inputs
    ]
    if input_hashes != [row["sha256"] for row in plan["source"]["input_tensors"]]:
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
    linear = {kind: modules[f"{PREFIX}.self_attn.{kind}_proj"] for kind in kinds}
    if any(not isinstance(module, AtlasE8M0Linear) or module.bias is not None for module in linear.values()):
        raise TypeError("the fully transformed model omitted a VLM text attention projection or gained a bias")
    if any([module.activation_code, module.weight_code] != codes[kind] for kind, module in linear.items()):
        raise ValueError("transformed projection codes differ from the plan")
    input_norm = modules[f"{PREFIX}.input_layernorm"]
    post_norm = modules[f"{PREFIX}.post_attention_layernorm"]
    vlm_with_expert = capture.model.vlm_with_expert
    if vlm_with_expert.num_attention_heads != HEADS or vlm_with_expert.num_key_value_heads != KV_HEADS:
        raise ValueError("VLM text attention geometry differs")
    session = capture.external_runtime_session()
    prefix = session.programs[0]
    if prefix.name != "prefix_encode" or len(prefix.inputs) != 5:
        raise ValueError("session program 0 is not the five-input prefix encoder")
    observed: dict[str, list] = {
        name: [] for name in ("residual", "norm", "q", "k", "v", "o_in", "o", "post_in", "post_out", "eager", "layer")
    }

    def save(name: str):
        return lambda _module, _inputs, output: observed[name].append(output.detach().cpu().clone())

    def save_input(name: str):
        return lambda _module, inputs: observed[name].append(inputs[0].detach().cpu().clone())

    original_eager = vlm_with_expert.eager_attention_forward
    original_layer = vlm_with_expert.forward_attn_layer
    calls = {"layer": -1}

    def eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        output = original_eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states)
        if calls["layer"] != 0:
            return output
        groups = HEADS // KV_HEADS
        keys = key_states[:, :, :, None, :].expand(batch_size, key_states.shape[1], KV_HEADS, groups, head_dim)
        keys = keys.reshape(batch_size, key_states.shape[1], HEADS, head_dim).to(torch.float32).transpose(1, 2)
        query = query_states.to(torch.float32).transpose(1, 2)
        weights = torch.matmul(query, keys.transpose(2, 3))
        weights *= head_dim**-0.5
        weights = weights.to(dtype=torch.float32)
        masked = torch.where(attention_mask[:, None, :, :], weights, torch.finfo(weights.dtype).min)
        observed["eager"].append(
            {
                "mask": attention_mask.detach().cpu().clone(),
                "query": query_states.detach().cpu().clone(),
                "key": key_states.detach().cpu().clone(),
                "value": value_states.detach().cpu().clone(),
                "probs": torch.nn.functional.softmax(masked, dim=-1).detach().cpu().clone(),
                "output": output.detach().cpu().clone(),
            }
        )
        return output

    def layer(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *rest, **kwargs):
        calls["layer"] = layer_idx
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
            prefix_outputs = prefix.module(*prefix.inputs)
    finally:
        for handle in handles:
            handle.remove()
        del vlm_with_expert.eager_attention_forward
        del vlm_with_expert.forward_attn_layer
    rows = int(observed["residual"][0].shape[1]) if observed["residual"] else 0
    shapes = {
        "residual": (1, rows, HIDDEN),
        "norm": (1, rows, HIDDEN),
        "q": (1, rows, HEADS * HEAD_DIM),
        "k": (1, rows, KV_HEADS * HEAD_DIM),
        "v": (1, rows, KV_HEADS * HEAD_DIM),
        "o_in": (1, rows, HEADS * HEAD_DIM),
        "o": (1, rows, HIDDEN),
        "post_in": (1, rows, HIDDEN),
        "post_out": (1, rows, HIDDEN),
    }
    if any(len(observed[name]) != 1 or tuple(observed[name][0].shape) != shape for name, shape in shapes.items()):
        raise ValueError("prefix VLM text attention shape or call count changed")
    if len(observed["layer"]) != 1 or len(observed["eager"]) != 1:
        raise ValueError("prefix layer-0 self-attention call was not observed exactly once")
    call = observed["eager"][0]
    if tuple(call["query"].shape) != (1, rows, HEADS, HEAD_DIM) or tuple(call["key"].shape) != (
        1,
        rows,
        KV_HEADS,
        HEAD_DIM,
    ):
        raise ValueError("layer-0 eager attention geometry differs")
    prefix_masks = prefix_outputs[0].detach().contiguous().cpu()
    prefix_cache = prefix_outputs[1].detach().contiguous().cpu()
    session_dir = args.captured_session / "stages"
    with np.load(session_dir / "prefix_encode/inputs.npz", allow_pickle=False) as exported:
        for index, value in enumerate(prefix.inputs):
            if not np.array_equal(value.detach().cpu().numpy(), exported[f"in{index}"]):
                raise ValueError(f"prefix input {index} differs from captured quantized session")
    with np.load(session_dir / "flow_denoise/inputs.npz", allow_pickle=False) as exported:
        if not np.array_equal(prefix_masks.numpy(), exported["in0"]) or not np.array_equal(
            prefix_cache.numpy(), exported["in1"]
        ):
            raise ValueError("re-run prefix outputs differ from captured quantized flow inputs")
    if sha(prefix_cache.numpy().tobytes()) != mlp_receipt["prefix_cache_sha256"]:
        raise ValueError("prefix cache differs from the SmolLM2 MLP fixture provenance chain")
    keys, values = call["key"][0], call["value"][0]
    if not torch.equal(keys, prefix_cache[0, 0, 0]) or not torch.equal(values, prefix_cache[1, 0, 0]):
        raise ValueError("layer-0 attended keys/values differ from the cached prefix layer-0 rows")
    positions = observed["layer"][0]["position_ids"].reshape(-1)
    mask = call["mask"].reshape(rows, rows)
    if tuple(positions.shape) != (rows,) or not torch.equal(
        observed["layer"][0]["attention_mask"].reshape(rows, rows), mask
    ):
        raise ValueError("layer-0 positions or mask differ between calls")
    d_half = HEAD_DIM // 2
    exponents = (2.0 / HEAD_DIM) * torch.arange(d_half, dtype=torch.float32)
    radians = positions[:, None].to(torch.float32) / (10_000**exponents)[None, :].to(torch.float32)
    cos, sin = torch.cos(radians), torch.sin(radians)

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :d_half], x[..., d_half:]
        return torch.cat((x1 * cos[:, None, :] - x2 * sin[:, None, :], x2 * cos[:, None, :] + x1 * sin[:, None, :]), -1)

    q_rope = rope(observed["q"][0].reshape(rows, HEADS, HEAD_DIM))
    k_rope = rope(observed["k"][0].reshape(rows, KV_HEADS, HEAD_DIM))
    if not torch.equal(q_rope, call["query"][0]) or not torch.equal(k_rope, keys):
        raise ValueError("recomputed RoPE tables do not reproduce the source q/k")
    if not torch.equal(observed["v"][0].reshape(rows, KV_HEADS, HEAD_DIM), values):
        raise ValueError("source V differs from the attended value rows")
    attention_output = call["output"].reshape(rows, HEADS * HEAD_DIM)
    if not torch.equal(attention_output, observed["o_in"][0].reshape(rows, -1)):
        raise ValueError("o_proj input differs from the eager attention output")
    residual = observed["residual"][0].reshape(rows, HIDDEN)
    o_out = observed["o"][0].reshape(rows, HIDDEN)
    post_in = observed["post_in"][0].reshape(rows, HIDDEN)
    if not torch.equal(o_out + residual, post_in):
        raise ValueError("attention-half residual sum differs from o_proj + residual")
    normed = observed["norm"][0].reshape(rows, HIDDEN)
    eps = float(input_norm.variance_epsilon)
    weight = input_norm.weight.detach().float()
    if not torch.equal(weight * (residual * torch.rsqrt(residual.pow(2).mean(-1, keepdim=True) + eps)), normed):
        raise ValueError("input RMSNorm expression differs from the source module")
    with np.load(args.mlp_fixture, allow_pickle=False) as mlp:
        if not np.array_equal(
            bf16_words(observed["post_out"][0].reshape(rows, HIDDEN).numpy()), mlp["activation_bf16_words"]
        ):
            raise ValueError("post-attention RMSNorm output differs from the SmolLM2 MLP fixture activation")
    x_code = codes["q"][0]
    arrays = {
        "residual_input_fp32": residual.numpy().copy(),
        "residual_input_bf16_words": bf16_words(residual.numpy()),
        "input_norm_weight_fp32": weight.numpy().copy(),
        "attention_input_fp32": normed.numpy().copy(),
        "attention_input_bf16_words": bf16_words(normed.numpy()),
        "attention_input_fp8": atlas_fp8pack_tensor(normed.float(), x_code)
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .copy(),
        "prefix_pad_mask": prefix_masks.reshape(-1).numpy().copy(),
        "attention_mask": mask.numpy().copy(),
        "position_ids": positions.numpy().astype(np.int64),
        "rope_cos_fp32": cos.numpy().copy(),
        "rope_sin_fp32": sin.numpy().copy(),
        "q_proj_output_fp32": observed["q"][0].reshape(rows, -1).numpy().copy(),
        "k_proj_output_fp32": observed["k"][0].reshape(rows, -1).numpy().copy(),
        "v_proj_output_fp32": observed["v"][0].reshape(rows, -1).numpy().copy(),
        "q_rope_fp32": q_rope.numpy().copy(),
        "k_rope_fp32": k_rope.numpy().copy(),
        "probabilities_fp32": call["probs"][0].numpy().copy(),
        "attention_output_fp32": attention_output.numpy().copy(),
        "o_proj_output_fp32": o_out.numpy().copy(),
        "attention_half_output_fp32": post_in.numpy().copy(),
    }
    for kind in kinds:
        arrays[f"{kind}_weight_fp8"] = linear[kind].weight_fp8.contiguous().view(torch.uint8).cpu().numpy().copy()
    if not np.array_equal(arrays["attention_input_fp8"], independent_pack(arrays["attention_input_fp32"], x_code)):
        raise ValueError("attention input TorchAO pack differs from independent code")
    if any(not np.isfinite(value).all() for name, value in arrays.items() if name.endswith("_fp32")):
        raise ValueError("attention source reference contains nonfinite value")
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "attention.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_lm_attention_fixture.v1",
        "evidence": "prefix_vlm_text_layer0_attention_half_after_302_torchao_linear_transforms_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "plan_sha256": sha(plan_raw),
        "source_layer": PREFIX,
        "source_program": "prefix_encode",
        "source_modules": {kind: f"{PREFIX}.self_attn.{kind}_proj" for kind in kinds},
        "scale_codes": codes,
        "scale_code_order": ["activation", "weight"],
        "geometry": {
            "queries": rows,
            "keys": rows,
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
        "attention_mask_is_causal": bool(torch.equal(mask, torch.tril(torch.ones_like(mask)))),
        "attention_mask_is_full": bool(mask.all()),
        "input_tensor_sha256": input_hashes,
        "prefix_cache_sha256": sha(prefix_cache.numpy().tobytes()),
        "captured_prefix_inputs_sha256": sha((session_dir / "prefix_encode/inputs.npz").read_bytes()),
        "captured_flow_inputs_sha256": sha((session_dir / "flow_denoise/inputs.npz").read_bytes()),
        "source_mlp_fixture_sha256": mlp_receipt["fixture_sha256"],
        "mlp_activation_equals_post_attention_norm_output": True,
        "layer0_cache_rows_equal_source_keys_values": True,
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
