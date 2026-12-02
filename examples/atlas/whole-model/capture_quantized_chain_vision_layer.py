#!/usr/bin/env python3
"""Capture SmolVLA's SigLIP patch embedding and vision encoder layer 0 after the TorchAO chain.

The vision tower runs only in the prefix program. The exact three-program
session is built first; then hooks are installed and only the prefix program
is re-run, so each hook observes exactly one call. Two fixtures are written:

* ``patch``: ``vision_model.embeddings`` (Conv2d k16 s16 + position
  embedding). The pinned TorchAO plan quantizes nn.Linear sites only; the
  Conv2d is not in it. The fixture therefore records the precision of the
  existing K768 patch compiler tile, labelled as an Atlas diagnostic choice:
  E8M0 activation/weight codes chosen by its max-abs rule capped to the
  conservative MXU0 FP8 set, the weight packed by the same Atlas E8M0 linear
  handler, the image cast to BF16 on the host as the source input.
* ``layer``: ``vision_model.encoder.layers.0`` (LayerNorm1, q/k/v with bias,
  12x64 bidirectional attention over 1024 tokens, out_proj with bias,
  residual, LayerNorm2, fc1 + gelu_pytorch_tanh, fc2, residual). Its input
  must equal the captured embeddings output, and its output must equal the
  input of encoder layer 1.

Large FP32 TorchAO references are written to a separate hash-bound
``reference.npz`` next to each fixture; the receipts bind both files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import bf16_words, independent_pack
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from m2m.capture.atlas_torchao import AtlasE8M0Linear, apply_atlas_e8m0_linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from torch import nn

VISION = "vlm_with_expert.vlm.model.vision_model"
LAYER = f"{VISION}.encoder.layers.0"
TOKENS, HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE = 1024, 768, 12, 64, 3072
MXU0_ADMITTED = {0, *range(8, 120), *range(136, 248)}
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def array_rows(arrays: dict[str, np.ndarray]) -> dict:
    return {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha(np.ascontiguousarray(value).tobytes()),
        }
        for name, value in arrays.items()
    }


def patch_scale_code(max_abs: float) -> int:
    """The K768 patch compiler tile's E8M0 rule (export_atlas_patch_panel.scale_code)."""
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("nonfinite source tensor")
    return 127 if max_abs == 0 else max(95, min(159, math.ceil(127 + math.log2(max_abs / 448.0))))


def mxu0_capped_code(source: torch.Tensor) -> int:
    code = patch_scale_code(float(source.abs().max()))
    while set(map(int, atlas_fp8pack_tensor(source, code).view(torch.uint8).unique())) - MXU0_ADMITTED:
        code += 1
    if code > 159:
        raise ValueError("no admitted MXU0 scale code")
    return code


def write_fixture(out: Path, stem: str, arrays: dict, references: dict, receipt: dict) -> dict:
    out.mkdir(parents=True)
    fixture, reference = out / f"{stem}.npz", out / "reference.npz"
    np.savez_compressed(fixture, **arrays)
    np.savez_compressed(reference, **references)
    receipt = {
        **receipt,
        "arrays": array_rows(arrays),
        "reference_arrays": array_rows(references),
        "fixture_sha256": sha(fixture.read_bytes()),
        "reference_sha256": sha(reference.read_bytes()),
        "atlas_execution_verified": False,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "captured-session", "patch-out", "layer-out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.patch_out.exists() or args.layer_out.exists():
        parser.error("capture output directories must be fresh")
    if os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1" or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e":
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan_raw = args.plan.read_bytes()
    plan = json.loads(plan_raw)
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["selected_linear_count"] != 302
        or plan["source_module_census"].get("Conv2d") != 1
    ):
        raise ValueError("pinned quantized-chain plan differs")
    names = {
        kind: f"{LAYER}.self_attn.{kind}" if kind.endswith("proj") else f"{LAYER}.mlp.{kind}" for kind in PROJECTIONS
    }
    codes = {kind: list(plan["selected_scale_codes"][names[kind]]) for kind in PROJECTIONS}
    if len({codes[kind][0] for kind in ("q_proj", "k_proj", "v_proj")}) != 1:
        raise ValueError("q/k/v activation codes differ; one shared FP8 input pack is not source-exact")
    patch_name = f"{VISION}.embeddings.patch_embedding"
    if any("patch_embedding" in key for key in plan["selected_scale_codes"]) or patch_name in plan.get(
        "unselected_linear_sites", []
    ):
        raise ValueError("the plan unexpectedly names the patch Conv2d")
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
    linear = {kind: modules[names[kind]] for kind in PROJECTIONS}
    if any(not isinstance(module, AtlasE8M0Linear) or module.bias is None for module in linear.values()):
        raise TypeError("the transformed model omitted a vision projection or its bias")
    if any([module.activation_code, module.weight_code] != codes[kind] for kind, module in linear.items()):
        raise ValueError("transformed projection codes differ from the plan")
    conv = modules[patch_name]
    position = modules[f"{VISION}.embeddings.position_embedding"]
    norm1, norm2 = modules[f"{LAYER}.layer_norm1"], modules[f"{LAYER}.layer_norm2"]
    attention = modules[f"{LAYER}.self_attn"]
    activation_fn = modules[f"{LAYER}.mlp.activation_fn"]
    if (
        not isinstance(conv, nn.Conv2d)
        or tuple(conv.weight.shape) != (HIDDEN, 3, 16, 16)
        or conv.stride != (16, 16)
        or conv.padding not in ((0, 0), "valid")
        or conv.weight.dtype != torch.float32
        or tuple(position.weight.shape) != (TOKENS, HIDDEN)
        or any(not isinstance(norm, nn.LayerNorm) or norm.eps != 1e-6 for norm in (norm1, norm2))
        or attention.num_heads != HEADS
        or attention.head_dim != HEAD_DIM
        or attention.scale != HEAD_DIM**-0.5
        or attention.is_causal
        or type(activation_fn).__name__ != "GELUTanh"
    ):
        raise ValueError("vision embedding or encoder layer-0 geometry differs")
    session = capture.external_runtime_session()
    prefix = session.programs[0]
    if prefix.name != "prefix_encode" or len(prefix.inputs) != 5:
        raise ValueError("session program 0 is not the five-input prefix encoder")
    observed: dict[str, list] = {}

    def keep(name: str, value: torch.Tensor) -> None:
        observed.setdefault(name, []).append(value.detach().cpu().clone())

    def out_hook(name: str):
        return lambda _module, _inputs, output: keep(name, output)

    def in_hook(name: str):
        return lambda _module, inputs: keep(name, inputs[0])

    handles = [
        conv.register_forward_pre_hook(in_hook("image")),
        conv.register_forward_hook(out_hook("conv")),
        position.register_forward_pre_hook(in_hook("position_ids")),
        modules[f"{VISION}.embeddings"].register_forward_hook(out_hook("embeddings")),
        modules[LAYER].register_forward_pre_hook(
            lambda _module, inputs, kwargs: keep("layer_input", inputs[0] if inputs else kwargs["hidden_states"]),
            with_kwargs=True,
        ),
        modules[f"{VISION}.encoder.layers.1"].register_forward_pre_hook(
            lambda _module, inputs, kwargs: keep("layer_output", inputs[0] if inputs else kwargs["hidden_states"]),
            with_kwargs=True,
        ),
        modules[LAYER].register_forward_hook(out_hook("layer_return")),
        norm1.register_forward_hook(out_hook("ln1")),
        norm2.register_forward_pre_hook(in_hook("ln2_in")),
        norm2.register_forward_hook(out_hook("ln2")),
        activation_fn.register_forward_hook(out_hook("gelu")),
        attention.register_forward_pre_hook(
            lambda _module, inputs, kwargs: keep("attn_in", inputs[0] if inputs else kwargs["hidden_states"]),
            with_kwargs=True,
        ),
    ]
    for kind, module in linear.items():
        handles.append(module.register_forward_pre_hook(in_hook(f"{kind}_in")))
        handles.append(module.register_forward_hook(out_hook(f"{kind}_out")))
    try:
        with torch.inference_mode():
            prefix_outputs = prefix.module(*prefix.inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != 1 for values in observed.values()):
        raise ValueError(f"vision hooks fired more than once: { {k: len(v) for k, v in observed.items()} }")
    o = {name: values[0] for name, values in observed.items()}
    layer_return = o["layer_return"][0] if isinstance(o["layer_return"], tuple) else o["layer_return"]
    session_dir = args.captured_session / "stages"
    with np.load(session_dir / "prefix_encode/inputs.npz", allow_pickle=False) as exported:
        for index, value in enumerate(prefix.inputs):
            if not np.array_equal(value.detach().cpu().numpy(), exported[f"in{index}"]):
                raise ValueError(f"prefix input {index} differs from captured quantized session")
    with np.load(session_dir / "flow_denoise/inputs.npz", allow_pickle=False) as exported:
        if not np.array_equal(prefix_outputs[0].detach().cpu().numpy(), exported["in0"]) or not np.array_equal(
            prefix_outputs[1].detach().cpu().numpy(), exported["in1"]
        ):
            raise ValueError("re-run prefix outputs differ from captured quantized flow inputs")

    # ---- Cross-checks between hooks (exact, FP32) ----
    image = o["image"].float()
    flat = lambda t: t.reshape(TOKENS, -1).float()  # noqa: E731
    embeddings = flat(o["embeddings"])
    checks = {
        "image_shape": list(image.shape),
        "position_ids_are_identity": bool(torch.equal(o["position_ids"].reshape(-1), torch.arange(TOKENS))),
        "layer_input_equals_embeddings_output": bool(torch.equal(flat(o["layer_input"]), embeddings)),
        "embeddings_equal_conv_plus_position": bool(
            torch.equal(
                embeddings, o["conv"].flatten(2).transpose(1, 2).reshape(TOKENS, HIDDEN) + position.weight.detach()
            )
        ),
        "layer_output_equals_layer1_input": bool(torch.equal(flat(layer_return), flat(o["layer_output"]))),
        "qkv_inputs_equal_layer_norm1_output": all(
            torch.equal(o[f"{kind}_in"], o["ln1"]) for kind in ("q_proj", "k_proj", "v_proj")
        ),
        "attention_input_equals_layer_norm1_output": bool(torch.equal(o["attn_in"], o["ln1"])),
        "fc1_input_equals_layer_norm2_output": bool(torch.equal(o["fc1_in"], o["ln2"])),
        "fc2_input_equals_gelu_output": bool(torch.equal(o["fc2_in"], o["gelu"])),
        "layer_norm2_input_equals_residual_plus_out_proj": bool(
            torch.equal(o["ln2_in"], o["layer_input"] + o["out_proj_out"])
        ),
        "layer_output_equals_residual_plus_fc2": bool(torch.equal(layer_return, o["ln2_in"] + o["fc2_out"])),
    }
    if not checks["position_ids_are_identity"] or not all(
        value for key, value in checks.items() if key not in ("image_shape", "position_ids_are_identity")
    ):
        raise ValueError(f"vision capture cross-check failed: {checks}")
    if tuple(image.shape) != (1, 3, 512, 512) or input_hashes[0] != sha(image.contiguous().numpy().tobytes()):
        raise ValueError("patch input is not the pinned source image")
    # Source attention probabilities/output recomputed eagerly from the captured FP32 q/k/v.
    heads = lambda t: flat(t).reshape(TOKENS, HEADS, HEAD_DIM).transpose(0, 1)  # noqa: E731
    q, k, v = heads(o["q_proj_out"]), heads(o["k_proj_out"]), heads(o["v_proj_out"])
    probabilities = torch.softmax(q @ k.transpose(1, 2) * attention.scale, dim=-1)
    eager_output = (probabilities @ v).transpose(0, 1).reshape(TOKENS, HIDDEN)
    checks["eager_attention_max_abs_vs_out_proj_input"] = float((eager_output - flat(o["out_proj_in"])).abs().max())
    if checks["eager_attention_max_abs_vs_out_proj_input"] > 1e-4:
        raise ValueError("eager attention reference differs from the source out_proj input")
    gelu_reference = torch.nn.functional.gelu(flat(o["fc1_out"]), approximate="tanh")
    checks["gelu_is_pytorch_tanh"] = bool(torch.equal(gelu_reference, flat(o["gelu"])))
    if not checks["gelu_is_pytorch_tanh"]:
        raise ValueError("vision MLP activation is not gelu(approximate='tanh')")

    # ---- Patch fixture: K768 patch-compiler-tile precision (not in the TorchAO plan) ----
    unfolded = torch.nn.functional.unfold(image, kernel_size=16, stride=16).squeeze(0).T.contiguous()
    weight = conv.weight.detach().reshape(HIDDEN, HIDDEN).float().contiguous()
    a_code, w_code = mxu0_capped_code(unfolded), mxu0_capped_code(weight)
    proxy = nn.Linear(HIDDEN, HIDDEN, bias=True)
    with torch.no_grad():
        proxy.weight.copy_(weight)
        proxy.bias.copy_(conv.bias.detach().float())
    wrapper = nn.Module()
    wrapper.proj = proxy
    wrapper = apply_atlas_e8m0_linear(wrapper, {"proj": [a_code, w_code]})
    patch_weight_fp8 = wrapper.proj.weight_fp8.contiguous().view(torch.uint8).numpy().copy()
    if not np.array_equal(patch_weight_fp8, independent_pack(weight.numpy(), w_code)):
        raise AssertionError("patch weight pack differs from the independent E4M3 pack")
    image_bf16 = bf16_words(image[0].numpy())
    patch_arrays = {
        "image_bf16_words": image_bf16,
        "weight_fp8": patch_weight_fp8,
        "bias_fp32": conv.bias.detach().float().numpy().copy(),
        "position_embedding_fp32": position.weight.detach().float().numpy().copy(),
    }
    torchao_patch = wrapper.proj(unfolded)
    patch_references = {
        "conv_output_fp32": o["conv"].flatten(2).transpose(1, 2).reshape(TOKENS, HIDDEN).float().numpy().copy(),
        "embeddings_fp32": embeddings.numpy().copy(),
        "torchao_style_conv_fp32": torchao_patch.detach().numpy().copy(),
        "torchao_style_embeddings_fp32": (torchao_patch + position.weight.detach()).detach().numpy().copy(),
    }
    common = {
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "plan_sha256": sha(plan_raw),
        "source_program": "prefix_encode",
        "input_tensor_sha256": input_hashes,
        "captured_prefix_inputs_sha256": sha((session_dir / "prefix_encode/inputs.npz").read_bytes()),
        "captured_flow_inputs_sha256": sha((session_dir / "flow_denoise/inputs.npz").read_bytes()),
        "cross_checks": checks,
    }
    patch_receipt = write_fixture(
        args.patch_out,
        "patch",
        patch_arrays,
        patch_references,
        {
            "schema": "smolvla.atlas_vision_patch_embedding_fixture.v1",
            "evidence": "prefix_vision_embeddings_after_302_torchao_linear_transforms_not_atlas_execution",
            "source_module": f"{VISION}.embeddings",
            **common,
            "conv_quantization": {
                "in_torchao_plan": False,
                "policy": "atlas_k768_patch_compiler_tile_precision_diagnostic",
                "description": "the plan quantizes nn.Linear only; the Conv2d uses the existing K768 patch tile "
                "rule: max-abs E8M0 code capped to the conservative MXU0 FP8 set, Atlas E8M0 linear weight pack",
                "activation_e8m0_code": a_code,
                "weight_e8m0_code": w_code,
                "matches_k768_patch_tile_codes_120_116": [a_code, w_code] == [120, 116],
            },
            "image_host_cast": "FP32 source image rounded to BF16 on the host (initial source input)",
            "position_ids": "identity 0..1023 (512x512 image, full patch_attention_mask)",
        },
    )

    # ---- Layer fixture ----
    layer_arrays = {"input_bf16_words": bf16_words(flat(o["layer_input"]).numpy())}
    for kind, module in linear.items():
        layer_arrays[f"{kind}_weight_fp8"] = module.weight_fp8.contiguous().view(torch.uint8).numpy().copy()
        layer_arrays[f"{kind}_bias_fp32"] = module.bias.detach().float().numpy().copy()
    for index, norm in ((1, norm1), (2, norm2)):
        layer_arrays[f"layer_norm{index}_weight_fp32"] = norm.weight.detach().float().numpy().copy()
        layer_arrays[f"layer_norm{index}_bias_fp32"] = norm.bias.detach().float().numpy().copy()
    layer_references = {
        "input_fp32": flat(o["layer_input"]).numpy().copy(),
        "layer_norm1_fp32": flat(o["ln1"]).numpy().copy(),
        "q_fp32": flat(o["q_proj_out"]).numpy().copy(),
        "k_fp32": flat(o["k_proj_out"]).numpy().copy(),
        "v_fp32": flat(o["v_proj_out"]).numpy().copy(),
        "attention_output_fp32": flat(o["out_proj_in"]).numpy().copy(),
        "out_proj_fp32": flat(o["out_proj_out"]).numpy().copy(),
        "attention_half_output_fp32": flat(o["ln2_in"]).numpy().copy(),
        "layer_norm2_fp32": flat(o["ln2"]).numpy().copy(),
        "fc1_fp32": flat(o["fc1_out"]).numpy().copy(),
        "gelu_fp32": flat(o["gelu"]).numpy().copy(),
        "fc2_fp32": flat(o["fc2_out"]).numpy().copy(),
        "layer_output_fp32": flat(layer_return).numpy().copy(),
    }
    if any(not np.isfinite(value).all() for value in layer_references.values()):
        raise ValueError("layer reference contains nonfinite value")
    maxima = {name: float(np.abs(value).max()) for name, value in layer_references.items()}
    layer_receipt = write_fixture(
        args.layer_out,
        "layer",
        layer_arrays,
        layer_references,
        {
            "schema": "smolvla.atlas_quantized_chain_vision_layer_fixture.v1",
            "evidence": "prefix_vision_encoder_layer0_after_302_torchao_linear_transforms_not_atlas_execution",
            "source_module": LAYER,
            "source_modules": names,
            **common,
            "scale_codes": codes,
            "scale_code_order": ["activation", "weight"],
            "tokens": TOKENS,
            "hidden": HIDDEN,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "intermediate": INTERMEDIATE,
            "layer_norm_eps": 1e-6,
            "attention_scale": attention.scale,
            "attention_mask": "bidirectional, all 1024 patches valid",
            "activation": "gelu_pytorch_tanh",
            "layer_input_from_patch_fixture_sha256": patch_receipt["fixture_sha256"],
            "layer_input_equals_patch_reference": "embeddings_fp32 of the patch reference, exact FP32",
            "reference_max_abs": maxima,
        },
    )
    print(
        json.dumps(
            {
                "patch_fixture_sha256": patch_receipt["fixture_sha256"],
                "layer_fixture_sha256": layer_receipt["fixture_sha256"],
                "patch_codes": [a_code, w_code],
                "codes": codes,
                "maxima": maxima,
            }
        )
    )


if __name__ == "__main__":
    main()
