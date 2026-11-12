#!/usr/bin/env python3
"""Capture complete-K VLM K projection and RoPE for prefix keys 32:64."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import loader
import numpy as np
import torch
from capture_v_projection_prefix32 import CHECKPOINT_SHA, file_sha, sha
from export_atlas_attention_panel import quantize
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from torch import nn

MODULE = "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.k_proj"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--full-head-npz", type=Path, required=True)
    parser.add_argument("--full-head-receipt", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.out_npz.exists() or args.out_receipt.exists():
        parser.error("capture outputs must be fresh")
    if file_sha(args.checkpoint_dir / "model.safetensors") != CHECKPOINT_SHA:
        raise ValueError("wrong full pretrained checkpoint")
    head_receipt = json.loads(args.full_head_receipt.read_text())
    if (
        head_receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1"
        or head_receipt["checkpoint_safetensors_sha256"] != CHECKPOINT_SHA
        or file_sha(args.full_head_npz) != head_receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pinned full-head source capture")
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    loader._MODEL_ID = str(args.checkpoint_dir.resolve())
    torch.manual_seed(0)
    torch.set_num_threads(8)
    capture, _ = loader.get_model_and_inputs()
    module = dict(capture.model.named_modules())[MODULE]
    if not isinstance(module, nn.Linear) or module.bias is not None:
        raise ValueError("prefix K producer is not the expected bias-free Linear")
    inputs: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    pre = module.register_forward_pre_hook(lambda _module, values: inputs.append(values[0].detach().cpu().clone()))
    post = module.register_forward_hook(lambda _module, _values, value: outputs.append(value.detach().cpu().clone()))
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        pre.remove()
        post.remove()
    if (
        len(inputs) != 1
        or len(outputs) != 1
        or tuple(inputs[0].shape) != (1, 113, 960)
        or tuple(outputs[0].shape) != (1, 113, 320)
        or tuple(module.weight.shape) != (320, 960)
    ):
        raise ValueError("prefix K source geometry differs")
    with np.load(args.full_head_npz, allow_pickle=False) as f:
        source_k = f["kt_source_fp32"][:, :113].T.copy()
        source_k_fp8 = f["kt_fp8"][:, 32:64].T.copy()
    positions = torch.arange(113, dtype=torch.int64)[None, :]
    k_heads = outputs[0].reshape(1, 113, 5, 64)
    rotated = apply_rope(k_heads, positions)[0, :, 0, :].float().numpy().copy()
    if not np.array_equal(rotated, source_k):
        raise ValueError("prefix K projection plus positions0:112 differs from QK operand")
    a = inputs[0][0].float().contiguous()
    w = module.weight.detach().cpu().float().contiguous()
    packed_a, a_code, a_policy = quantize(a, "mxu0_capped")
    packed_w, w_code, w_policy = quantize(w, "mxu0_capped")
    a_words = a[32:64].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    freq_exp = (2.0 / 64) * torch.arange(32, dtype=torch.float32)
    timescale = 10000**freq_exp
    radians = positions[0, 32:64, None].float() / timescale[None, :]
    cosine = torch.cos(radians)
    sine = torch.sin(radians)
    arrays = {
        "activation_bf16_words": a_words.reshape(32, 30, 32).transpose(1, 0, 2).copy(),
        "activation_fp8": packed_a[32:64].reshape(32, 30, 32).transpose(1, 0, 2).copy(),
        "weight_fp8": packed_w[:64].reshape(64, 30, 32).transpose(1, 0, 2).copy(),
        "cos_bf16_words": cosine.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
        "sin_bf16_words": sine.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
        "source_pre_rope_k_fp32": outputs[0][0, 32:64, :64].float().numpy().copy(),
        "source_k_fp32": source_k[32:64].copy(),
        "source_k_fp8": source_k_fp8,
    }
    np.savez_compressed(args.out_npz, **arrays)
    receipt = {
        "schema": "merlin.smolvla_prefix_k_projection_k960_next32_source.v1",
        "evidence": "pretrained_source_capture_not_device_execution",
        "checkpoint": head_receipt["checkpoint"],
        "checkpoint_revision": head_receipt["checkpoint_revision"],
        "checkpoint_safetensors_sha256": CHECKPOINT_SHA,
        "full_head_fixture_sha256": head_receipt["fixture_sha256"],
        "source_module": MODULE,
        "source_full_mnk": [113, 320, 960],
        "selected_mnk": [32, 64, 960],
        "key_rows": [32, 64],
        "head0_columns": [0, 64],
        "position_ids": [32, 63],
        "rope_policy": "source apply_rope at positions32..63; staged BF16 sin/cos on Atlas",
        "bias": False,
        "activation_e8m0_code": a_code,
        "weight_e8m0_code": w_code,
        "k_output_e8m0_code": head_receipt["policies"]["kt"]["e8m0_code"],
        "activation_policy": a_policy,
        "weight_policy": w_policy,
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
            for name, value in arrays.items()
        },
        "generator_sha256": sha(Path(__file__).read_bytes()),
        "fixture_sha256": file_sha(args.out_npz),
        "scope": "complete K960 for prefix keys32:64/head0 N64",
    }
    args.out_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "a_code": a_code,
                "w_code": w_code,
                "k_code": receipt["k_output_e8m0_code"],
                "fixture_sha256": receipt["fixture_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
