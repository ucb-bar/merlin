#!/usr/bin/env python3
"""Capture coherent prefix and expert K projections for all 163 head-0 keys."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import loader
import numpy as np
import torch
from capture_v_projection_prefix32 import CHECKPOINT_SHA, file_sha, sha
from export_atlas_attention_panel import quantize
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from torch import nn

PREFIX = "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.k_proj"
EXPERT = "vlm_with_expert.lm_expert.layers.0.self_attn.k_proj"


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
    modules = dict(capture.model.named_modules())
    observed: dict[str, dict[str, list[torch.Tensor]]] = {
        PREFIX: {"input": [], "output": []},
        EXPERT: {"input": [], "output": []},
    }
    hooks = []
    for name in (PREFIX, EXPERT):
        module = modules[name]
        if not isinstance(module, nn.Linear) or module.bias is not None:
            raise ValueError(f"{name} is not a bias-free Linear")
        hooks.append(
            module.register_forward_pre_hook(
                lambda _m, values, key=name: observed[key]["input"].append(values[0].detach().cpu().clone())
            )
        )
        hooks.append(
            module.register_forward_hook(
                lambda _m, _values, value, key=name: observed[key]["output"].append(value.detach().cpu().clone())
            )
        )
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        for hook in hooks:
            hook.remove()
    with np.load(args.full_head_npz, allow_pickle=False) as f:
        source_k = f["kt_source_fp32"].T.copy()
        source_k_fp8 = f["kt_fp8"].T.copy()
    if source_k.shape != (163, 64) or source_k_fp8.shape != (163, 64):
        raise ValueError("wrong full-head K operand shape")
    arrays = {}
    policies = {}
    for tag, name, rows, k, start, heads in (
        ("prefix", PREFIX, 113, 960, 0, 5),
        ("expert", EXPERT, 50, 720, 113, 5),
    ):
        seen = observed[name]
        if len(seen["input"]) != 1 or len(seen["output"]) != 1:
            raise ValueError(f"{name} must execute once")
        activation = seen["input"][0]
        output = seen["output"][0]
        weight = modules[name].weight.detach().cpu()
        if (
            tuple(activation.shape) != (1, rows, k)
            or tuple(output.shape) != (1, rows, heads * 64)
            or tuple(weight.shape) != (heads * 64, k)
        ):
            raise ValueError(
                f"{name} source geometry differs: input={tuple(activation.shape)}, "
                f"output={tuple(output.shape)}, weight={tuple(weight.shape)}"
            )
        positions = torch.arange(start, start + rows, dtype=torch.int64)[None, :]
        rotated = apply_rope(output.reshape(1, rows, heads, 64), positions)[0, :, 0, :].float().numpy()
        if not np.array_equal(rotated, source_k[start : start + rows]):
            raise ValueError(f"{name} projection and RoPE differ from full-head K operand")
        a = activation[0].float().contiguous()
        w = weight.float().contiguous()
        packed_a, a_code, a_policy = quantize(a, "mxu0_capped")
        packed_w, w_code, w_policy = quantize(w, "mxu0_capped")
        a_words = a.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
        if k == 720:
            a_words = np.pad(a_words, ((0, 0), (0, 16)))
            packed_a = np.pad(packed_a, ((0, 0), (0, 16)))
            packed_w = np.pad(packed_w[:64], ((0, 0), (0, 16)))
        else:
            packed_w = packed_w[:64]
        panel_count = (k + 31) // 32
        freq_exp = (2.0 / 64) * torch.arange(32, dtype=torch.float32)
        radians = positions[0, :, None].float() / (10000**freq_exp)[None, :]
        arrays.update(
            {
                f"{tag}_activation_bf16_words": a_words.reshape(rows, panel_count, 32).transpose(1, 0, 2).copy(),
                f"{tag}_activation_fp8": packed_a.reshape(rows, panel_count, 32).transpose(1, 0, 2).copy(),
                f"{tag}_weight_fp8": packed_w.reshape(64, panel_count, 32).transpose(1, 0, 2).copy(),
                f"{tag}_cos_bf16_words": torch.cos(radians).to(torch.bfloat16).view(torch.uint16).numpy().copy(),
                f"{tag}_sin_bf16_words": torch.sin(radians).to(torch.bfloat16).view(torch.uint16).numpy().copy(),
                f"{tag}_source_pre_rope_fp32": output[0, :, :64].float().numpy().copy(),
            }
        )
        policies[tag] = {
            "module": name,
            "full_mnk": [rows, heads * 64, k],
            "activation_e8m0_code": a_code,
            "weight_e8m0_code": w_code,
            "activation_policy": a_policy,
            "weight_policy": w_policy,
        }
    arrays["source_k_fp32"] = source_k
    arrays["source_k_fp8"] = source_k_fp8
    np.savez_compressed(args.out_npz, **arrays)
    receipt = {
        "schema": "merlin.smolvla_head0_all_k_projection_source.v1",
        "evidence": "pretrained_source_capture_not_device_execution",
        "checkpoint": head_receipt["checkpoint"],
        "checkpoint_revision": head_receipt["checkpoint_revision"],
        "checkpoint_safetensors_sha256": CHECKPOINT_SHA,
        "full_head_fixture_sha256": head_receipt["fixture_sha256"],
        "capture_stack": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "lerobot": importlib.metadata.version("lerobot"),
            "transformers": importlib.metadata.version("transformers"),
            "torchao": importlib.metadata.version("torchao"),
        },
        "source_rows": {"prefix": [0, 113], "expert": [113, 163]},
        "source_policies": policies,
        "k_output_e8m0_code": head_receipt["policies"]["kt"]["e8m0_code"],
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
            for name, value in arrays.items()
        },
        "generator_sha256": sha(Path(__file__).read_bytes()),
        "fixture_sha256": file_sha(args.out_npz),
    }
    args.out_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "fixture_sha256": receipt["fixture_sha256"],
                "policies": {
                    tag: [item["activation_e8m0_code"], item["weight_e8m0_code"]] for tag, item in policies.items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
