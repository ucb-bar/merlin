#!/usr/bin/env python3
"""Capture coherent source V projections for every head-0 attention key."""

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
from torch import nn

PREFIX = "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.v_proj"
EXPERT = "vlm_with_expert.lm_expert.layers.0.self_attn.v_proj"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--full-head-npz", type=Path, required=True)
    parser.add_argument("--full-head-receipt", type=Path, required=True)
    parser.add_argument("--old-v-npz", type=Path, required=True)
    parser.add_argument("--old-v-receipt", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.out_npz.exists() or args.out_receipt.exists():
        parser.error("capture outputs must be fresh")
    if file_sha(args.checkpoint_dir / "model.safetensors") != CHECKPOINT_SHA:
        raise ValueError("wrong full pretrained checkpoint")
    head_receipt = json.loads(args.full_head_receipt.read_text())
    old_receipt = json.loads(args.old_v_receipt.read_text())
    if (
        head_receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1"
        or head_receipt["checkpoint_safetensors_sha256"] != CHECKPOINT_SHA
        or file_sha(args.full_head_npz) != head_receipt["fixture_sha256"]
        or old_receipt["full_head_fixture_sha256"] != head_receipt["fixture_sha256"]
        or file_sha(args.old_v_npz) != old_receipt["fixture_sha256"]
    ):
        raise ValueError("pinned source fixture contract differs")
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    loader._MODEL_ID = str(args.checkpoint_dir.resolve())
    torch.manual_seed(0)
    torch.set_num_threads(8)
    capture, _ = loader.get_model_and_inputs()
    modules = dict(capture.model.named_modules())
    observed = {name: {"input": [], "output": []} for name in (PREFIX, EXPERT)}
    hooks = []
    for name in (PREFIX, EXPERT):
        module = modules[name]
        if not isinstance(module, nn.Linear) or module.bias is not None:
            raise ValueError(f"{name} is not bias-free Linear")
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
        source_v = f["v_source_fp32"][:, :64].copy()
        source_v_fp8 = f["v_fp8"][:, :64].copy()
    if source_v.shape != (163, 64) or source_v_fp8.shape != (163, 64):
        raise ValueError("wrong full-head V operand shape")
    arrays = {}
    policies = {}
    for tag, name, rows, k, start in (
        ("prefix", PREFIX, 113, 960, 0),
        ("expert", EXPERT, 50, 720, 113),
    ):
        seen = observed[name]
        if len(seen["input"]) != 1 or len(seen["output"]) != 1:
            raise ValueError(f"{name} must execute once")
        activation, output = seen["input"][0], seen["output"][0]
        weight = modules[name].weight.detach().cpu()
        if (
            tuple(activation.shape) != (1, rows, k)
            or tuple(output.shape) != (1, rows, 320)
            or tuple(weight.shape) != (320, k)
        ):
            raise ValueError(f"{name} geometry differs")
        if not np.array_equal(output[0, :, :64].float().numpy(), source_v[start : start + rows]):
            raise ValueError(f"{name} V output differs from full-head PV operand")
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
        panels = (k + 31) // 32
        arrays.update(
            {
                f"{tag}_activation_bf16_words": a_words.reshape(rows, panels, 32).transpose(1, 0, 2).copy(),
                f"{tag}_activation_fp8": packed_a.reshape(rows, panels, 32).transpose(1, 0, 2).copy(),
                f"{tag}_weight_fp8": packed_w.reshape(64, panels, 32).transpose(1, 0, 2).copy(),
                f"{tag}_source_v_fp32": output[0, :, :64].float().numpy().copy(),
            }
        )
        policies[tag] = {
            "module": name,
            "full_mnk": [rows, 320, k],
            "activation_e8m0_code": a_code,
            "weight_e8m0_code": w_code,
            "activation_policy": a_policy,
            "weight_policy": w_policy,
        }
    with np.load(args.old_v_npz, allow_pickle=False) as f:
        if not all(
            (
                np.array_equal(arrays["prefix_activation_bf16_words"][:, :32], f["activation_bf16_words"]),
                np.array_equal(arrays["prefix_activation_fp8"][:, :32], f["activation_fp8"]),
                np.array_equal(arrays["prefix_weight_fp8"][:, :32], f["weight_fp8"]),
                np.array_equal(arrays["prefix_source_v_fp32"][:32, :32], f["source_v_fp32"]),
            )
        ):
            raise ValueError("new V source does not reproduce old V0 bytes")
    arrays["source_v_fp32"] = source_v
    arrays["source_v_fp8"] = source_v_fp8
    np.savez_compressed(args.out_npz, **arrays)
    receipt = {
        "schema": "merlin.smolvla_head0_all_v_projection_source.v1",
        "evidence": "pretrained_source_capture_not_device_execution",
        "checkpoint": head_receipt["checkpoint"],
        "checkpoint_revision": head_receipt["checkpoint_revision"],
        "checkpoint_safetensors_sha256": CHECKPOINT_SHA,
        "full_head_fixture_sha256": head_receipt["fixture_sha256"],
        "old_v_fixture_sha256": old_receipt["fixture_sha256"],
        "capture_stack": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "lerobot": importlib.metadata.version("lerobot"),
            "transformers": importlib.metadata.version("transformers"),
            "torchao": importlib.metadata.version("torchao"),
        },
        "source_rows": {"prefix": [0, 113], "expert": [113, 163]},
        "source_policies": policies,
        "v_output_e8m0_code": head_receipt["policies"]["v"]["e8m0_code"],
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
