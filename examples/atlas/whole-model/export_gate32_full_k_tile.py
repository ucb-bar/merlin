#!/usr/bin/env python3
"""Capture one source-derived pretrained SmolVLA gate M32/N32/K720 tile."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

MODULE = "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"
CHECKPOINT = "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2mlir-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--reference-panel", type=Path, required=True)
    parser.add_argument("--reference-full-k-tile", type=Path)
    parser.add_argument("--reference-n128", type=Path)
    parser.add_argument("--n-tiles", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--full-layer", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    sys.path.insert(0, str(args.model2mlir_root))
    sys.path.insert(0, str(args.model2mlir_root / "workloads/smolvla"))
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"

    import loader
    import torch
    from m2m.capture.atlas_torchao import AtlasE8M0Linear, apply_atlas_e8m0_linear, atlas_fp8pack_tensor
    from torch import nn

    if not (args.checkpoint_dir / "model.safetensors").is_file() or not (args.checkpoint_dir / "config.json").is_file():
        raise FileNotFoundError("pinned local checkpoint needs model.safetensors and config.json")
    loader._MODEL_ID = str(args.checkpoint_dir.resolve())
    torch.manual_seed(0)
    torch.set_num_threads(8)
    capture, _ = loader.get_model_and_inputs()
    module = dict(capture.model.named_modules())[MODULE]
    if not isinstance(module, nn.Linear) or module.in_features != 720 or module.out_features != 2048:
        raise ValueError("wrong pretrained gate module")
    activations: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    pre_hook = module.register_forward_pre_hook(lambda _module, inputs: activations.append(inputs[0].detach().cpu()))
    post_hook = module.register_forward_hook(lambda _module, _inputs, output: outputs.append(output.detach().cpu()))
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        pre_hook.remove()
        post_hook.remove()
    if len(activations) != 1 or len(outputs) != 1 or tuple(activations[0].shape) != (1, 50, 720):
        raise ValueError("pretrained gate was not observed exactly once")

    source = activations[0].reshape(50, 720)[: 50 if args.full_layer else 32].float().contiguous()
    n_tiles = 64 if args.full_layer else args.n_tiles
    n_columns = 32 * n_tiles
    weight = module.weight.detach().cpu().float()[:n_columns].contiguous()
    bias = None if module.bias is None else module.bias.detach().cpu().float()[:n_columns].contiguous()
    wrapper = nn.Module()
    wrapper.proj = module
    wrapper = apply_atlas_e8m0_linear(wrapper, {"proj": [122, 116]})
    if not isinstance(wrapper.proj, AtlasE8M0Linear):
        raise TypeError("TorchAO did not install the Atlas FP8 wrapper")
    packed_a = atlas_fp8pack_tensor(source, 122).contiguous().view(torch.uint8).numpy()
    packed_w = wrapper.proj.weight_fp8[:n_columns].contiguous().view(torch.uint8).cpu().numpy()
    source_bf16 = source.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    weight_bf16 = weight.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()

    with np.load(args.reference_panel, allow_pickle=False) as prior:
        for name, observed in (
            ("activation_fp8", packed_a[:32, :32]),
            ("weight_fp8", packed_w[:32, :32]),
            ("source_activation_bf16_words", source_bf16[:32, :32]),
        ):
            if not np.array_equal(observed, prior[name]):
                raise ValueError(f"first K32 panel differs from pinned {name}")

    # K is padded from 720 to 736; the final 16 columns are true zero bytes.
    def panelize(array: np.ndarray, dtype: np.dtype, outer_tiles: int) -> np.ndarray:
        padded = np.zeros((outer_tiles * 32, 736), dtype=dtype)
        padded[: array.shape[0], :720] = array
        result = padded.reshape(outer_tiles, 32, 23, 32).transpose(0, 2, 1, 3).copy()
        return result[0] if outer_tiles == 1 else result

    arrays = {
        "source_activation_bf16_words": panelize(source_bf16, np.dtype("uint16"), 2 if args.full_layer else 1),
        "source_weight_bf16_words": panelize(weight_bf16, np.dtype("uint16"), n_tiles),
        "activation_fp8": panelize(packed_a, np.dtype("uint8"), 2 if args.full_layer else 1),
        "weight_fp8": panelize(packed_w, np.dtype("uint8"), n_tiles),
        "source_output_float32": outputs[0]
        .reshape(50, 2048)[: 50 if args.full_layer else 32, :n_columns]
        .float()
        .numpy()
        .copy(),
    }
    if bias is not None:
        arrays["bias_float32"] = bias.numpy().copy()
    if n_tiles > 1:
        if args.reference_full_k_tile is None:
            parser.error("N64 capture requires the exact N32 full-K fixture")
        with np.load(args.reference_full_k_tile, allow_pickle=False) as prior_full:
            for name, observed in (
                (
                    "source_activation_bf16_words",
                    arrays["source_activation_bf16_words"][0]
                    if args.full_layer
                    else arrays["source_activation_bf16_words"],
                ),
                ("activation_fp8", arrays["activation_fp8"][0] if args.full_layer else arrays["activation_fp8"]),
                ("source_weight_bf16_words", arrays["source_weight_bf16_words"][0]),
                ("weight_fp8", arrays["weight_fp8"][0]),
            ):
                if not np.array_equal(observed, prior_full[name]):
                    raise ValueError(f"wider-N first tile differs from pinned full-K {name}")
    if args.full_layer:
        if args.reference_n128 is None:
            parser.error("full-layer capture requires the pinned N128 fixture")
        with np.load(args.reference_n128, allow_pickle=False) as prior_n128:
            for name, observed in (
                ("source_activation_bf16_words", arrays["source_activation_bf16_words"][0]),
                ("activation_fp8", arrays["activation_fp8"][0]),
                ("source_weight_bf16_words", arrays["source_weight_bf16_words"][:4]),
                ("weight_fp8", arrays["weight_fp8"][:4]),
            ):
                if not np.array_equal(observed, prior_n128[name]):
                    raise ValueError(f"full-layer prefix differs from pinned N128 {name}")
    args.out_dir.mkdir(parents=True)
    fixture = args.out_dir / "tile.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_gate_full_layer.v1"
        if args.full_layer
        else f"smolvla.atlas_gate{n_columns}_full_k_tile.v1",
        "checkpoint": CHECKPOINT,
        "checkpoint_safetensors_sha256": file_sha(args.checkpoint_dir / "model.safetensors"),
        "checkpoint_config_sha256": file_sha(args.checkpoint_dir / "config.json"),
        "module": MODULE,
        "full_mnk": [50, 2048, 720],
        "tile_mnk": [50 if args.full_layer else 32, n_columns, 720],
        "n_tiles": n_tiles,
        "padded_m": 64 if args.full_layer else 32,
        "padded_k": 736,
        "k_panels": 23,
        "activation_e8m0_code": 122,
        "weight_e8m0_code": 116,
        "bias_present": bias is not None,
        "reference_panel_sha256": sha(args.reference_panel.read_bytes()),
        "reference_full_k_tile_sha256": (
            sha(args.reference_full_k_tile.read_bytes()) if args.reference_full_k_tile is not None else None
        ),
        "reference_n128_sha256": sha(args.reference_n128.read_bytes()) if args.reference_n128 is not None else None,
        "fixture_sha256": sha(fixture.read_bytes()),
        "arrays": {
            name: {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": sha(array.tobytes())}
            for name, array in arrays.items()
        },
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"bias_present": receipt["bias_present"], "fixture_sha256": receipt["fixture_sha256"]}))


if __name__ == "__main__":
    main()
