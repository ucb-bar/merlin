#!/usr/bin/env python3
"""Capture every layer-0 expert down output-channel tile from pinned BF16 weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import checked, sha

CHECKPOINT_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
KEY = "model.vlm_with_expert.lm_expert.layers.0.mlp.down_proj.weight"
HEADER_LENGTH = 73056
OFFSETS = [13095648, 16044768]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "first-fixture", "first-receipt", "torchao-source", "out", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.receipt.exists():
        parser.error("outputs must be fresh")
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA:
        raise ValueError("full pinned checkpoint SHA256 differs")
    with args.checkpoint.open("rb") as source:
        n = int.from_bytes(source.read(8), "little")
        if n != HEADER_LENGTH:
            raise ValueError("safetensors header length differs")
        header = source.read(n)
        metadata = json.loads(header)
        if metadata[KEY] != {"dtype": "BF16", "shape": [720, 2048], "data_offsets": OFFSETS}:
            raise ValueError("pinned down weight metadata differs")
        source.seek(8 + n + OFFSETS[0])
        raw = source.read(OFFSETS[1] - OFFSETS[0])
    if len(raw) != 720 * 2048 * 2:
        raise ValueError("source down weight bytes incomplete")
    spec = importlib.util.spec_from_file_location("atlas_torchao_direct", args.torchao_source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    bf16 = (
        torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().view(np.int16)).view(torch.bfloat16).reshape(720, 2048)
    )
    packed = module.atlas_fp8pack_tensor(bf16, 116).contiguous().view(torch.uint8).numpy().copy()
    panels = np.pad(packed, ((0, 16), (0, 0))).reshape(23, 32, 64, 32).transpose(0, 2, 1, 3).copy()
    first_receipt, first = checked(args.first_fixture, args.first_receipt, ".down_proj")
    if not np.array_equal(panels[0], first["weight_fp8"]):
        raise ValueError("full checkpoint first down output tile differs from earlier TorchAO fixture")
    if np.any(panels[22, :, 16:]):
        raise ValueError("down N720 tail rows not zero padded")
    admitted = {0, *range(8, 120), *range(136, 248)}
    if set(int(x) for x in np.unique(panels)) - admitted:
        raise ValueError("full down FP8 weights contain MXU0-inadmissible byte")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, weight_fp8=panels)
    receipt = {
        "schema": "smolvla.expert_full_down_weights.v1",
        "checkpoint": first_receipt["checkpoint"],
        "checkpoint_safetensors_sha256": CHECKPOINT_SHA,
        "safetensors_header_sha256": sha(header),
        "weight_key": KEY,
        "source_data_offsets": OFFSETS,
        "source_raw_sha256": sha(raw),
        "source_shape": [720, 2048],
        "tile_shape": [23, 64, 32, 32],
        "padded_output_channels": 736,
        "natural_output_channels": 720,
        "weight_e8m0_code": 116,
        "first_tile_fixture_sha256": first_receipt["fixture_sha256"],
        "first_tile_reproduced_byte_exact": True,
        "quantization": "model2mlir TorchAO Atlas BF16-first E4M3 pack; selected MXU0 finite-normal domain",
        "arrays": {
            "weight_fp8": {"shape": list(panels.shape), "dtype": str(panels.dtype), "sha256": sha(panels.tobytes())}
        },
        "fixture_sha256": sha(args.out.read_bytes()),
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "fixture_sha256": receipt["fixture_sha256"],
                "weight_fp8_sha256": receipt["arrays"]["weight_fp8"]["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
