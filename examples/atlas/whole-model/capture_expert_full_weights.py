#!/usr/bin/env python3
"""Capture all 64 pretrained gate/up FP8 output tiles from pinned BF16 ranges."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import checked, sha

HEADER_LENGTH = 73056
CHECKPOINT_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
PREFIX = "model.vlm_with_expert.lm_expert.layers.0.mlp."
EXPECTED = {"gate_proj.weight": [16044768, 18993888], "up_proj.weight": [18993888, 21943008]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "header",
        "gate-rows",
        "up-rows",
        "gate64-fixture",
        "gate64-receipt",
        "up1-fixture",
        "up1-receipt",
        "up2-fixture",
        "up2-receipt",
        "torchao-source",
        "out",
        "receipt",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.receipt.exists():
        parser.error("outputs must be fresh")
    header = args.header.read_bytes()
    if len(header) != HEADER_LENGTH:
        raise ValueError("pinned safetensors header length differs")
    metadata = json.loads(header)
    for name, offsets in EXPECTED.items():
        if metadata[PREFIX + name] != {"dtype": "BF16", "shape": [2048, 720], "data_offsets": offsets}:
            raise ValueError(f"pinned {name} metadata differs")
    gr, g = checked(args.gate64_fixture, args.gate64_receipt, ".gate_proj")
    u1r, u1 = checked(args.up1_fixture, args.up1_receipt, ".up_proj")
    u2r, u2 = checked(args.up2_fixture, args.up2_receipt, ".up_proj")
    if (gr["weight_e8m0_code"], u1r["weight_e8m0_code"], u2r["weight_e8m0_code"]) != (116, 116, 116):
        raise ValueError("source fixture E8M0 weight code differs")
    spec = importlib.util.spec_from_file_location("atlas_torchao_direct", args.torchao_source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    arrays = {}
    source_hashes = {}
    admitted = {0, *range(8, 120), *range(136, 248)}
    for short, path in (("gate", args.gate_rows), ("up", args.up_rows)):
        raw = path.read_bytes()
        if len(raw) != 2048 * 720 * 2:
            raise ValueError(f"{short} range length differs")
        source_hashes[short] = sha(raw)
        bf16 = (
            torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().view(np.int16))
            .view(torch.bfloat16)
            .reshape(2048, 720)
        )
        quantized = module.atlas_fp8pack_tensor(bf16, 116).contiguous().view(torch.uint8).numpy().copy()
        panels = np.pad(quantized, ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3).copy()
        if set(int(x) for x in np.unique(panels)) - admitted:
            raise ValueError(f"{short} full weights contain MXU0-inadmissible code")
        arrays[short + "_weight_fp8"] = panels
    if (
        not np.array_equal(arrays["gate_weight_fp8"][:2], g["weight_fp8"])
        or not np.array_equal(arrays["up_weight_fp8"][0], u1["weight_fp8"])
        or not np.array_equal(arrays["up_weight_fp8"][1], u2["weight_fp8"])
    ):
        raise ValueError("full range does not reproduce source-captured initial gate/up tiles")
    np.savez_compressed(args.out, **arrays)
    receipt = {
        "schema": "smolvla.expert_full_gate_up_weights.v1",
        "checkpoint": gr["checkpoint"],
        "checkpoint_safetensors_sha256_metadata": CHECKPOINT_SHA,
        "safetensors_header_sha256": sha(header),
        "weight_keys": {short: PREFIX + short + "_proj.weight" for short in ("gate", "up")},
        "byte_ranges_inclusive": {"gate": [16117832, 19066951], "up": [19066952, 22016071]},
        "source_raw_sha256": source_hashes,
        "initial_fixture_sha256": {
            "gate64": gr["fixture_sha256"],
            "up1": u1r["fixture_sha256"],
            "up2": u2r["fixture_sha256"],
        },
        "initial_tiles_reproduced_byte_exact": True,
        "weight_e8m0_code": 116,
        "quantization": "model2mlir TorchAO Atlas BF16-first E4M3 pack, selected MXU0 finite-normal domain",
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
            for name, value in arrays.items()
        },
        "fixture_sha256": sha(args.out.read_bytes()),
        "source_delivery": "HTTP byte ranges at pinned revision; complete 906 MB checkpoint not rehashed locally",
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"fixture_sha256": receipt["fixture_sha256"], "source_raw_sha256": source_hashes}))


if __name__ == "__main__":
    main()
