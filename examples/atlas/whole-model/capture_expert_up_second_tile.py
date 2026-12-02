#!/usr/bin/env python3
"""Capture the pinned checkpoint's second pretrained up output tile."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import checked, sha

WEIGHT_KEY = "model.vlm_with_expert.lm_expert.layers.0.mlp.up_proj.weight"
HEADER_LENGTH = 73056
CHECKPOINT_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "header",
        "first-rows",
        "second-rows",
        "first-fixture",
        "first-receipt",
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
        raise ValueError("unexpected pinned safetensors header length")
    metadata = json.loads(header)
    selected = metadata[WEIGHT_KEY]
    if selected != {"dtype": "BF16", "shape": [2048, 720], "data_offsets": [18993888, 21943008]}:
        raise ValueError("pinned up weight metadata changed")
    first, second = args.first_rows.read_bytes(), args.second_rows.read_bytes()
    if len(first) != 46080 or len(second) != 46080:
        raise ValueError("up weight byte range is not 32 x 720 BF16")
    spec = importlib.util.spec_from_file_location("atlas_torchao_direct", args.torchao_source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    receipt0, fixture0 = checked(args.first_fixture, args.first_receipt, ".up_proj")
    if receipt0["weight_e8m0_code"] != 116:
        raise ValueError("first up tile uses another E8M0 code")

    def pack(raw: bytes) -> np.ndarray:
        source = (
            torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().view(np.int16))
            .view(torch.bfloat16)
            .reshape(32, 720)
        )
        packed = module.atlas_fp8pack_tensor(source, 116).contiguous().view(torch.uint8).numpy().copy()
        return np.pad(packed, ((0, 0), (0, 16))).reshape(32, 23, 32).transpose(1, 0, 2).copy()

    if not np.array_equal(pack(first), fixture0["weight_fp8"]):
        raise ValueError("ranged checkpoint first up tile differs from committed TorchAO fixture")
    packed_second = pack(second)
    admitted = {0, *range(8, 120), *range(136, 248)}
    if set(int(x) for x in np.unique(packed_second)) - admitted:
        raise ValueError("second up tile contains MXU0-inadmissible FP8 codes")
    bf16_second = np.frombuffer(second, dtype="<u2").copy().reshape(32, 720)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, weight_fp8=packed_second, source_weight_bf16_words=bf16_second)
    arrays = {"weight_fp8": packed_second, "source_weight_bf16_words": bf16_second}
    result = {
        "schema": "smolvla.expert_up_second_tile.v1",
        "checkpoint": receipt0["checkpoint"],
        "checkpoint_safetensors_sha256": CHECKPOINT_SHA,
        "safetensors_header_sha256": sha(header),
        "weight_key": WEIGHT_KEY,
        "module": "vlm_with_expert.lm_expert.layers.0.mlp.up_proj",
        "data_offsets": selected["data_offsets"],
        "range_start": 19113032,
        "range_end_inclusive": 19159111,
        "source_rows_sha256": sha(second),
        "first_rows_sha256": sha(first),
        "first_tile_fixture_sha256": receipt0["fixture_sha256"],
        "first_tile_torchao_exact_match": True,
        "weight_e8m0_code": 116,
        "quantization": "model2mlir TorchAO Atlas E4M3 BF16-first pack, selected finite MXU0 domain",
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
            for name, value in arrays.items()
        },
        "fixture_sha256": sha(args.out.read_bytes()),
        "source_delivery": "HTTP byte ranges of pinned safetensors; complete checkpoint hash is repository metadata and was not rehashed locally",
    }
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"fixture_sha256": result["fixture_sha256"], "weight_fp8_sha256": result["arrays"]["weight_fp8"]["sha256"]}
        )
    )


if __name__ == "__main__":
    main()
