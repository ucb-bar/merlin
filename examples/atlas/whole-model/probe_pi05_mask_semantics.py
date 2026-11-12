#!/usr/bin/env python3
"""Pin the OpenPI π₀.₅ additive attention mask and its fully masked result."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
from pathlib import Path

import torch


def source_sentinel(source: Path, expected_sha256: str) -> float:
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("OpenPI PyTorch source differs from the pinned shape contract")
    tree = ast.parse(raw.decode())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PI0Pytorch")
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_prepare_attention_masks_4d"
    )
    returned = next(node.value for node in method.body if isinstance(node, ast.Return))
    if (
        not isinstance(returned, ast.Call)
        or not isinstance(returned.func, ast.Attribute)
        or returned.func.attr != "where"
        or len(returned.args) != 3
        or not isinstance(returned.args[1], ast.Constant)
        or returned.args[1].value != 0.0
    ):
        raise ValueError("pinned mask construction no longer has a zero/negative-sentinel where")
    return ast.literal_eval(returned.args[2])


def probe(source: Path, contract: Path) -> dict:
    pinned = json.loads(contract.read_text())
    expected = pinned["openpi_source_sha256"]["models_pytorch/pi0_pytorch.py"]
    sentinel = source_sentinel(source, expected)
    keep = torch.tensor([[[False, False], [True, False]]], dtype=torch.bool)
    mask = torch.where(keep[:, None, :, :], 0.0, sentinel).to(torch.float32)
    scores = torch.tensor([[[[1.0, -2.0], [1.0, -2.0]]]], dtype=torch.float32)
    masked_scores = scores + mask
    row_max = masked_scores.amax(dim=-1)
    result = torch.nn.functional.softmax(masked_scores, dim=-1, dtype=torch.float32)
    if (
        not torch.isfinite(mask).all()
        or torch.isneginf(row_max).any()
        or result[0, 0, 0].tolist() != [0.5, 0.5]
        or result[0, 0, 1].tolist() != [1.0, 0.0]
    ):
        raise ValueError("pinned finite-mask example changed numerical behavior")
    return {
        "schema": "merlin.pi05_mask_semantics_probe.v1",
        "openpi_commit": pinned["sources"]["openpi_commit"],
        "openpi_source_sha256": expected,
        "torch_version": torch.__version__,
        "mask_sentinel_decimal": sentinel,
        "mask_sentinel_f32_bits": f"0x{struct.unpack('<I', struct.pack('<f', sentinel))[0]:08x}",
        "mask_values_f32_bits": ["0x00000000", f"0x{struct.unpack('<I', struct.pack('<f', sentinel))[0]:08x}"],
        "all_masked_row_softmax_f32": result[0, 0, 0].tolist(),
        "partly_masked_row_softmax_f32": result[0, 0, 1].tolist(),
        "guard_max_equals_negative_infinity": bool(torch.isneginf(row_max).any()),
        "scope": "two small source-mask examples; not an Atlas attention or model accuracy result",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("shape_contracts.json"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    source = args.openpi_source / "src/openpi/models_pytorch/pi0_pytorch.py"
    report = probe(source, args.contract)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
