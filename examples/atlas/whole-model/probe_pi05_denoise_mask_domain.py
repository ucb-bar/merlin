#!/usr/bin/env python3
"""Check the pinned OpenPI denoise mask's nonempty-row construction."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
from pathlib import Path

import torch
from probe_pi05_mask_semantics import source_sentinel

SPEC = Path(__file__).with_name("shape_contracts.json")


def _source_function(tree: ast.Module, name: str, *, owner: str | None = None):
    body = tree.body
    if owner is not None:
        cls = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
        body = cls.body
    return next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)


def _pinned_function(source: Path, node: ast.FunctionDef):
    scope = {"torch": torch}
    unit = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(unit, str(source), "exec"), scope)
    return scope[node.name]


def probe(source: Path) -> dict:
    contract = json.loads(SPEC.read_text())
    expected_sha = contract["openpi_source_sha256"]["models_pytorch/pi0_pytorch.py"]
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("OpenPI mask source differs from the pinned shape contract")
    tree = ast.parse(raw.decode())
    make_node = _source_function(tree, "make_att_2d_masks")
    prepare_node = _source_function(tree, "_prepare_attention_masks_4d", owner="PI0Pytorch")
    suffix_node = _source_function(tree, "embed_suffix", owner="PI0Pytorch")
    denoise_node = _source_function(tree, "denoise_step", owner="PI0Pytorch")
    source_checks = {
        "suffix_tokens_valid": "action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool"
        in ast.unparse(suffix_node),
        "suffix_attention_boundary": "att_masks += [1] + [0] * (self.config.action_horizon - 1)"
        in ast.unparse(suffix_node),
        "denoise_prefix_concat": "full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)"
        in ast.unparse(denoise_node),
        "denoise_suffix_mask_call": "suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)"
        in ast.unparse(denoise_node),
        "source_diagonal_rule": "cumsum[:, None, :] <= cumsum[:, :, None]" in ast.unparse(make_node),
        "source_pad_rule": "pad_masks[:, None, :] * pad_masks[:, :, None]" in ast.unparse(make_node),
    }
    if not all(source_checks.values()):
        raise ValueError("OpenPI denoise mask construction differs from the checked source")
    make_mask = _pinned_function(source, make_node)
    prepare = _pinned_function(source, prepare_node)
    sentinel = source_sentinel(source, expected_sha)
    pi = contract["pi05"]
    action = pi["action_horizon"]
    prefix = pi["images"] * pi["patches_per_image"] + pi["text_tokens"]
    suffix_pad = torch.ones((1, action), dtype=torch.bool)
    suffix_ar = torch.tensor([[1, *([0] * (action - 1))]], dtype=torch.float32)
    suffix = make_mask(suffix_pad, suffix_ar)
    if tuple(suffix.shape) != (1, action, action) or not bool(suffix.all()):
        raise ValueError("pinned suffix attention is not a fully valid action block")
    modes = {
        "all_prefix_padded": torch.zeros((1, prefix), dtype=torch.bool),
        "all_prefix_valid": torch.ones((1, prefix), dtype=torch.bool),
        "one_prefix_valid": torch.arange(prefix).eq(0).unsqueeze(0),
        "alternating_prefix_valid": torch.arange(prefix).remainder(2).eq(0).unsqueeze(0),
    }
    rows = []
    for name, prefix_pad in modes.items():
        prefix_view = prefix_pad[:, None, :].expand(1, action, prefix)
        full = torch.cat([prefix_view, suffix], dim=2)
        mask = prepare(None, full).to(torch.float32)
        keep = mask.eq(0.0)
        counts = keep.sum(dim=-1)
        diagonal = keep[0, 0, torch.arange(action), prefix + torch.arange(action)]
        codes = sorted(
            {f"0x{value & 0xFFFFFFFF:08x}" for value in mask.contiguous().view(torch.int32).unique().tolist()}
        )
        if (
            tuple(mask.shape) != (1, 1, action, prefix + action)
            or not bool(diagonal.all())
            or int(counts.min()) < action
            or not set(codes).issubset({"0x00000000", "0xff333332"})
            or "0x00000000" not in codes
        ):
            raise ValueError(
                f"pinned denoise mask violates the selected nonempty finite domain: "
                f"mode={name} shape={tuple(mask.shape)} minimum={int(counts.min())} "
                f"diagonal={bool(diagonal.all())} codes={codes}"
            )
        rows.append(
            {
                "prefix_pad_mode": name,
                "valid_prefix_tokens": int(prefix_pad.sum()),
                "minimum_allowed_columns_per_suffix_row": int(counts.min()),
                "maximum_allowed_columns_per_suffix_row": int(counts.max()),
                "suffix_diagonal_allowed": True,
                "f32_codes": codes,
            }
        )
    return {
        "schema": "merlin.pi05_denoise_mask_domain.v1",
        "openpi_commit": contract["sources"]["openpi_commit"],
        "openpi_source_sha256": expected_sha,
        "torch_version": torch.__version__,
        "action_horizon": action,
        "prefix_tokens": prefix,
        "mask_shape": [1, 1, action, prefix + action],
        "guaranteed_allowed_suffix_columns_per_row": action,
        "finite_sentinel_f32_bits": f"0x{struct.unpack('<I', struct.pack('<f', sentinel))[0]:08x}",
        "source_checks": source_checks,
        "prefix_modes": rows,
        "nonempty_row_reason": (
            "every suffix pad bit is true and suffix cumulative attention markers are all one, "
            "so all 50 suffix columns are kept in every suffix row for any prefix pad mask"
        ),
        "scope": "pinned mask construction and four variants; no model, NPU, or RTL execution",
        "model_execution": False,
        "source_layer_equivalence": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    report = probe(args.openpi_source / "src/openpi/models_pytorch/pi0_pytorch.py")
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "checked", "prefix_modes": len(report["prefix_modes"])}))


if __name__ == "__main__":
    main()
