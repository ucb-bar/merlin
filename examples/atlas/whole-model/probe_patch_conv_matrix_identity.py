#!/usr/bin/env python3
"""Check the source-level nonoverlapping SigLIP patch-conv matrix identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def probe(source: Path, contract: Path) -> dict:
    spec = json.loads(contract.read_text())
    expected = spec["openpi_source_sha256"]["models_pytorch/transformers_replace/models/siglip/modeling_siglip.py"]
    if digest(source.read_bytes()) != expected:
        raise ValueError("OpenPI SigLIP source differs from the pinned shape contract")
    if not torch.__version__.startswith("2.7.1"):
        raise ValueError("this probe needs the pinned OpenPI Torch 2.7.1")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(20261106)
    image = torch.randn((1, 3, 224, 224), generator=generator)
    weight = torch.randn((1152, 3, 14, 14), generator=generator) * 0.02
    bias = torch.randn((1152,), generator=generator) * 0.02
    with torch.no_grad():
        source_result = F.conv2d(image, weight, bias, stride=14, padding=0)
        patches = F.unfold(image, kernel_size=14, stride=14).transpose(1, 2)
        matrix_result = (patches @ weight.reshape(1152, -1).T + bias).transpose(1, 2).reshape_as(source_result)
        error = (source_result - matrix_result).abs()
        maximum = error.max().item()
        rms = torch.sqrt((error * error).mean()).item()
    if tuple(patches.shape) != (1, 256, 588) or maximum > 1e-4:
        raise ValueError("source patch convolution and matrix decomposition diverged")
    return {
        "schema": "merlin.pi05_patch_conv_matrix_identity.v1",
        "openpi_commit": spec["sources"]["openpi_commit"],
        "siglip_source_sha256": expected,
        "torch_version": torch.__version__,
        "seed": 20261106,
        "image_shape": list(image.shape),
        "weight_shape": list(weight.shape),
        "bias_shape": list(bias.shape),
        "patch_matrix_shape": list(patches.shape),
        "output_shape": list(source_result.shape),
        "source_output_sha256": digest(source_result.numpy().tobytes()),
        "matrix_output_sha256": digest(matrix_result.numpy().tobytes()),
        "max_abs_error_f32": maximum,
        "rms_error_f32": rms,
        "input_image_bytes_f32": image.numel() * 4,
        "unfolded_patch_bytes_f32": patches.numel() * 4,
        "weight_bytes_f32": weight.numel() * 4,
        "output_bytes_f32": source_result.numel() * 4,
        "scope": "source-level FP32 algebraic probe with seeded weights; no Atlas execution or checkpoint accuracy",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("shape_contracts.json"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    source = args.openpi_source / "src/openpi/models_pytorch/transformers_replace/models/siglip/modeling_siglip.py"
    report = probe(source, args.contract)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"matrix_shape": report["patch_matrix_shape"], "max_abs_error_f32": report["max_abs_error_f32"]}))


if __name__ == "__main__":
    main()
