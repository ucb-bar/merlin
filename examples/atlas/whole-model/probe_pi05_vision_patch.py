#!/usr/bin/env python3
"""Probe pi0.5 patch-embedding FP8 error on a public camera observation.

Uses official checkpoint weights and source image preprocessing. This one
observation is a reproducible sample, not a representative calibration set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ablate_operand_scales import sweep_scales
from PIL import Image
from probe_pi05_weight_quant import MANIFEST as CHECKPOINT_MANIFEST
from probe_pi05_weight_quant import NPU_REVISION, NPU_SHA256, SPEC, _metrics, _scale_code, _sha

OBSERVATION_MANIFEST = Path(__file__).with_name("pi05_public_observation.json")
IMAGE_TOOLS_SHA256 = "0f8fcb355288119e56acb56d550c1cc1f3a9edddceb0dc5b319f955943ef7767"


def _quant_record(original: torch.Tensor, encoded: torch.Tensor, restored: torch.Tensor, code: int) -> dict:
    scale = 2.0 ** (code - 127)
    return {
        "e8m0_code": code,
        "e8m0_scale": scale,
        "elements": original.numel(),
        "saturation_candidates": int((original.float().abs() / scale > 448).sum()),
        "flushed_nonzero": int(((original != 0) & (encoded == 0)).sum()),
        "error_after_unpack": _metrics(restored.float(), original.float()),
    }


def _export_matrix_operands(
    directory: Path,
    image_fp8: torch.Tensor,
    weight_fp8: torch.Tensor,
    bias: torch.Tensor,
    source_output: torch.Tensor,
    format_output: torch.Tensor,
    image_code: int,
    weight_code: int,
) -> dict:
    """Save verified one-image operands for a separate compiled-body run."""
    directory.mkdir(parents=True, exist_ok=False)
    image_bits = image_fp8.view(torch.uint8).float()
    patches = F.unfold(image_bits, kernel_size=14, stride=14).transpose(1, 2).contiguous().to(torch.uint8)
    if tuple(patches.shape) != (1, 256, 588):
        raise ValueError("source patch geometry changed")
    arrays = {
        "patches-e4m3.bin": patches.reshape(256, 588).numpy().tobytes(),
        "weights-e4m3.bin": weight_fp8.view(torch.uint8).reshape(1152, 588).numpy().tobytes(),
        "bias-f32.bin": bias.contiguous().numpy().tobytes(),
        "source-output-f32.bin": source_output.permute(0, 2, 3, 1).contiguous().numpy().tobytes(),
        "format-output-f32.bin": format_output.permute(0, 2, 3, 1).contiguous().numpy().tobytes(),
    }
    hashes = {}
    for name, payload in arrays.items():
        (directory / name).write_bytes(payload)
        hashes[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    manifest = {
        "schema": "merlin.pi05_patch_matrix_real_operands.v1",
        "scope": "one public camera image and pinned checkpoint; quantized body operands only",
        "matrix_shape": [256, 1152, 588],
        "matrix_operand_layout": "logical row-major E4M3 bits, before Atlas pair-half tiling",
        "output_layout": "row-major patch index × output channel f32, including source bias",
        "image_e8m0_code": image_code,
        "weight_e8m0_code": weight_code,
        "files": hashes,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"manifest_sha256": _sha(directory / "manifest.json"), "files": hashes}


def probe(args: argparse.Namespace) -> dict:
    observation = json.loads(OBSERVATION_MANIFEST.read_text())
    observation_receipt = json.loads(args.observation_receipt.read_text())
    if (
        observation_receipt["manifest_sha256"] != _sha(OBSERVATION_MANIFEST)
        or observation_receipt["dataset_revision"] != observation["dataset_revision"]
        or set(observation_receipt["verified_cameras"]) != {image["camera"] for image in observation["images"]}
        or not observation_receipt["normalization_asset_verified"]
    ):
        raise ValueError("complete pinned public observation receipt required")
    checkpoint = json.loads(CHECKPOINT_MANIFEST.read_text())
    checkpoint_receipt = json.loads(args.checkpoint_receipt.read_text())
    if (
        checkpoint_receipt["source_manifest_sha256"] != _sha(CHECKPOINT_MANIFEST)
        or not checkpoint_receipt["complete"]
        or set(checkpoint_receipt["verified_objects"]) != {row["name"] for row in checkpoint["objects"]}
    ):
        raise ValueError("complete pinned checkpoint receipt required")
    spec = json.loads(SPEC.read_text())
    for relative, expected in spec["openpi_source_sha256"].items():
        if _sha(args.openpi_source / "src/openpi" / relative) != expected:
            raise ValueError(f"OpenPI source differs from pinned contract: {relative}")
    if _sha(args.openpi_source / "src/openpi/shared/image_tools.py") != IMAGE_TOOLS_SHA256:
        raise ValueError("OpenPI image preprocessing differs from pinned source")
    for relative, expected in NPU_SHA256.items():
        if _sha(args.npu_model_source / relative) != expected:
            raise ValueError(f"npu_model source differs from pinned revision: {relative}")

    sys.path.insert(0, str(args.openpi_source / "src"))
    sys.path.insert(0, str(args.npu_model_source))
    from npu_model.configs.numerics import RtlNumerics
    from openpi.models.model import restore_params
    from openpi.shared.image_tools import resize_with_pad_torch

    camera = args.camera
    image_record = next((image for image in observation["images"] if image["camera"] == camera), None)
    if image_record is None:
        raise ValueError(f"camera absent from pinned observation: {camera}")
    image_path = args.observation / f"{camera}.image"
    if _sha(image_path) != image_record["sha256"]:
        raise ValueError("camera bytes differ from public observation manifest")
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape != (480, 640, 3):
        raise ValueError("public camera geometry differs from pinned row")
    torch.set_num_threads(1)
    image_tensor = torch.from_numpy(rgb.copy()).unsqueeze(0).float() / 255.0 * 2.0 - 1.0
    image_tensor = resize_with_pad_torch(image_tensor, 224, 224)
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.permute(0, 3, 1, 2).contiguous()
    if image_tensor.shape != (1, 3, 224, 224):
        raise ValueError("OpenPI source preprocessing differs from expected image geometry")

    params = restore_params(args.checkpoint / "params", restore_type=np.ndarray)
    kernel = np.asarray(params["PaliGemma"]["img"]["embedding"]["kernel"])
    bias = np.asarray(params["PaliGemma"]["img"]["embedding"]["bias"])
    if kernel.shape != (14, 14, 3, 1152) or bias.shape != (1152,) or kernel.dtype != np.float32:
        raise ValueError("pi0.5 patch embedding differs from pinned shape/dtype")
    if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
        raise ValueError("nonfinite patch-embedding parameters")
    weight = torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy())
    bias_tensor = torch.from_numpy(bias)
    source_output = F.conv2d(image_tensor, weight, bias_tensor, stride=14)
    image_bf16, weight_bf16 = image_tensor.to(torch.bfloat16), weight.to(torch.bfloat16)
    bf16_input_output = F.conv2d(image_bf16.float(), weight_bf16.float(), bias_tensor, stride=14)
    image_code, weight_code = _scale_code(image_bf16), _scale_code(weight_bf16)
    image_fp8 = RtlNumerics.to_fp8(image_bf16, image_code)
    weight_fp8 = RtlNumerics.to_fp8(weight_bf16, weight_code)
    image_restored = RtlNumerics.from_fp8(image_fp8, image_code)
    weight_restored = RtlNumerics.from_fp8(weight_fp8, weight_code)
    format_output = F.conv2d(image_restored.float(), weight_restored.float(), bias_tensor, stride=14)
    report = {
        "schema": "merlin.atlas_pi05_public_vision_format_probe.v1",
        "checkpoint_manifest_sha256": _sha(CHECKPOINT_MANIFEST),
        "checkpoint_receipt_sha256": _sha(args.checkpoint_receipt),
        "observation_manifest_sha256": _sha(OBSERVATION_MANIFEST),
        "observation_receipt_sha256": _sha(args.observation_receipt),
        "dataset_revision": observation["dataset_revision"],
        "row_index": observation["row_index"],
        "camera": camera,
        "camera_sha256": image_record["sha256"],
        "openpi_commit": spec["sources"]["openpi_commit"],
        "npu_model_revision": NPU_REVISION,
        "source_weight_shape": list(weight.shape),
        "source_weight_sha256": hashlib.sha256(kernel.tobytes()).hexdigest(),
        "preprocessed_image_shape": list(image_tensor.shape),
        "image_quantization": _quant_record(image_bf16, image_fp8, image_restored, image_code),
        "weight_quantization": _quant_record(weight_bf16, weight_fp8, weight_restored, weight_code),
        "source_output_sha256": hashlib.sha256(source_output.numpy().tobytes()).hexdigest(),
        "bf16_input_output_error": _metrics(bf16_input_output, source_output),
        "format_only_output_error": _metrics(format_output, source_output),
        "numeric_scope": "one public camera and real checkpoint patch-convolution weight; ideal f32 convolution",
        "representative_calibration": False,
        "compiled_atlas_kernel": False,
        "model_execution": False,
    }
    if args.matrix_operands_dir is not None:
        if args.matrix_scale_variants:
            args.matrix_operands_dir.mkdir(parents=True, exist_ok=False)
            variants = (
                ("baseline", 0, 0),
                ("activation-minus1", -1, 0),
                ("activation-plus1", 1, 0),
                ("weight-minus1", 0, -1),
                ("weight-plus1", 0, 1),
            )
            records = []
            for name, image_offset, weight_offset in variants:
                selected_image_code = image_code + image_offset
                selected_weight_code = weight_code + weight_offset
                selected_image_fp8 = RtlNumerics.to_fp8(image_bf16, selected_image_code)
                selected_weight_fp8 = RtlNumerics.to_fp8(weight_bf16, selected_weight_code)
                selected_format_output = F.conv2d(
                    RtlNumerics.from_fp8(selected_image_fp8, selected_image_code).float(),
                    RtlNumerics.from_fp8(selected_weight_fp8, selected_weight_code).float(),
                    bias_tensor,
                    stride=14,
                )
                export = _export_matrix_operands(
                    args.matrix_operands_dir / name,
                    selected_image_fp8,
                    selected_weight_fp8,
                    bias_tensor,
                    source_output,
                    selected_format_output,
                    selected_image_code,
                    selected_weight_code,
                )
                records.append(
                    {
                        "name": name,
                        "image_offset": image_offset,
                        "weight_offset": weight_offset,
                        "image_e8m0_code": selected_image_code,
                        "weight_e8m0_code": selected_weight_code,
                        "manifest_sha256": export["manifest_sha256"],
                        "format_only_output_error": _metrics(selected_format_output, source_output),
                    }
                )
            report["matrix_scale_variants"] = records
        else:
            report["matrix_operands"] = _export_matrix_operands(
                args.matrix_operands_dir,
                image_fp8,
                weight_fp8,
                bias_tensor,
                source_output,
                format_output,
                image_code,
                weight_code,
            )
    if args.scale_ablation:
        report["scale_ablation"] = {
            "axis": "E8M0 exponent offset, one operand at a time",
            "baseline_selection": "smallest power-of-two scale with max(abs(operand))/scale <= 448",
            "output_arithmetic": "ideal f32 convolution and bias after RTL FP8 pack/unpack",
            "rows": sweep_scales(
                activation=image_bf16,
                weight=weight_bf16,
                activation_code=image_code,
                weight_code=weight_code,
                source_output=source_output,
                compute=lambda a, w: F.conv2d(a, w, bias_tensor, stride=14),
                metrics=_metrics,
                numerics=RtlNumerics,
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-receipt", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--observation-receipt", type=Path, required=True)
    parser.add_argument("--camera", default="cam_high")
    parser.add_argument("--openpi-source", type=Path, required=True)
    parser.add_argument("--npu-model-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale-ablation", action="store_true")
    parser.add_argument("--matrix-operands-dir", type=Path)
    parser.add_argument("--matrix-scale-variants", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    if args.matrix_scale_variants and args.matrix_operands_dir is None:
        parser.error("matrix scale variants require --matrix-operands-dir")
    report = probe(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
