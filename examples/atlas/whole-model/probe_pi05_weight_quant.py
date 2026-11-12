#!/usr/bin/env python3
"""Probe Atlas FP8 format error on one real pi0.5 projection weight.

The activation is seeded synthetic data. This is an isolated layer-format
probe, not representative-input calibration or a compiled Atlas execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from ablate_operand_scales import sweep_scales

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "pi05_checkpoint_manifest.json"
SPEC = HERE / "shape_contracts.json"
NPU_SHA256 = {
    "npu_model/configs/numerics.py": "73ac1762b8065c9b6ae8a8126bc623e8935c8111d5011f36041ca7c2c7a545d4",
    "npu_model/configs/rtl_math.py": "ba3e207c471e4e0f4ceb1aa5f1279ebfb174a07182f76c46dc47c301f9327797",
}
NPU_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scale_code(value: torch.Tensor) -> int:
    maximum = float(value.abs().amax())
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("scale selection needs finite nonzero tensor")
    exponent = math.ceil(math.log2(maximum / 448.0))
    code = 127 + exponent
    if not 0 <= code <= 254:
        raise ValueError("required E8M0 scale exponent is unrepresentable")
    return code


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    delta = (actual.float() - expected.float()).abs()
    denom = expected.float().abs().clamp_min(1e-6)
    return {
        "max_abs": float(delta.amax()),
        "mean_abs": float(delta.mean()),
        "rms": float(torch.sqrt(torch.mean(delta.square()))),
        "max_rel_floor_1e_6": float((delta / denom).amax()),
    }


def probe(args: argparse.Namespace) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    receipt = json.loads(args.checkpoint_receipt.read_text())
    if (
        receipt["source_manifest_sha256"] != _sha(MANIFEST)
        or not receipt["complete"]
        or set(receipt["verified_objects"]) != {row["name"] for row in manifest["objects"]}
        or receipt["verified_bytes"] != sum(int(row["size"]) for row in manifest["objects"])
    ):
        raise ValueError("complete generation-pinned checkpoint verification receipt required")
    spec = json.loads(SPEC.read_text())
    for relative, expected in spec["openpi_source_sha256"].items():
        if _sha(args.openpi_source / "src/openpi" / relative) != expected:
            raise ValueError(f"OpenPI source differs from pinned contract: {relative}")
    for relative, expected in NPU_SHA256.items():
        if _sha(args.npu_model_source / relative) != expected:
            raise ValueError(f"npu_model source differs from pinned revision: {relative}")

    sys.path.insert(0, str(args.openpi_source / "src"))
    sys.path.insert(0, str(args.npu_model_source))
    from npu_model.configs.numerics import RtlNumerics
    from openpi.models.model import restore_params

    params = restore_params(args.checkpoint / "params", restore_type=np.ndarray)
    kernel = np.asarray(params["action_in_proj"]["kernel"])
    bias = np.asarray(params["action_in_proj"]["bias"])
    if kernel.shape != (32, 1024) or bias.shape != (1024,) or kernel.dtype != np.float32:
        raise ValueError("pi0.5 action projection differs from pinned expected shape/dtype")
    if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
        raise ValueError("nonfinite projection parameters")
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(7)
    activation = torch.randn((1, 32), generator=generator, dtype=torch.float32)
    weight = torch.from_numpy(kernel)
    bias_tensor = torch.from_numpy(bias)
    source_output = activation @ weight + bias_tensor

    activation_bf16 = activation.to(torch.bfloat16)
    weight_bf16 = weight.to(torch.bfloat16)
    a_code, w_code = _scale_code(activation_bf16), _scale_code(weight_bf16)
    a_scale, w_scale = math.ldexp(1.0, a_code - 127), math.ldexp(1.0, w_code - 127)
    a_fp8 = RtlNumerics.to_fp8(activation_bf16, a_code)
    w_fp8 = RtlNumerics.to_fp8(weight_bf16, w_code)
    a_restored = RtlNumerics.from_fp8(a_fp8, a_code)
    w_restored = RtlNumerics.from_fp8(w_fp8, w_code)
    format_output = a_restored.float() @ w_restored.float() + bias_tensor
    core = RtlNumerics.systolic_matmul(a_fp8, w_fp8, torch.zeros((1, 1024), dtype=torch.bfloat16))
    core_with_ideal_rescale = core.float() * (a_scale * w_scale) + bias_tensor

    def operand_record(original: torch.Tensor, encoded: torch.Tensor, restored: torch.Tensor, code: int) -> dict:
        scale = math.ldexp(1.0, code - 127)
        return {
            "e8m0_code": code,
            "e8m0_scale": scale,
            "elements": original.numel(),
            "saturation_candidates": int((original.float().abs() / scale > 448).sum()),
            "flushed_nonzero": int(((original != 0) & (encoded == 0)).sum()),
            "error_after_unpack": _metrics(restored.float(), original.float()),
        }

    report = {
        "schema": "merlin.atlas_pi05_real_weight_format_probe.v1",
        "checkpoint_manifest_sha256": _sha(MANIFEST),
        "checkpoint_receipt_sha256": _sha(args.checkpoint_receipt),
        "openpi_commit": spec["sources"]["openpi_commit"],
        "npu_model_revision": NPU_REVISION,
        "npu_source_sha256": NPU_SHA256,
        "projection": "action_in_proj",
        "source_weight_shape": list(kernel.shape),
        "source_weight_sha256": hashlib.sha256(kernel.tobytes()).hexdigest(),
        "activation": "torch.randn CPU seed=7 shape=[1,32] synthetic",
        "format": "Atlas RTL FP8Pack E4M3 operands with raw E8M0 scales; BF16 input rounding",
        "activation_quantization": operand_record(activation_bf16, a_fp8, a_restored, a_code),
        "weight_quantization": operand_record(weight_bf16, w_fp8, w_restored, w_code),
        "source_output_sha256": hashlib.sha256(source_output.numpy().tobytes()).hexdigest(),
        "format_only_output_error": _metrics(format_output, source_output),
        "rtl_mxu_core_ideal_f32_rescale_bias_error": _metrics(core_with_ideal_rescale, source_output),
        "numeric_scope": "one real-weight layer with synthetic activation; ideal f32 output rescale/bias",
        "representative_calibration": False,
        "compiled_atlas_kernel": False,
        "model_execution": False,
    }
    if args.scale_ablation:
        report["scale_ablation"] = {
            "axis": "E8M0 exponent offset, one operand at a time",
            "baseline_selection": "smallest power-of-two scale with max(abs(operand))/scale <= 448",
            "output_arithmetic": "ideal f32 matmul and bias after RTL FP8 pack/unpack",
            "rows": sweep_scales(
                activation=activation_bf16,
                weight=weight_bf16,
                activation_code=a_code,
                weight_code=w_code,
                source_output=source_output,
                compute=lambda a, w: a @ w + bias_tensor,
                metrics=_metrics,
                numerics=RtlNumerics,
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-receipt", type=Path, required=True)
    parser.add_argument("--openpi-source", type=Path, required=True)
    parser.add_argument("--npu-model-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale-ablation", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    report = probe(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
