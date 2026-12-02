#!/usr/bin/env python3
"""Capture the retained π₀.₅ Q projection with Atlas TorchAO E8M0 packing.

This checks real checkpoint operand bytes and the model2mlir FP8 capture. It
does not compile the quantized MLIR through Merlin or execute the Atlas model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from m2m.api import convert
from m2m.capture.atlas_torchao import atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig
from torch import nn


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--mlir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mlir.exists() or args.out.exists():
        parser.error("fresh output paths required")

    evidence = json.loads(args.evidence.read_text())
    if evidence.get("schema") != "merlin.atlas_e8m0_application_boundary.v1":
        raise ValueError("selected application boundary receipt required")
    operands = []
    for role, path in (("q_activation", args.activation), ("q_weight", args.weight)):
        selected = evidence[role]
        raw = path.read_bytes()
        if _sha(raw) != selected["source_f32_sha256"]:
            raise ValueError(f"{role} source differs from the selected receipt")
        operands.append(torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(selected["source_shape"])))
    activation, weight = operands
    module = nn.Sequential(nn.Linear(weight.shape[1], weight.shape[0], bias=False)).eval()
    with torch.no_grad():
        module[0].weight.copy_(weight)
    selected = [evidence["q_activation"]["e8m0_code"], evidence["q_weight"]["e8m0_code"]]
    config = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={"scale_codes_by_module": {"0": selected}},
    )
    result = convert(module, (activation,), quantization=config, backend="fx_importer", capture_trace=True)
    if not result.ok or not any("0 opaque" in message for message in result.diagnostics):
        raise RuntimeError(f"TorchAO Q capture did not lower completely: {result.diagnostics}")
    if "f8E4M3FN" not in result.mlir_text or "prov.atlas_e8m0_selection_sha256" not in result.mlir_text:
        raise RuntimeError("native FP8 storage or E8M0 selection is absent from MLIR")
    packed = {
        "q_activation": atlas_fp8pack_tensor(activation, selected[0]).view(torch.uint8),
        "q_weight": module[0].weight_fp8.view(torch.uint8),
    }
    for role, tensor in packed.items():
        if _sha(tensor.numpy().tobytes()) != evidence[role]["packed_sha256"]:
            raise RuntimeError(f"TorchAO {role} bytes differ from the selected RTL comparison")
    args.mlir.write_text(result.mlir_text)
    report = {
        "schema": "merlin.pi05_torchao_q_capture.v1",
        "evidence_sha256": _sha(args.evidence.read_bytes()),
        "activation_e8m0_code": selected[0],
        "weight_e8m0_code": selected[1],
        "activation_packed_sha256": evidence["q_activation"]["packed_sha256"],
        "weight_packed_sha256": evidence["q_weight"]["packed_sha256"],
        "mlir_sha256": _sha(result.mlir_text.encode()),
        "mlir_bytes": len(result.mlir_text.encode()),
        "mlir_native_fp8": True,
        "opaque_ops": 0,
        "atlas_compilation": False,
        "model_quality_measured": False,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"mlir_sha256": report["mlir_sha256"], "opaque_ops": 0}))


if __name__ == "__main__":
    main()
