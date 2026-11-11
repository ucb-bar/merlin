#!/usr/bin/env python3
"""Audit a two-launch TorchAO gate tile with a host-mediated intermediate.

For a connected device-resident tile, use compile_smolvla_gate32_resident.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from math import prod
from pathlib import Path

import numpy as np
from atlas_mlir_native.already_quantized import POLICY as ALREADY_QUANTIZED_POLICY
from atlas_mlir_native.already_quantized import valid_codes
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.application_precision import CONTRACTION_POLICY
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.row_softmax import SOFTMAX_POLICY
from atlas_mlir_native.static_quantize import pack_bf16

from merlin.compile.semantic_application import compile_semantic_application
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.search import SearchLimits
from merlin.semantic_compiler.snapshot import open_native_snapshot

CHECKPOINT = "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
MODULE = "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked_panel(fixture: Path, receipt_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt.get("schema") != "smolvla.atlas_gate_panel.v1"
        or receipt.get("checkpoint") != CHECKPOINT
        or receipt.get("source_module") != MODULE
        or receipt.get("panel_mnk") != [32, 32, 32]
        or receipt.get("fp8_code_checks") != "exact TorchAO-vs-independent ml_dtypes"
        or receipt.get("fixture_sha256") != digest(fixture.read_bytes())
    ):
        raise ValueError("TorchAO panel source, geometry, or archive hash differs")
    activation_code, weight_code = (receipt.get(name) for name in ("activation_e8m0_code", "weight_e8m0_code"))
    if any(type(code) is not int or not 95 <= code <= 159 for code in (activation_code, weight_code)):
        raise ValueError("Atlas E8M0 codes are missing or outside the selected scale domain")
    with np.load(fixture, allow_pickle=False) as npz:
        required = {"activation_fp8", "weight_fp8", "source_activation_bf16_words", "source_weight_bf16_words"}
        if not required <= set(npz.files):
            raise ValueError("TorchAO panel lacks the packed and original BF16 operands")
        arrays = {key: np.ascontiguousarray(npz[key]) for key in required}
    for name, dtype in (
        ("activation_fp8", np.uint8),
        ("weight_fp8", np.uint8),
        ("source_activation_bf16_words", np.uint16),
        ("source_weight_bf16_words", np.uint16),
    ):
        value = arrays[name]
        if value.shape != (32, 32) or value.dtype != dtype:
            raise ValueError(f"{name}: expected a 32x32 {np.dtype(dtype)} tensor")
        row = receipt.get("arrays", {}).get(name)
        if row is not None and (row.get("shape") != [32, 32] or row.get("sha256") != digest(value.tobytes())):
            raise ValueError(f"{name}: fixture array hash differs")
    valid_codes(arrays["activation_fp8"])
    valid_codes(arrays["weight_fp8"])
    if not np.array_equal(
        pack_bf16(arrays["source_activation_bf16_words"], activation_code - 127), arrays["activation_fp8"]
    ):
        raise ValueError("device static activation pack differs from TorchAO codes")
    if not np.array_equal(pack_bf16(arrays["source_weight_bf16_words"], weight_code - 127), arrays["weight_fp8"]):
        raise ValueError("immutable TorchAO weight codes differ from Atlas pack")
    return receipt, arrays


def source_program(activation_exponent: int) -> str:
    """The exact typed Atlas intake for one bias-free 32x32x32 linear tile."""
    return f"""module {{
  func.func @forward(%w: tensor<32x32xi8>, %sw: tensor<i32>, %x: tensor<32x32xbf16>) -> tensor<32x32xbf16> {{
    %codes, %sx = "atlas.quantize_act"(%x) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", mode = "static", reduce = "tensor", rule = "ref", rows = 32 : i32, tag = "", static_exp = {activation_exponent} : i32}} : (tensor<32x32xbf16>) -> (tensor<32x32xi8>, tensor<i32>)
    %y = "atlas.qlinear"(%codes, %sx, %w, %sw) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", rhs_transposed = "true", output_rescale = "2^(lhs_exp+rhs_exp)", output_dtype = "bfloat16", bias_order = "after_output_cast"}} : (tensor<32x32xi8>, tensor<i32>, tensor<32x32xi8>, tensor<i32>) -> tensor<32x32xbf16>
    return %y : tensor<32x32xbf16>
  }}
}}
"""


def compile_panel(
    fixture: Path, receipt_path: Path, snapshot: Path, atlas_source: Path, atlas_bin: Path, output: Path
) -> dict:
    receipt, arrays = checked_panel(fixture, receipt_path)
    if output.exists():
        raise ValueError("output directory must be fresh")
    activation_exp = receipt["activation_e8m0_code"] - 127
    weight_exp = receipt["weight_e8m0_code"] - 127
    source = source_program(activation_exp)
    source_hash = digest(source.encode())
    policy = {
        "schema": "atlas.diagnostic_application_precision.v1",
        "source_sha256": source_hash,
        "target_identity": TARGET_IDENTITY,
        "contraction": CONTRACTION_POLICY,
        "row_softmax": SOFTMAX_POLICY,
        "host_support": ["transpose", "reshape", "copy"],
        "already_quantized": ALREADY_QUANTIZED_POLICY,
        "activation_quantizer": "device",
    }
    adapter = AtlasApplicationAdapter(policy, original_source_sha256=source_hash)
    request = translate_linalg_text(
        source,
        entry="forward",
        target_identity=TARGET_IDENTITY,
        lowering_policy="diagnostic",
        source_operation_translators=adapter.source_operation_translators,
    ).request
    selected = adapter.plan(request).selected
    if len(selected) != 2 or any(row.placement != "accelerator" for row in selected):
        raise ValueError("gate panel did not select two accelerator regions")
    if [dict(row.metadata).get("kind") for row in selected] != ["activation_quantize_device", "already_quantized"]:
        raise ValueError("gate panel selected a different numerical route")
    output.mkdir(parents=True)
    (output / "source.mlir").write_text(source)
    (output / "precision.json").write_text(json.dumps(policy, sort_keys=True, indent=2) + "\n")
    inputs = {
        "weight-i8.bin": arrays["weight_fp8"].tobytes(),
        "weight-exp-i32.bin": np.asarray(weight_exp, dtype="<i4").tobytes(),
        "activation-bf16.bin": arrays["source_activation_bf16_words"].astype("<u2", copy=False).tobytes(),
    }
    for name, raw in inputs.items():
        (output / name).write_bytes(raw)
    prior_bin = os.environ.get("ATLAS_OOT_BIN_DIR")
    os.environ["ATLAS_OOT_BIN_DIR"] = str(atlas_bin.resolve(strict=True))
    try:
        manifest = compile_semantic_application(
            request,
            adapter=adapter,
            snapshot=open_native_snapshot(snapshot),
            target_source=atlas_source,
            destination=output / "application",
            limits=SearchLimits(),
            name="smolvla_gate32",
            capacity=1 << 20,
        )
    finally:
        if prior_bin is None:
            os.environ.pop("ATLAS_OOT_BIN_DIR", None)
        else:
            os.environ["ATLAS_OOT_BIN_DIR"] = prior_bin
    regions = manifest["regions"]
    if (
        len(regions) != 2
        or len(manifest["segments"]) != 2
        or any(row["placement"] != "accelerator" for row in regions)
        or [row["description"].get("kind") for row in regions] != ["activation_quantize_device", "already_quantized"]
        or regions[0]["description"].get("runtime_arithmetic") != "none"
        or regions[1]["description"].get("restoration_placement") != "device"
    ):
        raise ValueError("emitted application has a host numerical region or changed placement")
    image_bytes = [
        (output / "application" / row["path"] / "program.bin").stat().st_size for row in manifest["segments"]
    ]
    intermediate = set(regions[0]["outputs"]) & set(regions[1]["inputs"])
    if intermediate != {"op0r0", "op0r1"}:
        raise ValueError("the application intermediate differs from the packed activation and exponent")
    logical_bytes = sum(
        prod(request.node(key).type.shape) * {"i8": 1, "i32": 4}[request.node(key).type.dtype] for key in intermediate
    )
    producer_c = (output / "application/c-package/regions/region_000/region_000.c").read_text()
    consumer_c = (output / "application/c-package/regions/region_001/region_001.c").read_text()
    if "region->io.read" not in producer_c or "region->io.write" not in consumer_c:
        raise ValueError("host-mediated code readback or re-stage contract changed")
    result = {
        "schema": "merlin.smolvla_torchao_gate32_intake.v1",
        "status": "compiled_diagnostic_with_host_staging",
        "checkpoint": receipt["checkpoint"],
        "source_module": receipt["source_module"],
        "fixture_sha256": digest(fixture.read_bytes()),
        "fixture_receipt_sha256": digest(receipt_path.read_bytes()),
        "source_mlir_sha256": source_hash,
        "application_manifest_sha256": digest((output / "application" / "manifest.json").read_bytes()),
        "input_order": ["weight-i8.bin", "weight-exp-i32.bin", "activation-bf16.bin"],
        "inputs": {name: {"bytes": len(raw), "sha256": digest(raw)} for name, raw in inputs.items()},
        "e8m0_codes": [receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]],
        "signed_exponents": [activation_exp, weight_exp],
        "device_region_kinds": [row["description"]["kind"] for row in regions],
        "device_launches": sum(row["description"]["launches_per_invocation"] for row in regions),
        "program_bytes": image_bytes,
        "host_numerical_regions": 0,
        "device_resident_intermediate": False,
        "host_mediated_intermediate_values": sorted(intermediate),
        "host_mediated_intermediate_logical_bytes_each_way": logical_bytes,
        "host_mediated_intermediate_logical_roundtrip_bytes": 2 * logical_bytes,
        "host_mediated_transfer_note": "C reads back the packed codes and exponent, then writes them for qlinear; physical I/O includes padding",
        "mxu": "MXU1",
        "requires_dram": True,
        "board_status": "blocked_until_device_memory_path_is_qualified",
        "model_execution": False,
        "board_execution": False,
        "numerical_qualification": False,
        "scope": "one captured pretrained gate32 panel; complete TorchAO FX graph is not lowered",
    }
    (output / "intake.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compile_panel(args.fixture, args.receipt, args.snapshot, args.atlas_source, args.atlas_bin, args.out)
    print(json.dumps({key: result[key] for key in ("status", "device_launches", "host_numerical_regions", "mxu")}))


if __name__ == "__main__":
    main()
