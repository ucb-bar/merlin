#!/usr/bin/env python3
"""Compile a TorchAO gate32 panel as one Atlas pack-MXU-scale program.

This route keeps the packed activation and MXU result in device DRAM across
three physical regions of one counted program.  No host intermediate exists.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from atlas_mlir_native.binding import (
    BF16_BINARY_ATTRS,
    MXU1_CAP448_INPUT_DOMAIN,
    MXU1_CAP448_POLICY,
    ROUNDED_PACK_DOMAIN,
    ROUNDED_PACK_POLICY,
    TARGET_IDENTITY,
    AtlasNativeBinding,
    _mxu0_maps,
)
from atlas_mlir_native.pack_lane import pack_bf16_lane
from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves
from atlas_mlir_native.resident_graph import is_staged_mixed
from compile_smolvla_gate32_torchao import checked_panel, digest

from merlin.semantic_compiler.model import (
    ConstantBinding,
    KernelRequest,
    SemanticNode,
    TensorType,
    pointwise_identity_maps,
)
from merlin.semantic_compiler.search import SearchLimits
from merlin.semantic_compiler.snapshot import open_native_snapshot
from merlin.semantic_compiler.target_binding import verify_native_publication


def bf16_power_of_two(exponent: int) -> bytes:
    if type(exponent) is not int or not -126 <= exponent <= 127:
        raise ValueError("resident gate scale must be a normal BF16 power of two")
    value = np.float32(2.0**exponent)
    bits = int(value.view(np.uint32))
    if bits & 0xFFFF:
        raise ValueError("resident gate scale is not exactly representable in BF16")
    return (bits >> 16).to_bytes(2, "little")


def physical_activation_input(words: np.ndarray) -> tuple[bytes, bytes]:
    if words.shape != (32, 32) or words.dtype != np.uint16:
        raise ValueError("resident activation must be a 32x32 BF16 word tile")
    logical = words.astype("<u2", copy=False).tobytes()
    physical = pack_bf16_pair_halves(logical)
    if unpack_bf16_pair_halves(physical) != logical:
        raise ValueError("resident BF16 input layout failed to round trip")
    return logical, physical


def resident_request(weight: bytes, activation_code: int, weight_code: int) -> KernelRequest:
    if len(weight) != 1024:
        raise ValueError("resident gate needs one complete 32x32 FP8 weight tile")
    bf16 = TensorType((32, 32), "bf16", "raw-bit-pattern")
    fp8 = TensorType((32, 32), "fp8_e4m3", "raw-bit-pattern")
    packed = TensorType((32, 32), "fp8_e4m3", ROUNDED_PACK_POLICY)
    multiply = BF16_BINARY_ATTRS["mul_bf16_zero"]
    x = SemanticNode("x", "input", (), bf16, (("input_domain", ROUNDED_PACK_DOMAIN),), "input")
    w = SemanticNode("weight", "constant", (), fp8, (("input_domain", MXU1_CAP448_INPUT_DOMAIN),), "constant")
    scale = SemanticNode("scale", "constant", (), bf16, (multiply[0],), "constant")
    pack = SemanticNode(
        "packed",
        "pack_fp8",
        ("x",),
        packed,
        (("input_domain", ROUNDED_PACK_DOMAIN), ("scale_code", activation_code)),
        index_maps=pointwise_identity_maps(2, 1),
    )
    dot = SemanticNode(
        "dot",
        "matmul",
        ("packed", "weight"),
        TensorType((32, 32), "bf16", MXU1_CAP448_POLICY),
        index_maps=_mxu0_maps(),
    )
    output = SemanticNode(
        "output",
        "mul_bf16_zero",
        ("dot", "scale"),
        bf16,
        multiply,
        index_maps=pointwise_identity_maps(2, 2),
    )
    factor = bf16_power_of_two(activation_code + weight_code - 254)
    return KernelRequest(
        (x, w, scale, pack, dot, output),
        ("output",),
        ("external",),
        (("x", "external"),),
        TARGET_IDENTITY,
        "diagnostic",
        constants=(
            ConstantBinding("weight", "fp8_e4m3-raw", weight.hex()),
            ConstantBinding("scale", "bf16-le-raw", (factor * 1024).hex()),
        ),
    )


def compile_resident(
    fixture: Path, receipt_path: Path, snapshot: Path, atlas_source: Path, atlas_bin: Path, output: Path
) -> dict:
    receipt, arrays = checked_panel(fixture, receipt_path)
    if output.exists():
        raise ValueError("output directory must be fresh")
    activation_code, weight_code = receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]
    physical_pack = np.fromiter(
        (pack_bf16_lane(int(word), activation_code) for word in arrays["source_activation_bf16_words"].flat),
        dtype=np.uint8,
        count=1024,
    ).reshape(32, 32)
    if not np.array_equal(physical_pack, arrays["activation_fp8"]):
        raise ValueError("resident VPU pack differs from TorchAO activation bytes")
    request = resident_request(arrays["weight_fp8"].tobytes(), activation_code, weight_code)
    if not is_staged_mixed(request):
        raise ValueError("Atlas did not admit a single resident mixed tile graph")
    abi = AtlasNativeBinding.plan_boundary_abi(request)
    output.mkdir(parents=True)
    input_logical, input_raw = physical_activation_input(arrays["source_activation_bf16_words"])
    (output / "activation-bf16.bin").write_bytes(input_raw)
    prior_bin = os.environ.get("ATLAS_OOT_BIN_DIR")
    os.environ["ATLAS_OOT_BIN_DIR"] = str(atlas_bin.resolve(strict=True))
    try:
        manifest = AtlasNativeBinding.compile(
            open_native_snapshot(snapshot),
            request,
            fixed_inputs=abi["fixed_inputs"],
            fixed_outputs=tuple(abi["fixed_outputs"]),
            target_source=atlas_source,
            destination=output / "program",
            limits=SearchLimits(),
        )
    finally:
        if prior_bin is None:
            os.environ.pop("ATLAS_OOT_BIN_DIR", None)
        else:
            os.environ["ATLAS_OOT_BIN_DIR"] = prior_bin
    verify_native_publication(
        output / "program",
        manifest,
        engine="merlin_native",
        request_digest=request.digest(),
        target_identity=TARGET_IDENTITY,
    )
    plan = json.loads((output / "program" / "execution_plan.json").read_text())
    input_entry = next((row for row in plan["inputs"] if row["node"] == "x"), None)
    if input_entry is None or input_entry["bytes"] != len(input_raw):
        raise ValueError("resident image does not expose one complete BF16 input tile")
    physical = json.loads((output / "program" / "physical-program.json").read_text())
    counts = Counter(row["operation"] for row in physical["instructions"])
    cuts = [row["nodes"] for row in plan["regions"]]
    internal = [row for row in plan["source_liveness_buffers"] if row["name"] in {"packed", "dot"}]
    if (
        manifest.get("schema") != "atlas.native_resident_graph_compilation.v1"
        or manifest.get("artifact_kind") != "program"
        or plan.get("operation") != "mixed_tile_staged"
        or plan.get("launches_per_invocation") != 1
        or cuts != [["packed"], ["dot"], ["output"]]
        or len(internal) != 2
        or any(row["persistent"] or row["storage"] != "external" for row in internal)
        or any(
            edge["transport"] != "completed-tile-byte-preserving" or edge["conversion_instructions"] != 0
            for region in plan["regions"]
            for edge in region["boundary_transports"]
        )
        or any(counts[name] == 0 for name in ("atlas.vpu_pack", "atlas.mxu_matmul", "atlas.vpu_binary"))
    ):
        raise ValueError("resident image lost an internal device edge or selected operation")
    constants = {row["node_id"]: row for row in plan["constant_inputs"]}
    if constants["weight"]["sha256"] != digest(arrays["weight_fp8"].tobytes()):
        raise ValueError("resident image changed immutable TorchAO weight bytes")
    scale_raw = bf16_power_of_two(activation_code + weight_code - 254) * 1024
    if constants["scale"]["sha256"] != digest(scale_raw):
        raise ValueError("resident image changed the exact BF16 exponent-restoration factor")
    image = (output / "program" / "program.bin").read_bytes()
    result = {
        "schema": "merlin.smolvla_torchao_gate32_resident.v1",
        "status": "compiled_resident_diagnostic",
        "checkpoint": receipt["checkpoint"],
        "source_module": receipt["source_module"],
        "fixture_sha256": digest(fixture.read_bytes()),
        "fixture_receipt_sha256": digest(receipt_path.read_bytes()),
        "request_digest": request.digest(),
        "manifest_sha256": digest((output / "program" / "manifest.json").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "e8m0_codes": [activation_code, weight_code],
        "restoration_exponent": activation_code + weight_code - 254,
        "constant_weight_sha256": constants["weight"]["sha256"],
        "constant_scale_sha256": constants["scale"]["sha256"],
        "activation_input_sha256": digest(input_raw),
        "activation_input_bytes": len(input_raw),
        "activation_input_layout": "bf16_pair_halves",
        "activation_input_address": input_entry["address"],
        "activation_logical_sha256": digest(input_logical),
        "unit": "MXU1",
        "vpu_pack_in_image": counts["atlas.vpu_pack"],
        "vpu_scale_in_image": counts["atlas.vpu_binary"],
        "device_launches": 1,
        "host_mediated_intermediate_bytes": 0,
        "internal_device_values": [row["name"] for row in internal],
        "requires_dram": True,
        "board_status": "blocked_until_device_memory_path_is_qualified",
        "model_execution": False,
        "board_execution": False,
        "numerical_qualification": False,
        "source_precision_note": "selected MXU1 BF16 accumulation and BF16 scaling differ from TorchAO F32 linear",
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
    result = compile_resident(args.fixture, args.receipt, args.snapshot, args.atlas_source, args.atlas_bin, args.out)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "program_bytes", "device_launches", "host_mediated_intermediate_bytes")
            }
        )
    )


if __name__ == "__main__":
    main()
