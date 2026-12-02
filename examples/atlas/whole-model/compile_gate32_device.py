#!/usr/bin/env python3
"""Compile a pretrained gate32 MXU0 -> VPU scale tile for model qualification.

The emitted image uses external DRAM and DMA. It is not a board program.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")

    import numpy as np
    from atlas_mlir_native.binding import (
        BF16_MUL_ATTRS,
        MXU0_INPUT_DOMAIN,
        MXU0_POLICY,
        AtlasNativeBinding,
        _mxu0_maps,
    )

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

    receipt = json.loads(args.fixture_receipt.read_text())
    if receipt["schema"] != "smolvla.atlas_gate_panel.v1" or receipt["panel_mnk"] != [32, 32, 32]:
        raise ValueError("fixture is not the pinned gate32 panel")
    if (receipt["activation_e8m0_code"], receipt["weight_e8m0_code"], receipt["output_exponent"]) != (122, 116, -16):
        raise ValueError("fixture is not the admitted MXU0-domain scale")
    with np.load(args.fixture_npz) as panel:
        for key in ("activation_fp8", "weight_fp8", "expected_bf16_words"):
            array = panel[key]
            if array.shape != (32, 32) or digest(array.tobytes()) != receipt["arrays"][key]["sha256"]:
                raise ValueError(f"{key} differs from receipt")
        allowed = set(range(8, 120)) | set(range(136, 248)) | {0}
        for key in ("activation_fp8", "weight_fp8"):
            if not set(panel[key].flatten().tolist()) <= allowed:
                raise ValueError(f"{key} violates declared MXU0 input domain")

    fp8 = TensorType((32, 32), "fp8_e4m3", "raw-bit-pattern")
    bf16 = TensorType((32, 32), "bf16", "raw-bit-pattern")
    scale_word = 0x3780  # BF16 encoding of the exact power of two 2^-16.
    scale_bytes = struct.pack("<H", scale_word) * 1024
    request = KernelRequest(
        (
            SemanticNode("x", "input", (), fp8, attrs=(("input_domain", MXU0_INPUT_DOMAIN),), effect="input"),
            SemanticNode("w", "input", (), fp8, attrs=(("input_domain", MXU0_INPUT_DOMAIN),), effect="input"),
            SemanticNode("scale", "constant", (), bf16, attrs=(BF16_MUL_ATTRS[0],), effect="constant"),
            SemanticNode(
                "mm", "matmul", ("x", "w"), TensorType((32, 32), "bf16", MXU0_POLICY), index_maps=_mxu0_maps()
            ),
            SemanticNode(
                "product",
                "mul_bf16",
                ("mm", "scale"),
                bf16,
                attrs=BF16_MUL_ATTRS,
                index_maps=pointwise_identity_maps(2, 2),
            ),
        ),
        ("product",),
        ("external",),
        (("x", "external"), ("w", "external")),
        AtlasNativeBinding.profile().target_identity,
        lowering_policy="diagnostic",
        constants=(ConstantBinding("scale", "bf16-le-raw", scale_bytes.hex()),),
        physical_extents=(("x", 1), ("w", 1), ("scale", 1)),
    )
    manifest = AtlasNativeBinding.compile(
        open_native_snapshot(args.snapshot),
        request,
        fixed_inputs={"x": 0, "w": 1, "scale": 2},
        fixed_outputs=(3,),
        target_source=args.atlas_source,
        destination=args.out,
        limits=SearchLimits(),
    )
    verify_native_publication(
        args.out,
        manifest,
        engine="merlin_native",
        request_digest=request.digest(),
        target_identity=request.target_identity,
    )
    if manifest["compile_mode"] != "diagnostic" or manifest["artifact_kind"] != "program":
        raise ValueError("unexpected publication tier")
    print(
        json.dumps(
            {
                "request_digest": request.digest(),
                "program_sha256": manifest["binary_sha256"],
                "board_status": "requires_vmem_resident_lowering",
            }
        )
    )


if __name__ == "__main__":
    main()
