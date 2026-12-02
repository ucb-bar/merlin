#!/usr/bin/env python3
"""Lower the first 32 raw patch pixels to a zero-copy full-K768 Conv tile.

The selected 32 stride-16 patches span one image row. In each channel, every
K32 pair of kernel rows is already stored in Atlas BF16 tile order. The
checked semantic aliases therefore need no scalar gather instruction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from emit_patch768_virtual import digest, emit_virtual, format_only_oracle, physical_bf16, semantic_request

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType


def raw_strip_request(capture: dict, fixture_sha: str) -> KernelRequest:
    base = semantic_request(capture, fixture_sha)
    raw = SemanticNode(
        "raw_strip",
        "input",
        (),
        TensorType((3, 16, 512), "bf16", "source_input_bf16_cast"),
        effect="input",
    )
    nodes = [raw]
    for node in base.nodes:
        if node.id.startswith("activation_"):
            panel = int(node.id.removeprefix("activation_"))
            nodes.append(
                SemanticNode(
                    node.id,
                    "atlas_patch_raw_strip_panel_alias",
                    ("raw_strip",),
                    node.type,
                    attrs=(("channel", panel // 8), ("row_pair", panel % 8), ("source_byte_offset", panel * 2048)),
                )
            )
        else:
            nodes.append(node)
    request = KernelRequest(
        nodes=tuple(nodes),
        outputs=base.outputs,
        output_storages=base.output_storages,
        input_storages=(("raw_strip", "vmem_raw_bf16_strip"),)
        + tuple((name, kind) for name, kind in base.input_storages if not name.startswith("activation_")),
        target_identity=base.target_identity,
        lowering_policy=base.lowering_policy,
        source_identity=base.source_identity + ":raw-strip-24-panel-zero-copy",
    )
    return KernelRequest.from_record(request.record())


def checked_arrays(fixture_path: Path, receipt: dict) -> dict[str, np.ndarray]:
    if (
        receipt.get("schema") != "smolvla.atlas_patch_panel.v1"
        or receipt.get("source_input_shape") != [1, 3, 512, 512]
        or receipt.get("full_mnk") != [1024, 768, 768]
        or receipt.get("panel_patch_indices") != [0, 32]
        or receipt.get("activation_e8m0_code") != 120
        or receipt.get("weight_e8m0_code") != 116
        or receipt.get("restoration_exponent") != -18
        or digest(fixture_path.read_bytes()) != receipt.get("fixture_sha256")
    ):
        raise ValueError("wrong pretrained patch source or Atlas quantization contract")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        arrays = {}
        for name, record in receipt["arrays"].items():
            value = fixture[name]
            if list(value.shape) != record["shape"] or digest(value.tobytes()) != record["sha256"]:
                raise ValueError(f"source array differs: {name}")
            arrays[name] = value.copy()
    raw = arrays["full_image_strip_bf16_words"]
    panels = arrays["full_activation_bf16_words"]
    if raw.shape != (3, 16, 512) or panels.shape != (24, 32, 32) or raw.dtype != np.uint16:
        raise ValueError("raw patch strip shape or dtype differs")
    for panel in range(24):
        channel, row_pair = divmod(panel, 8)
        source = raw[channel, 2 * row_pair : 2 * row_pair + 2, :]
        physical = panels[panel].reshape(32, 2, 16).transpose(1, 0, 2).reshape(2, 512)
        if not np.array_equal(source, physical):
            raise ValueError(f"source raw-strip alias differs for K32 panel {panel}")
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    capture = json.loads(args.fixture_receipt.read_text())
    arrays = checked_arrays(args.fixture_npz, capture)
    fixture_sha = digest(args.fixture_npz.read_bytes())
    request = raw_strip_request(capture, fixture_sha)
    virtual, slots = emit_virtual(request, raw_strip_alias=True)
    virtual = virtual.replace("source-captured im2col panels", "checked raw BF16 image-strip aliases")
    raw_bytes = arrays["full_image_strip_bf16_words"].astype("<u2").tobytes()
    physical_panels = b"".join(physical_bf16(panel) for panel in arrays["full_activation_bf16_words"])
    if raw_bytes != physical_panels:
        raise ValueError("all 24 raw aliases differ from physical Atlas panel bytes")
    format_raw, format_biased = format_only_oracle(
        arrays["full_activation_fp8"], arrays["full_weight_fp8"], arrays["bias_broadcast_bf16_words"]
    )
    if not np.array_equal(format_biased, arrays["expected_biased_bf16_words"]):
        raise ValueError("format-only source oracle differs")
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (args.out_dir / "virtual.mlir").write_text(virtual)
    receipt = {
        "schema": "merlin.smolvla_patch768_raw_strip_source.v1",
        "checkpoint": capture["checkpoint"],
        "source_module": capture["source_module"],
        "source_image_sha256": capture["source_image_sha256"],
        "source_input_shape": capture["source_input_shape"],
        "fixture_sha256": fixture_sha,
        "request_digest": request.digest(),
        "virtual_sha256": digest(virtual.encode()),
        "slots_word": slots,
        "raw_strip_staging_sha256": digest(raw_bytes),
        "raw_strip_bytes": len(raw_bytes),
        "raw_strip_vmem_range": [slots["activation_0"] * 4, slots["activation_0"] * 4 + len(raw_bytes)],
        "panel_alias_count": 24,
        "panel_alias_bytes_sha256": [digest(raw_bytes[i * 2048 : (i + 1) * 2048]) for i in range(24)],
        "weight_staging_sha256": digest(arrays["full_weight_fp8"].tobytes()),
        "bias_staging_sha256": digest(physical_bf16(arrays["bias_broadcast_bf16_words"])),
        "format_only_raw_sha256": digest(physical_bf16(format_raw)),
        "format_only_biased_sha256": digest(physical_bf16(format_biased)),
        "input_routing": "three channel-specific 16x512 row segments compacted and initially BF16-cast on host",
        "device_im2col": "24 source-proven zero-copy panel aliases; no host panel permutation",
        "quantization": "initial source FP32-to-BF16 strip cast; Atlas VPU E8M0-120 and TorchAO E4M3 weight code116",
        "scope": "first32 adjacent stride16 patches, first32 output channels, full K768",
        "requires_dram": False,
        "board_runs": 0,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"request_digest": request.digest(), "virtual_sha256": receipt["virtual_sha256"]}))


if __name__ == "__main__":
    main()
