#!/usr/bin/env python3
"""Emit resident MXU0 V projections and XLU layout for all six key blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

V_TARGET_WORDS = {block: (137984 + block * 2304, 138240 + block * 2304) for block in range(6)}
A_BASE = 151040
SCRATCH_BASE = 254976
SOURCE_PANELS = {"prefix": 30, "expert": 23}


def source_kinds(block: int) -> tuple[str, ...]:
    if block not in V_TARGET_WORDS:
        raise ValueError("V block must be 0..5")
    return ("prefix",) if block <= 2 else ("prefix", "expert") if block == 3 else ("expert",)


def build(receipt: dict, block: int) -> str:
    if (
        receipt["schema"] != "merlin.smolvla_head0_all_v_projection_source.v1"
        or receipt["source_rows"] != {"prefix": [0, 113], "expert": [113, 163]}
        or receipt["v_output_e8m0_code"] != 121
        or any(
            receipt["source_policies"][tag]["full_mnk"] != mnk
            or not receipt["source_policies"][tag]["activation_policy"]["all_bytes_mxu0_admitted"]
            or not receipt["source_policies"][tag]["weight_policy"]["all_bytes_mxu0_admitted"]
            for tag, mnk in (("prefix", [113, 320, 960]), ("expert", [50, 320, 720]))
        )
    ):
        raise ValueError("wrong coherent prefix/expert V source contract")
    kinds = source_kinds(block)
    p = VirtualProgram()
    p.lines[0] = f"// Pretrained head-0 V keys{block * 32}:{min((block + 1) * 32, 163)}, cols0:64."
    p.lines[1] = "// MXU0 complete source K, VPU BF16 scale and FP8 pack, XLU PV layout."
    p.lines[3] = (
        p.lines[3]
        .replace("@smolvla_attention_fullkeys_q0", f"@smolvla_head0_v_projection_block{block}")
        .replace("atlas.resident_vmem}", "atlas.resident_vmem, atlas.resident_full_vmem}")
    )
    p.next_word = V_TARGET_WORDS[block][0]
    p.slot("v0_target", "fp8", "output")
    p.slot("v1_target", "fp8", "output")
    if p.next_word != V_TARGET_WORDS[block][1] + 256:
        raise ValueError("V producer target slots differ from attention ABI")
    p.next_word = A_BASE
    for tag in kinds:
        for panel in range(SOURCE_PANELS[tag]):
            p.slot(f"{tag}_a{panel}", "bf16", "input")
        for half in range(2):
            for panel in range(SOURCE_PANELS[tag]):
                p.slot(f"{tag}_w{half}_{panel}", "fp8", "input")
    if p.next_word > SCRATCH_BASE:
        raise ValueError("V source exceeds resident input frame")
    p.next_word = SCRATCH_BASE
    if len(kinds) == 2:
        p.slot("prefix_tmp", "bf16", "scratch")
    p.slot("y", "bf16", "scratch")
    p.slot("row_packed", "fp8", "scratch")
    p.slot("transposed", "fp8", "scratch")
    if p.next_word > 262144:
        raise ValueError("V scratch exceeds 1 MiB VMEM")
    for half in range(2):
        for tag in kinds:
            policy = receipt["source_policies"][tag]
            activation_code = policy["activation_e8m0_code"]
            weight_code = policy["weight_e8m0_code"]
            if not 110 <= activation_code <= 125 or not 110 <= weight_code <= 125:
                raise ValueError("source V scale outside admitted E8M0 range")
            acc = None
            for panel in range(SOURCE_PANELS[tag]):
                a = p.state_op(
                    f"{tag}_a_{half}_{panel}",
                    "virtual_restore",
                    [(p.slots[f"{tag}_a{panel}"], "!atlas.virtual_spill")],
                    result_type="!atlas.virtual_bf16",
                )
                packed = p.pack(f"{tag}_a_fp8_{half}_{panel}", a, activation_code)
                w = p.restore(f"{tag}_w{half}_{panel}", "fp8")
                weight = p.weight(f"{tag}_weight_{half}_{panel}", w, 0)
                acc = p.matmul(f"{tag}_acc_{half}_{panel}", packed, weight, 0, acc)
            raw = p.readout(f"{tag}_raw_{half}", acc, 0)
            power = 254 - activation_code - weight_code
            factor = p.scale(f"{tag}_restore_scale_{half}", (127 - power) << 7)
            value = p.binary(f"{tag}_scaled_{half}", raw, factor, "mul")
            if tag == "prefix" and len(kinds) == 2:
                p.save("prefix_tmp", value, "bf16")
            elif tag == "expert" and len(kinds) == 2:
                prefix_value = p.state_op(
                    f"prefix_tmp_{half}",
                    "virtual_restore",
                    [(p.slots["prefix_tmp"], "!atlas.virtual_spill")],
                    result_type="!atlas.virtual_bf16",
                )
                p.save("y", p.binary(f"combined_v_{half}", prefix_value, value, "add"), "bf16")
            else:
                p.save("y", value, "bf16")
        y = p.state_op(
            f"y_{half}",
            "virtual_restore",
            [(p.slots["y"], "!atlas.virtual_spill")],
            result_type="!atlas.virtual_bf16",
        )
        packed_v = p.pack(f"v_rowmajor_{half}", y, 121)
        p.save("row_packed", packed_v, "fp8")
        transposed = p.pure(
            f"v_transposed_{half}",
            "virtual_xlu_transpose",
            [(packed_v, "!atlas.virtual_fp8")],
            result_type="!atlas.virtual_fp8",
        )
        p.save("transposed", transposed, "fp8")
        p.save(f"v{half}_target", transposed, "fp8")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=tuple(V_TARGET_WORDS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-receipt-out", type=Path)
    args = parser.parse_args()
    source_receipt = json.loads(args.fixture_receipt.read_text())
    virtual = build(source_receipt, args.block)
    args.out.write_text(virtual)
    if args.source_receipt_out is not None:
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        fixture = args.fixture_receipt.with_name("source.npz")
        if sha(fixture) != source_receipt["fixture_sha256"]:
            raise ValueError("source V fixture differs from capture receipt")
        args.source_receipt_out.write_text(
            json.dumps(
                {
                    "schema": "merlin.smolvla_head0_v_block_virtual_source.v1",
                    "block": args.block,
                    "key_rows": [args.block * 32, min((args.block + 1) * 32, 163)],
                    "virtual_sha256": sha(args.out),
                    "source_fixture_sha256": sha(fixture),
                    "source_capture_receipt_sha256": sha(args.fixture_receipt),
                    "emitter_sha256": sha(Path(__file__)),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
