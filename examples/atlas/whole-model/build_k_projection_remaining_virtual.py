#!/usr/bin/env python3
"""Emit resident virtual K producers for source keys 64..162, including the mixed boundary block."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

K_TARGET_WORDS = {2: 140800, 3: 143104, 4: 145408, 5: 147712}
A_BASE = 151040
SOURCE_CODES = {"prefix": (30, 121, 121, 12), "expert": (23, 122, 116, 16)}


def source_kinds(block: int) -> tuple[str, ...]:
    if block not in K_TARGET_WORDS:
        raise ValueError("remaining K producer block must be 2, 3, 4 or 5")
    return ("prefix",) if block == 2 else ("prefix", "expert") if block == 3 else ("expert",)


def build(receipt: dict, block: int) -> str:
    if (
        receipt["schema"] != "merlin.smolvla_head0_all_k_projection_source.v1"
        or receipt["source_rows"] != {"prefix": [0, 113], "expert": [113, 163]}
        or receipt["k_output_e8m0_code"] != 121
        or any(
            [
                receipt["source_policies"][tag]["activation_e8m0_code"],
                receipt["source_policies"][tag]["weight_e8m0_code"],
            ]
            != list(SOURCE_CODES[tag][1:3])
            for tag in SOURCE_CODES
        )
    ):
        raise ValueError("wrong coherent prefix/expert K source contract")
    kinds = source_kinds(block)
    p = VirtualProgram()
    p.lines[0] = f"// Pretrained head-0 K keys{block * 32}:{min((block + 1) * 32, 163)}."
    p.lines[1] = "// Two source projection branches share K3 rows96:112/113:127."
    p.lines[3] = (
        p.lines[3]
        .replace("@smolvla_attention_fullkeys_q0", f"@smolvla_head0_k_projection_block{block}")
        .replace("atlas.resident_vmem}", "atlas.resident_vmem, atlas.resident_full_vmem}")
    )
    p.next_word = K_TARGET_WORDS[block]
    p.slot("k0_target", "fp8", "output")
    p.slot("k1_target", "fp8", "output")
    p.next_word = A_BASE
    for tag in kinds:
        panels = SOURCE_CODES[tag][0]
        for panel in range(panels):
            p.slot(f"{tag}_a{panel}", "bf16", "input")
        for half in range(2):
            for panel in range(panels):
                p.slot(f"{tag}_w{half}_{panel}", "fp8", "input")
    p.slot("cos", "bf16", "input")
    p.slot("sin", "bf16", "input")
    if p.next_word > 254976:
        raise ValueError("K producer exceeds full-resident external VMEM frame")
    p.next_word = 254976
    if len(kinds) == 2:
        p.slot("prefix_tmp", "bf16", "scratch")
    p.slot("pre0", "bf16", "scratch")
    p.slot("pre1", "bf16", "scratch")
    if p.next_word > 262144:
        raise ValueError("K producer exceeds private scratch VMEM tail")
    for half in range(2):
        for tag in kinds:
            panels, activation_code, _weight_code, power = SOURCE_CODES[tag]
            acc = None
            for panel in range(panels):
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
                combined = p.binary(f"combined_pre_rope_{half}", prefix_value, value, "add")
                p.save(f"pre{half}", combined, "bf16")
            else:
                p.save(f"pre{half}", value, "bf16")
    x0 = p.restore("pre0", "bf16")
    x1 = p.restore("pre1", "bf16")
    cosine = p.restore("cos", "bf16")
    sine = p.restore("sin", "bf16")
    x0_cos = p.binary("x0_cos", x0, cosine, "mul")
    x1_sin = p.binary("x1_sin", x1, sine, "mul")
    k0_bf16 = p.binary("k0_rope", x0_cos, x1_sin, "sub")
    x1_cos = p.binary("x1_cos", x1, cosine, "mul")
    x0_sin = p.binary("x0_sin", x0, sine, "mul")
    k1_bf16 = p.binary("k1_rope", x1_cos, x0_sin, "add")
    p.save("k0_target", p.pack("k0_fp8", k0_bf16, 121), "fp8")
    p.save("k1_target", p.pack("k1_fp8", k1_bf16, 121), "fp8")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(build(json.loads(args.fixture_receipt.read_text()), args.block))


if __name__ == "__main__":
    main()
