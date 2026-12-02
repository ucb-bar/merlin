#!/usr/bin/env python3
"""Emit resident second expert channel tile and ordered down K64 reduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import (
    BF16,
    D_BASE,
    FP8,
    G_BASE,
    G_OUT_BASE,
    S_OUT_BASE,
    SLOT,
    STATE,
    U_BASE,
    U_OUT_BASE,
    Y_BASE,
    checked,
    emit,
    sha,
)

G1_BASE = S_OUT_BASE + 512
U1_BASE = G1_BASE + 512
S1_BASE = U1_BASE + 512
Y1_BASE = S1_BASE + 512


def second_channel_phase(gate_hash: str, up_hash: str, down_hash: str) -> str:
    source = emit((gate_hash, up_hash, down_hash))
    replacements = {
        "// Source-derived complete gate/up K720 -> VPU SiLU -> first down K32 panel.": "// Distinct second gate/up N32 channels, SiLU and second down K32 partial.",
        "// Down output is a K32 partial sum, not the complete K2048 projection.": "// Prior numerical outputs stay in VMEM; only immutable weights are replaced.",
        "@expert_connected_down_k32": "@expert_connected_second_channels",
        f'slot_word = {Y_BASE} : i32, purpose = "output"': f'slot_word = {Y1_BASE} : i32, purpose = "output"',
        f'slot_word = {G_OUT_BASE} : i32, purpose = "output"': f'slot_word = {G1_BASE} : i32, purpose = "output"',
        f'slot_word = {U_OUT_BASE} : i32, purpose = "output"': f'slot_word = {U1_BASE} : i32, purpose = "output"',
        f'slot_word = {S_OUT_BASE} : i32, purpose = "output"': f'slot_word = {S1_BASE} : i32, purpose = "output"',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"second phase expected exactly one {old!r}")
        source = source.replace(old, new)
    return source


def down_k64_phase() -> str:
    lines = [
        "// Ordered K64 down reduction from two on-device SiLU x up BF16 tiles.",
        "module {",
        f"  func.func @expert_connected_down_k64() -> {STATE} attributes {{atlas.resident_vmem}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    for name, kind, words, address, purpose in (
        ("a0", "bf16", 512, S_OUT_BASE, "input"),
        ("a1", "bf16", 512, S1_BASE, "input"),
        ("w0", "fp8", 256, G_BASE, "input"),
        ("w1", "fp8", 256, G_BASE + 256, "input"),
        ("y", "bf16", 512, Y_BASE, "output"),
    ):
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = {address} : i32, purpose = "{purpose}", pinned = true}} : () -> {SLOT}'
        )
    lines.extend(
        [
            f'    %scale = "atlas.virtual_vpu_splat"() {{bits = 14208 : i32}} : () -> {BF16}',
            f'    %s1, %a0 = "atlas.virtual_restore"(%s0, %a0_slot) : ({STATE}, {SLOT}) -> ({STATE}, {BF16})',
            f'    %p0 = "atlas.virtual_pack_fp8"(%a0) {{scale_code = 122 : i32}} : ({BF16}) -> {FP8}',
            f'    %s2, %w0 = "atlas.virtual_restore"(%s1, %w0_slot) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})',
            f'    %s3, %m0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)',
            f'    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %p0, %m0) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)',
            f'    %s5, %a1 = "atlas.virtual_restore"(%s4, %a1_slot) : ({STATE}, {SLOT}) -> ({STATE}, {BF16})',
            f'    %p1 = "atlas.virtual_pack_fp8"(%a1) {{scale_code = 122 : i32}} : ({BF16}) -> {FP8}',
            f'    %s6, %w1 = "atlas.virtual_restore"(%s5, %w1_slot) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})',
            f'    %s7, %m1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)',
            f'    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %p1, %m1, %acc0) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)',
            f'    %s9, %dot = "atlas.virtual_mxu_readout_bf16"(%s8, %acc1) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})',
            f'    %scaled = "atlas.virtual_vpu_binary"(%dot, %scale) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %s10 = "atlas.virtual_save"(%s9, %y_slot, %scaled) : ({STATE}, {SLOT}, {BF16}) -> {STATE}',
            f"    return %s10 : {STATE}",
            "  }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "gate64-fixture",
        "gate64-receipt",
        "up2-fixture",
        "up2-receipt",
        "down-fixture",
        "down-receipt",
        "second-virtual",
        "down-virtual",
        "abi",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if any(getattr(args, name).exists() for name in ("second_virtual", "down_virtual", "abi")):
        parser.error("outputs must be fresh")
    gr, g = checked(args.gate64_fixture, args.gate64_receipt, ".gate_proj")
    ur, u = checked(args.up2_fixture, args.up2_receipt, ".up_proj")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    if gr["tile_mnk"] != [32, 64, 720] or ur["weight_e8m0_code"] != 116 or d["weight_fp8"].shape != (64, 32, 32):
        raise ValueError("source geometry or quantization differs")
    second = second_channel_phase(gr["fixture_sha256"], ur["fixture_sha256"], dr["fixture_sha256"])
    down = down_k64_phase()
    args.second_virtual.write_text(second)
    args.down_virtual.write_text(down)
    abi = {
        "schema": "merlin.expert_connected_k64_phases.v1",
        "checkpoint": dr["checkpoint"],
        "source_fixtures": {"gate64": gr["fixture_sha256"], "up2": ur["fixture_sha256"], "down": dr["fixture_sha256"]},
        "phase_virtual_sha256": {"second": sha(second.encode()), "down_k64": sha(down.encode())},
        "weight_uploads": [
            {
                "phase": "second",
                "gate_weight_byte": G_BASE * 4,
                "gate_weight_bytes": 23 * 1024,
                "up_weight_byte": U_BASE * 4,
                "up_weight_bytes": 23 * 1024,
                "down_weight_byte": D_BASE * 4,
                "down_weight_bytes": 1024,
            },
            {
                "phase": "down_k64",
                "down_weight0_byte": G_BASE * 4,
                "down_weight1_byte": (G_BASE + 256) * 4,
                "each_bytes": 1024,
            },
        ],
        "resident_numerical_intermediates": [
            {"name": name, "byte": address * 4, "bytes": 2048}
            for name, address in (("silu0", S_OUT_BASE), ("gate1", G1_BASE), ("up1", U1_BASE), ("silu1", S1_BASE))
        ],
        "phase_outputs": {"second_partial_byte": Y1_BASE * 4, "down_k64_byte": Y_BASE * 4},
        "vmem_address_end_exclusive": (Y1_BASE + 512) * 4,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    if abi["vmem_address_end_exclusive"] > 1048576:
        raise ValueError("VMEM admission failed")
    args.abi.write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"virtual_sha256": abi["phase_virtual_sha256"], "vmem_end": abi["vmem_address_end_exclusive"]}))


if __name__ == "__main__":
    main()
