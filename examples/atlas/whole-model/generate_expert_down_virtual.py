#!/usr/bin/env python3
"""Emit source-derived complete-K expert down virtual Atlas IR and VMEM ABI.

`dram` exercises the current registered compiler but emits DMA. `resident`
targets the proposed pinned-slot VMEM ABI and must be compiled only after
Atlas-MLIR verifies external input provenance. Neither is board execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from atlas_mlir_native.layout import pack_bf16_pair_halves

STATE = "!atlas.virtual_state"
BF16 = "!atlas.virtual_bf16"
FP8 = "!atlas.virtual_fp8"
SLOT = "!atlas.virtual_spill"
A_BASE = 135168  # fixed compiler spill frame, 4-byte VMEM words
W_BASE = A_BASE + 64 * 512
Y_BASE = W_BASE + 64 * 256


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def emit(receipt: dict, panels: int, mode: str) -> str:
    if mode not in {"dram", "resident"} or panels not in {2, 64}:
        raise ValueError("only K64 and complete K2048 expert down probes are supported")
    ac = receipt["activation_e8m0_code"]
    wc = receipt["weight_e8m0_code"]
    exponent = ac + wc - 254
    if not -126 <= exponent <= 127:
        raise ValueError("restoration exponent is not a normal BF16 power of two")
    factor_bits = (127 + exponent) << 7
    attributes = (
        "atlas.resident_vmem"
        if mode == "resident"
        else "atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2416181248 : i64"
    )
    lines = [
        f"// Pretrained down M32/N32/K{panels * 32}; {mode} virtual boundary.",
        f"// Source fixture sha256 {receipt['fixture_sha256']}",
        "module {",
        f"  func.func @expert_down_k{panels * 32}() -> {STATE} attributes {{{attributes}}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    if mode == "resident":
        for panel in range(panels):
            for name, kind, words, address in (
                (f"a_slot_{panel}", "bf16", 512, A_BASE + panel * 512),
                (f"w_slot_{panel}", "fp8", 256, W_BASE + panel * 256),
            ):
                lines.append(
                    f'    %{name} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = {address} : i32, purpose = "input", pinned = true}} : () -> {SLOT}'
                )
        lines.append(
            f'    %y_slot = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = {Y_BASE} : i32, purpose = "output", pinned = true}} : () -> {SLOT}'
        )
    state = "%s0"
    acc = None
    sequence = 0

    def io_result() -> str:
        nonlocal sequence
        sequence += 1
        return f"%s{sequence}"

    for panel in range(panels):
        a, w, packed, weight = (f"%a{panel}", f"%w{panel}", f"%packed{panel}", f"%weight{panel}")
        next_state = io_result()
        if mode == "resident":
            lines.append(
                f'    {next_state}, {a} = "atlas.virtual_restore"({state}, %a_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {BF16})'
            )
        else:
            lines.append(
                f'    {next_state}, {a} = "atlas.virtual_input_bf16"({state}) {{index = {2 * panel} : i32}} : ({STATE}) -> ({STATE}, {BF16})'
            )
        state = next_state
        next_state = io_result()
        if mode == "resident":
            lines.append(
                f'    {next_state}, {w} = "atlas.virtual_restore"({state}, %w_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
            )
        else:
            lines.append(
                f'    {next_state}, {w} = "atlas.virtual_input_fp8"({state}) {{index = {2 * panel + 1} : i32}} : ({STATE}) -> ({STATE}, {FP8})'
            )
        state = next_state
        lines.append(f'    {packed} = "atlas.virtual_pack_fp8"({a}) {{scale_code = {ac} : i32}} : ({BF16}) -> {FP8}')
        next_state = io_result()
        lines.append(
            f'    {next_state}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
        )
        state = next_state
        next_state = io_result()
        new_acc = f"%acc{panel}"
        if acc is None:
            lines.append(
                f'    {next_state}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {packed}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
            )
        else:
            lines.append(
                f'    {next_state}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {packed}, {weight}, {acc}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
            )
        state, acc = next_state, new_acc
    next_state = io_result()
    lines.append(
        f'    {next_state}, %dot = "atlas.virtual_mxu_readout_bf16"({state}, {acc}) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
    )
    state = next_state
    lines.append(f'    %factor = "atlas.virtual_vpu_splat"() {{bits = {factor_bits} : i32}} : () -> {BF16}')
    lines.append(f'    %y = "atlas.virtual_vpu_binary"(%dot, %factor) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}')
    next_state = io_result()
    if mode == "resident":
        lines.append(
            f'    {next_state} = "atlas.virtual_save"({state}, %y_slot, %y) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
        )
    else:
        lines.append(
            f'    {next_state} = "atlas.virtual_output_bf16"({state}, %y) {{index = 0 : i32}} : ({STATE}, {BF16}) -> {STATE}'
        )
    lines.extend([f"    return {next_state} : {STATE}", "  }", "}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--panels", type=int, choices=(2, 64), required=True)
    parser.add_argument("--mode", choices=("dram", "resident"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--abi", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.abi.exists():
        parser.error("outputs must be fresh")
    receipt = json.loads(args.receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_expert_projection_tile.v1"
        or not receipt["module"].endswith(".down_proj")
        or receipt["tile_mnk"] != [32, 32, 2048]
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong source-derived down fixture")
    with np.load(args.fixture, allow_pickle=False) as fixture:
        activation = fixture["source_activation_bf16_words"]
        weight = fixture["weight_fp8"]
    if activation.shape != (64, 32, 32) or weight.shape != (64, 32, 32):
        raise ValueError("wrong complete-K source geometry")
    source = emit(receipt, args.panels, args.mode)
    args.out.write_text(source)
    abi = {
        "schema": "merlin.smolvla_expert_down_virtual_abi.v1",
        "mode": args.mode,
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": sha(source.encode()),
        "virtual_sha256": sha(source.encode()),
        "panel_count": args.panels,
        "tile_mnk": [32, 32, args.panels * 32],
        "e8m0_codes": [receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]],
        "vmem_capacity_bytes": 1048576,
        "vmem_input_layout": "BF16 pair halves in a pinned 2 KiB slot per panel; FP8 weights row-major in a pinned 1 KiB slot per panel",
        "input_panels": [
            {
                "panel": p,
                "activation_byte": (A_BASE + p * 512) * 4,
                "weight_byte": (W_BASE + p * 256) * 4,
                "activation_physical_sha256": sha(pack_bf16_pair_halves(activation[p].astype("<u2").tobytes())),
                "weight_sha256": sha(weight[p].tobytes()),
            }
            for p in range(args.panels)
        ],
        "output_byte": Y_BASE * 4,
        "output_bytes": 2048,
        "vmem_staged_bytes": args.panels * 3072 + 2048,
        "vmem_address_end_exclusive": (Y_BASE + 512) * 4,
        "compiler_status": (
            "requires Atlas resident VMEM pinned-slot ABI"
            if args.mode == "resident"
            else "current pipeline lowers boundaries to DRAM/DMA; not VMEM admitted"
        ),
    }
    if abi["vmem_address_end_exclusive"] > abi["vmem_capacity_bytes"]:
        raise ValueError("VMEM admission failed")
    args.abi.write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"source_sha256": abi["source_sha256"], "vmem_staged_bytes": abi["vmem_staged_bytes"]}))


if __name__ == "__main__":
    main()
