#!/usr/bin/env python3
"""Generate resident expert gate/up producers and ordered down K32-panel reducer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import (
    A_BASE,
    BF16,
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
    sha,
)

PANEL_A_BYTES = 2048
PANEL_W_BYTES = 1024
SPILL_FRAME_END_EXCLUSIVE = 196608 * 4


def slot(name: str, kind: str, words: int, word: int, purpose: str) -> str:
    return (
        f'    %{name} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, '
        f'slot_word = {word} : i32, purpose = "{purpose}", pinned = true}} : () -> {SLOT}'
    )


def producer(
    tile: int,
    fixture_hash: str,
    *,
    activation_word: int = A_BASE,
    full_resident: bool = False,
    m_block: int = 0,
    activation_code: int = 122,
    output_scale_bits: int = 14208,
    activation_fp8_word: int | None = None,
    interleave_gate_up: bool = False,
    prefetch_up_weight: bool = False,
    panels: int = 23,
    gate_weight_word: int = G_BASE,
    up_weight_word: int = U_BASE,
    gate_output_word: int = G_OUT_BASE,
    up_output_word: int = U_OUT_BASE,
    product_word: int = S_OUT_BASE,
    up_output_scale_bits: int | None = None,
    label: str = "expert",
) -> str:
    """Emit one gate/up/SiLUxup producer; defaults reproduce the expert K720 layout.

    ``up_output_scale_bits`` defaults to ``output_scale_bits`` (one shared BF16
    output scale); a differing value adds a separate up-projection splat.
    """
    if activation_fp8_word is not None and not full_resident:
        raise ValueError("cross-phase FP8 activation cache requires full resident VMEM")
    if interleave_gate_up and activation_fp8_word is None:
        raise ValueError("gate/up interleave requires the resident FP8 activation cache")
    if prefetch_up_weight and not interleave_gate_up:
        raise ValueError("up-weight prefetch requires gate/up interleave")
    attrs = "atlas.resident_vmem, atlas.resident_full_vmem" if full_resident else "atlas.resident_vmem"
    name = f"{label}_product_m{m_block}_{tile:02d}" if full_resident or m_block else f"{label}_product_{tile:02d}"
    up_scale_bits = output_scale_bits if up_output_scale_bits is None else up_output_scale_bits
    scale_of = {"g": "%scale", "u": "%scale" if up_scale_bits == output_scale_bits else "%up_scale"}
    lines = [
        f"// Source-derived {label} gate/up tile {tile}; numerical SiLU x up output stays in VMEM.",
        f"// Full gate/up weight fixture sha256 {fixture_hash}",
        "module {",
        f"  func.func @{name}() -> {STATE} attributes {{{attrs}}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    for panel in range(panels):
        a_kind, a_words, a_word = (
            ("fp8", 256, activation_fp8_word + 256 * panel)
            if activation_fp8_word is not None
            else ("bf16", 512, activation_word + 512 * panel)
        )
        lines.extend(
            (
                slot(f"a_slot_{panel}", a_kind, a_words, a_word, "input"),
                slot(f"g_slot_{panel}", "fp8", 256, gate_weight_word + 256 * panel, "input"),
                slot(f"u_slot_{panel}", "fp8", 256, up_weight_word + 256 * panel, "input"),
            )
        )
    lines.extend(
        (
            slot("gate_slot", "bf16", 512, gate_output_word, "output"),
            slot("up_slot", "bf16", 512, up_output_word, "output"),
            slot("product_slot", "bf16", 512, product_word + 512 * tile, "output"),
            f'    %scale = "atlas.virtual_vpu_splat"() {{bits = {output_scale_bits} : i32}} : () -> {BF16}',
            f'    %half = "atlas.virtual_vpu_splat"() {{bits = 16128 : i32}} : () -> {BF16}',
            f'    %one = "atlas.virtual_vpu_splat"() {{bits = 16256 : i32}} : () -> {BF16}',
        )
    )
    if scale_of["u"] != "%scale":
        lines.append(f'    %up_scale = "atlas.virtual_vpu_splat"() {{bits = {up_scale_bits} : i32}} : () -> {BF16}')
    state = "%s0"
    number = 0

    def next_state() -> str:
        nonlocal number
        number += 1
        return f"%s{number}"

    def projection(name: str) -> str:
        nonlocal state
        acc = ""
        for panel in range(panels):
            a, w = f"%{name}_a{panel}", f"%{name}_w{panel}"
            next_s = next_state()
            input_kind = FP8 if activation_fp8_word is not None else BF16
            lines.append(
                f'    {next_s}, {a} = "atlas.virtual_restore"({state}, %a_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {input_kind})'
            )
            state = next_s
            next_s = next_state()
            lines.append(
                f'    {next_s}, {w} = "atlas.virtual_restore"({state}, %{name}_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
            )
            state = next_s
            packed = f"%{name}_packed{panel}"
            if activation_fp8_word is None:
                lines.append(
                    f'    {packed} = "atlas.virtual_pack_fp8"({a}) {{scale_code = {activation_code} : i32}} : ({BF16}) -> {FP8}'
                )
            else:
                packed = a
            weight = f"%{name}_weight{panel}"
            next_s = next_state()
            lines.append(
                f'    {next_s}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
            )
            state = next_s
            next_s = next_state()
            new_acc = f"%{name}_acc{panel}"
            if panel == 0:
                lines.append(
                    f'    {next_s}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {packed}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                )
            else:
                lines.append(
                    f'    {next_s}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {packed}, {weight}, {acc}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                )
            state, acc = next_s, new_acc
        next_s = next_state()
        dot = f"%{name}_dot"
        lines.append(
            f'    {next_s}, {dot} = "atlas.virtual_mxu_readout_bf16"({state}, {acc}) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
        )
        state = next_s
        result = f"%{name}_result"
        lines.append(
            f'    {result} = "atlas.virtual_vpu_binary"({dot}, {scale_of[name]}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
        )
        return result

    if interleave_gate_up:
        accs = {"g": "", "u": ""}
        for panel in range(panels):
            a = f"%shared_a{panel}"
            next_s = next_state()
            lines.append(
                f'    {next_s}, {a} = "atlas.virtual_restore"({state}, %a_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
            )
            state = next_s
            loaded_weights = {}
            for name in ("g", "u"):
                w = f"%{name}_w{panel}"
                next_s = next_state()
                lines.append(
                    f'    {next_s}, {w} = "atlas.virtual_restore"({state}, %{name}_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
                )
                state = next_s
                weight = f"%{name}_weight{panel}"
                next_s = next_state()
                lines.append(
                    f'    {next_s}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
                )
                state = next_s
                loaded_weights[name] = weight
                if prefetch_up_weight:
                    continue
                new_acc = f"%{name}_acc{panel}"
                next_s = next_state()
                if panel == 0:
                    lines.append(
                        f'    {next_s}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {a}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                    )
                else:
                    lines.append(
                        f'    {next_s}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {a}, {weight}, {accs[name]}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                    )
                state, accs[name] = next_s, new_acc
            if prefetch_up_weight:
                for name in ("g", "u"):
                    weight = loaded_weights[name]
                    new_acc = f"%{name}_acc{panel}"
                    next_s = next_state()
                    if panel == 0:
                        lines.append(
                            f'    {next_s}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {a}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                        )
                    else:
                        lines.append(
                            f'    {next_s}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {a}, {weight}, {accs[name]}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                        )
                    state, accs[name] = next_s, new_acc
        results = {}
        for name in ("g", "u"):
            next_s = next_state()
            dot = f"%{name}_dot"
            lines.append(
                f'    {next_s}, {dot} = "atlas.virtual_mxu_readout_bf16"({state}, {accs[name]}) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
            )
            state = next_s
            result = f"%{name}_result"
            lines.append(
                f'    {result} = "atlas.virtual_vpu_binary"({dot}, {scale_of[name]}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
            )
            results[name] = result
        gate, up = results["g"], results["u"]
    else:
        gate = projection("g")
        next_s = next_state()
        lines.append(
            f'    {next_s} = "atlas.virtual_save"({state}, %gate_slot, {gate}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
        )
        state = next_s
        up = projection("u")
    if interleave_gate_up:
        next_s = next_state()
        lines.append(
            f'    {next_s} = "atlas.virtual_save"({state}, %gate_slot, {gate}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
        )
        state = next_s
    next_s = next_state()
    lines.append(f'    {next_s} = "atlas.virtual_save"({state}, %up_slot, {up}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}')
    state = next_s
    lines.extend(
        (
            f'    %gate_half = "atlas.virtual_vpu_binary"({gate}, %half) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %tanh = "atlas.virtual_vpu_unary"(%gate_half) {{kind = "tanh"}} : ({BF16}) -> {BF16}',
            f'    %one_plus = "atlas.virtual_vpu_binary"(%one, %tanh) {{kind = "add"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %silu = "atlas.virtual_vpu_binary"(%gate_half, %one_plus) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %product = "atlas.virtual_vpu_binary"(%silu, {up}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
        )
    )
    next_s = next_state()
    lines.append(
        f'    {next_s} = "atlas.virtual_save"({state}, %product_slot, %product) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    lines.extend((f"    return {next_s} : {STATE}", "  }", "}", ""))
    return "\n".join(lines)


def reducer(
    tiles: int,
    fixture_hash: str,
    *,
    output_word: int = Y_BASE,
    full_resident: bool = False,
    m_block: int = 0,
    n_tile: int = 0,
    activation_code: int = 122,
    output_scale_bits: int = 14208,
    product_word: int = S_OUT_BASE,
    weight_word: int = A_BASE,
    label: str = "expert",
) -> str:
    """Emit one ordered down K reducer; defaults reproduce the expert K2048 layout."""
    attrs = "atlas.resident_vmem, atlas.resident_full_vmem" if full_resident else "atlas.resident_vmem"
    name = (
        f"{label}_down_m{m_block}_n{n_tile}_k{tiles * 32}"
        if full_resident or m_block or n_tile
        else f"{label}_down_k{tiles * 32}"
    )
    lines = [
        f"// Ordered down K{tiles * 32} from {tiles} on-device BF16 SiLU x up tiles.",
        f"// Down weight fixture sha256 {fixture_hash}",
        "module {",
        f"  func.func @{name}() -> {STATE} attributes {{{attrs}}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    for index in range(tiles):
        lines.extend(
            (
                slot(f"a_slot_{index}", "bf16", 512, product_word + 512 * index, "input"),
                slot(f"w_slot_{index}", "fp8", 256, weight_word + 256 * index, "input"),
            )
        )
    lines.extend(
        (
            slot("y_slot", "bf16", 512, output_word, "output"),
            f'    %scale = "atlas.virtual_vpu_splat"() {{bits = {output_scale_bits} : i32}} : () -> {BF16}',
        )
    )
    state = "%s0"
    acc = ""
    number = 0
    for index in range(tiles):
        number += 1
        next_s = f"%s{number}"
        a = f"%a{index}"
        lines.append(
            f'    {next_s}, {a} = "atlas.virtual_restore"({state}, %a_slot_{index}) : ({STATE}, {SLOT}) -> ({STATE}, {BF16})'
        )
        state = next_s
        packed = f"%p{index}"
        lines.append(
            f'    {packed} = "atlas.virtual_pack_fp8"({a}) {{scale_code = {activation_code} : i32}} : ({BF16}) -> {FP8}'
        )
        number += 1
        next_s = f"%s{number}"
        w = f"%w{index}"
        lines.append(
            f'    {next_s}, {w} = "atlas.virtual_restore"({state}, %w_slot_{index}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
        )
        state = next_s
        number += 1
        next_s = f"%s{number}"
        weight = f"%m{index}"
        lines.append(
            f'    {next_s}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
        )
        state = next_s
        number += 1
        next_s = f"%s{number}"
        new_acc = f"%acc{index}"
        if index == 0:
            lines.append(
                f'    {next_s}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {packed}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
            )
        else:
            lines.append(
                f'    {next_s}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {packed}, {weight}, {acc}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
            )
        state, acc = next_s, new_acc
    number += 1
    next_s = f"%s{number}"
    lines.append(
        f'    {next_s}, %dot = "atlas.virtual_mxu_readout_bf16"({state}, {acc}) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
    )
    state = next_s
    lines.append(
        f'    %scaled = "atlas.virtual_vpu_binary"(%dot, %scale) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
    )
    number += 1
    next_s = f"%s{number}"
    lines.append(
        f'    {next_s} = "atlas.virtual_save"({state}, %y_slot, %scaled) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    lines.extend((f"    return {next_s} : {STATE}", "  }", "}", ""))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, choices=(4, 64), required=True)
    for name in ("full-fixture", "full-receipt", "down-fixture", "down-receipt", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    full_receipt = json.loads(args.full_receipt.read_text())
    if (
        sha(args.full_fixture.read_bytes()) != full_receipt["fixture_sha256"]
        or full_receipt["schema"] != "smolvla.expert_full_gate_up_weights.v1"
    ):
        raise ValueError("full gate/up fixture differs")
    with np.load(args.full_fixture, allow_pickle=False) as z:
        full = {name: z[name].copy() for name in z.files}
    for name, value in full.items():
        expected = full_receipt["arrays"][name]
        if list(value.shape) != expected["shape"] or sha(value.tobytes()) != expected["sha256"]:
            raise ValueError(f"full fixture array {name} differs")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    if (
        full["gate_weight_fp8"].shape != (64, 23, 32, 32)
        or full["up_weight_fp8"].shape != (64, 23, 32, 32)
        or d["weight_fp8"].shape != (64, 32, 32)
        or full_receipt["weight_e8m0_code"] != 116
        or dr["weight_e8m0_code"] != 116
    ):
        raise ValueError("full source geometry or quantization differs")
    args.out_dir.mkdir(parents=True)
    sources = {}
    for tile in range(args.tiles):
        text = producer(tile, full_receipt["fixture_sha256"])
        name = f"producer_{tile:02d}.mlir"
        (args.out_dir / name).write_text(text)
        sources[name] = sha(text.encode())
    text = reducer(args.tiles, dr["fixture_sha256"])
    name = f"down_k{args.tiles * 32}.mlir"
    (args.out_dir / name).write_text(text)
    sources[name] = sha(text.encode())
    highest = (S_OUT_BASE + 512 * args.tiles) * 4
    abi = {
        "schema": "merlin.expert_full_phased_virtual_abi.v1",
        "checkpoint": dr["checkpoint"],
        "output_scope": f"M32/N32 partial down K{args.tiles * 32} of K2048",
        "tiles": args.tiles,
        "source_fixtures": {"gate_up": full_receipt["fixture_sha256"], "down": dr["fixture_sha256"]},
        "sources_sha256": sources,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "spill_frame_end_exclusive": SPILL_FRAME_END_EXCLUSIVE,
        "vmem_highest_touched_exclusive": highest,
        "shared_activation_byte": A_BASE * 4,
        "shared_activation_bytes": 23 * PANEL_A_BYTES,
        "producer_gate_weight_byte": G_BASE * 4,
        "producer_up_weight_byte": U_BASE * 4,
        "producer_each_weight_bytes": 23 * PANEL_W_BYTES,
        "product_base_byte": S_OUT_BASE * 4,
        "product_tile_bytes": 2048,
        "down_weight_upload_byte": A_BASE * 4,
        "down_weight_bytes": args.tiles * PANEL_W_BYTES,
        "down_output_byte": Y_BASE * 4,
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
        "upload_policy": "host may write only immutable FP8 weights at halted drained phase boundaries; numerical products stay in VMEM",
    }
    if highest > SPILL_FRAME_END_EXCLUSIVE or highest > 1048576 or A_BASE * 4 + args.tiles * 1024 > S_OUT_BASE * 4:
        raise ValueError("full phased spill frame VMEM admission failed")
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"tiles": args.tiles, "vmem_highest_touched_exclusive": highest, "sources": len(sources)}))


if __name__ == "__main__":
    main()
