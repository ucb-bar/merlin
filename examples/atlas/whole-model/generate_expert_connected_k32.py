#!/usr/bin/env python3
"""Emit connected pretrained gate/up K720 -> SiLU -> down K32 virtual Atlas IR."""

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
A_BASE = 135168
G_BASE = A_BASE + 23 * 512
U_BASE = G_BASE + 23 * 256
D_BASE = U_BASE + 23 * 256
Y_BASE = D_BASE + 256
G_OUT_BASE = Y_BASE + 512
U_OUT_BASE = G_OUT_BASE + 512
S_OUT_BASE = U_OUT_BASE + 512


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, receipt_path: Path, suffix: str) -> tuple[dict, dict[str, np.ndarray]]:
    receipt = json.loads(receipt_path.read_text())
    if sha(path.read_bytes()) != receipt["fixture_sha256"] or not receipt["module"].endswith(suffix):
        raise ValueError(f"wrong pinned {suffix} fixture")
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name].copy() for name in z.files}
    for name, array in arrays.items():
        recorded = receipt["arrays"][name]
        if sha(array.tobytes()) != recorded["sha256"] or list(array.shape) != recorded["shape"]:
            raise ValueError(f"{suffix} array {name} differs from receipt")
    return receipt, arrays


def emit(fixture_hashes: tuple[str, str, str]) -> str:
    gate_hash, up_hash, down_hash = fixture_hashes
    lines = [
        "// Source-derived complete gate/up K720 -> VPU SiLU -> first down K32 panel.",
        "// Down output is a K32 partial sum, not the complete K2048 projection.",
        f"// Fixture sha256 gate={gate_hash} up={up_hash} down={down_hash}",
        "module {",
        f"  func.func @expert_connected_down_k32() -> {STATE} attributes {{atlas.resident_vmem}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    for p in range(23):
        for name, kind, words, address in (
            (f"a_slot_{p}", "bf16", 512, A_BASE + 512 * p),
            (f"g_slot_{p}", "fp8", 256, G_BASE + 256 * p),
            (f"u_slot_{p}", "fp8", 256, U_BASE + 256 * p),
        ):
            lines.append(
                f'    %{name} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = {address} : i32, purpose = "input", pinned = true}} : () -> {SLOT}'
            )
    lines.append(
        f'    %d_slot = "atlas.virtual_slot"() {{kind = "fp8", words = 256 : i32, slot_word = {D_BASE} : i32, purpose = "input", pinned = true}} : () -> {SLOT}'
    )
    lines.append(
        f'    %y_slot = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = {Y_BASE} : i32, purpose = "output", pinned = true}} : () -> {SLOT}'
    )
    for name, address in (("gate_out_slot", G_OUT_BASE), ("up_out_slot", U_OUT_BASE), ("silu_out_slot", S_OUT_BASE)):
        lines.append(
            f'    %{name} = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = {address} : i32, purpose = "output", pinned = true}} : () -> {SLOT}'
        )
    lines.extend(
        [
            f'    %scale = "atlas.virtual_vpu_splat"() {{bits = 14208 : i32}} : () -> {BF16}',
            f'    %half = "atlas.virtual_vpu_splat"() {{bits = 16128 : i32}} : () -> {BF16}',
            f'    %one = "atlas.virtual_vpu_splat"() {{bits = 16256 : i32}} : () -> {BF16}',
        ]
    )
    sequence = 0
    state = "%s0"

    def result() -> str:
        nonlocal sequence
        sequence += 1
        return f"%s{sequence}"

    def projection(name: str) -> str:
        nonlocal state
        acc = None
        for panel in range(23):
            a, w = f"%{name}_a{panel}", f"%{name}_w{panel}"
            next_state = result()
            lines.append(
                f'    {next_state}, {a} = "atlas.virtual_restore"({state}, %a_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {BF16})'
            )
            state = next_state
            next_state = result()
            lines.append(
                f'    {next_state}, {w} = "atlas.virtual_restore"({state}, %{name}_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
            )
            state = next_state
            packed = f"%{name}_packed{panel}"
            lines.append(f'    {packed} = "atlas.virtual_pack_fp8"({a}) {{scale_code = 122 : i32}} : ({BF16}) -> {FP8}')
            weight = f"%{name}_weight{panel}"
            next_state = result()
            lines.append(
                f'    {next_state}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
            )
            state = next_state
            next_state = result()
            new_acc = f"%{name}_acc{panel}"
            if acc is None:
                lines.append(
                    f'    {next_state}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {packed}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                )
            else:
                lines.append(
                    f'    {next_state}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {packed}, {weight}, {acc}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
                )
            state, acc = next_state, new_acc
        next_state = result()
        dot = f"%{name}_dot"
        lines.append(
            f'    {next_state}, {dot} = "atlas.virtual_mxu_readout_bf16"({state}, {acc}) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
        )
        state = next_state
        output = f"%{name}_result"
        lines.append(
            f'    {output} = "atlas.virtual_vpu_binary"({dot}, %scale) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
        )
        return output

    gate = projection("g")
    next_state = result()
    lines.append(
        f'    {next_state} = "atlas.virtual_save"({state}, %gate_out_slot, {gate}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    state = next_state
    up = projection("u")
    next_state = result()
    lines.append(
        f'    {next_state} = "atlas.virtual_save"({state}, %up_out_slot, {up}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    state = next_state
    lines.extend(
        [
            f'    %gate_half = "atlas.virtual_vpu_binary"({gate}, %half) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %tanh = "atlas.virtual_vpu_unary"(%gate_half) {{kind = "tanh"}} : ({BF16}) -> {BF16}',
            f'    %one_plus = "atlas.virtual_vpu_binary"(%one, %tanh) {{kind = "add"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %silu = "atlas.virtual_vpu_binary"(%gate_half, %one_plus) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %down_input = "atlas.virtual_vpu_binary"(%silu, {up}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            f'    %down_packed = "atlas.virtual_pack_fp8"(%down_input) {{scale_code = 122 : i32}} : ({BF16}) -> {FP8}',
        ]
    )
    next_state = result()
    lines.append(
        f'    {next_state} = "atlas.virtual_save"({state}, %silu_out_slot, %down_input) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    state = next_state
    next_state = result()
    lines.append(
        f'    {next_state}, %down_w = "atlas.virtual_restore"({state}, %d_slot) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
    )
    state = next_state
    next_state = result()
    lines.append(
        f'    {next_state}, %down_weight = "atlas.virtual_mxu_load_weight"({state}, %down_w) {{unit = 0 : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<0>)'
    )
    state = next_state
    next_state = result()
    lines.append(
        f'    {next_state}, %down_acc = "atlas.virtual_mxu_reset"({state}, %down_packed, %down_weight) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<0>) -> ({STATE}, !atlas.virtual_mxu_acc<0>)'
    )
    state = next_state
    next_state = result()
    lines.append(
        f'    {next_state}, %down_dot = "atlas.virtual_mxu_readout_bf16"({state}, %down_acc) : ({STATE}, !atlas.virtual_mxu_acc<0>) -> ({STATE}, {BF16})'
    )
    state = next_state
    lines.append(
        f'    %down_scaled = "atlas.virtual_vpu_binary"(%down_dot, %scale) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
    )
    next_state = result()
    lines.append(
        f'    {next_state} = "atlas.virtual_save"({state}, %y_slot, %down_scaled) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
    )
    lines.extend([f"    return {next_state} : {STATE}", "  }", "}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "gate-fixture",
        "gate-receipt",
        "up-fixture",
        "up-receipt",
        "down-fixture",
        "down-receipt",
        "out",
        "abi",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.abi.exists():
        parser.error("outputs must be fresh")
    gr, g = checked(args.gate_fixture, args.gate_receipt, ".gate_proj")
    ur, u = checked(args.up_fixture, args.up_receipt, ".up_proj")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    if not np.array_equal(g["source_activation_bf16_words"], u["source_activation_bf16_words"]) or not np.array_equal(
        g["activation_fp8"], u["activation_fp8"]
    ):
        raise ValueError("gate and up source activations differ")
    if any((receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]) != (122, 116) for receipt in (gr, ur, dr)):
        raise ValueError("unsupported expert E8M0 codes")
    source = emit((gr["fixture_sha256"], ur["fixture_sha256"], dr["fixture_sha256"]))
    args.out.write_text(source)
    inputs = []
    for p in range(23):
        a = pack_bf16_pair_halves(g["source_activation_bf16_words"][p].astype("<u2").tobytes())
        inputs.extend(
            [
                {"name": f"activation_{p}", "byte": (A_BASE + 512 * p) * 4, "bytes": 2048, "sha256": sha(a)},
                {
                    "name": f"gate_weight_{p}",
                    "byte": (G_BASE + 256 * p) * 4,
                    "bytes": 1024,
                    "sha256": sha(g["weight_fp8"][p].tobytes()),
                },
                {
                    "name": f"up_weight_{p}",
                    "byte": (U_BASE + 256 * p) * 4,
                    "bytes": 1024,
                    "sha256": sha(u["weight_fp8"][p].tobytes()),
                },
            ]
        )
    inputs.append(
        {"name": "down_weight_0", "byte": D_BASE * 4, "bytes": 1024, "sha256": sha(d["weight_fp8"][0].tobytes())}
    )
    abi = {
        "schema": "merlin.smolvla_expert_connected_k32_virtual_abi.v1",
        "checkpoint": dr["checkpoint"],
        "virtual_sha256": sha(source.encode()),
        "source_fixtures": {"gate": gr["fixture_sha256"], "up": ur["fixture_sha256"], "down": dr["fixture_sha256"]},
        "source_gate_up_activation_equal": True,
        "inputs": inputs,
        "output_byte": Y_BASE * 4,
        "output_bytes": 2048,
        "intermediate_outputs": [
            {"name": "gate", "byte": G_OUT_BASE * 4, "bytes": 2048},
            {"name": "up", "byte": U_OUT_BASE * 4, "bytes": 2048},
            {"name": "silu_times_up", "byte": S_OUT_BASE * 4, "bytes": 2048},
        ],
        "vmem_staged_bytes": 23 * (2048 + 1024 + 1024) + 1024 + 4 * 2048,
        "vmem_address_end_exclusive": (S_OUT_BASE + 512) * 4,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "requires_dram": False,
        "output_scope": "M32/N32 partial down projection with only first K32 of K2048",
        "host_numerical_intermediate_bytes": 0,
        "board_runs": 0,
    }
    if abi["vmem_address_end_exclusive"] > 1048576 or abi["vmem_staged_bytes"] > 1048576:
        raise ValueError("VMEM admission failed")
    args.abi.write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"virtual_sha256": abi["virtual_sha256"], "vmem_staged_bytes": abi["vmem_staged_bytes"]}))


if __name__ == "__main__":
    main()
