#!/usr/bin/env python3
"""Check three resident compiler programs with immutable-only uploads and K64 oracle."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import (
    A_BASE,
    D_BASE,
    G_BASE,
    G_OUT_BASE,
    S_OUT_BASE,
    U_BASE,
    U_OUT_BASE,
    Y_BASE,
    checked,
    sha,
)
from generate_expert_connected_k64_phases import G1_BASE, S1_BASE, U1_BASE, Y1_BASE
from profile_expert_connected_k32 import bf16_from_words, model_weighted_dot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "gate32-fixture",
        "gate32-receipt",
        "gate64-fixture",
        "gate64-receipt",
        "up1-fixture",
        "up1-receipt",
        "up2-fixture",
        "up2-receipt",
        "down-fixture",
        "down-receipt",
        "abi",
        "first-machine",
        "second-machine",
        "down-machine",
        "second-virtual",
        "down-virtual",
        "first-model-receipt",
        "atlas-source",
        "atlas-bin",
        "model-root",
        "model-git-dir",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    g0r, g0 = checked(args.gate32_fixture, args.gate32_receipt, ".gate_proj")
    g1r, g1 = checked(args.gate64_fixture, args.gate64_receipt, ".gate_proj")
    u0r, u0 = checked(args.up1_fixture, args.up1_receipt, ".up_proj")
    u1r, u1 = checked(args.up2_fixture, args.up2_receipt, ".up_proj")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    abi = json.loads(args.abi.read_text())
    first_receipt = json.loads(args.first_model_receipt.read_text())
    if (
        abi["schema"] != "merlin.expert_connected_k64_phases.v1"
        or abi["source_fixtures"]
        != {"gate64": g1r["fixture_sha256"], "up2": u1r["fixture_sha256"], "down": dr["fixture_sha256"]}
        or g1r["reference_full_k_tile_sha256"] != g0r["fixture_sha256"]
        or u1r["first_tile_fixture_sha256"] != u0r["fixture_sha256"]
        or not np.array_equal(g0["activation_fp8"], g1["activation_fp8"])
        or not np.array_equal(g0["source_activation_bf16_words"], u0["source_activation_bf16_words"])
        or not np.array_equal(g1["weight_fp8"][0], g0["weight_fp8"])
    ):
        raise ValueError("source fixture or phase ABI mismatch")
    if (
        sha(args.second_virtual.read_bytes()) != abi["phase_virtual_sha256"]["second"]
        or sha(args.down_virtual.read_bytes()) != abi["phase_virtual_sha256"]["down_k64"]
        or first_receipt["machine_source_sha256"] != sha(args.first_machine.read_bytes())
        or first_receipt["source_fixtures"]
        != {"gate": g0r["fixture_sha256"], "up": u0r["fixture_sha256"], "down": dr["fixture_sha256"]}
    ):
        raise ValueError("virtual or first-phase source provenance mismatch")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    compiler_dirty = bool(
        subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip()
    )
    if compiler_dirty:
        raise ValueError("Atlas compiler source must be pinned and clean")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    identity = model_source_identity(args)
    binaries = []
    programs = []
    operations = []
    for path in (args.first_machine, args.second_machine, args.down_machine):
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                "--verify-atlas-generated-schedule",
                str(path),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        image = b"".join(
            struct.pack("<I", int(word, 16))
            for word in subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(path)], text=True).splitlines()
        )
        program = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(path)], text=True)
        )
        ops = Counter(row["operation"] for row in program["instructions"])
        if len(image) > 65536 or ops["atlas.dma"] or ops["atlas.dma_wait"]:
            raise ValueError("IMEM or zero-DMA admission failed")
        binaries.append(image)
        programs.append(
            InstantiableProgram(
                [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
            )
        )
        operations.append(dict(sorted(ops.items())))
    if [ops.get("atlas.mxu_matmul", 0) for ops in operations] != [47, 47, 2]:
        raise ValueError("missing connected projection or ordered K64 matmul")
    if sha(binaries[0]) != first_receipt["program_sha256"]:
        raise ValueError("first-phase model image differs from pinned K32 receipt")

    factor = torch.tensor(2.0**-16, dtype=torch.bfloat16)
    half = torch.tensor(0.5, dtype=torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    physical = lambda x: pack_bf16_pair_halves(
        x.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
    )
    layer = []
    packed = []
    for index, (gate_weight, up_weight) in enumerate(
        ((g0["weight_fp8"], u0["weight_fp8"]), (g1["weight_fp8"][1], u1["weight_fp8"]))
    ):
        gate = RtlNumerics.mul(
            bf16_from_words(model_weighted_dot(g0["activation_fp8"], gate_weight, 23)), factor.expand(32, 32)
        )
        up = RtlNumerics.mul(
            bf16_from_words(model_weighted_dot(u0["activation_fp8"], up_weight, 23)), factor.expand(32, 32)
        )
        gate_half = RtlNumerics.mul(gate, half.expand(32, 32))
        silu = RtlNumerics.mul(gate_half, RtlNumerics.add(one.expand(32, 32), RtlNumerics.unary("tanh", gate_half)))
        product = RtlNumerics.mul(silu, up)
        words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
        independent = np.fromiter(
            (pack_bf16_lane(int(x), 122) for x in words.flat), dtype=np.uint8, count=1024
        ).reshape(32, 32)
        selected = RtlNumerics.to_fp8(product, 122).contiguous().view(torch.uint8).numpy().copy()
        if not np.array_equal(independent, selected):
            raise ValueError(f"phase {index} device activation pack differs from selected RTL lane pack")
        layer.append({"gate": physical(gate), "up": physical(up), "product": physical(product)})
        packed.append(selected)
    partial = []
    for panel in range(2):
        dot = model_weighted_dot(packed[panel].reshape(1, 32, 32), d["weight_fp8"][panel : panel + 1], 1)
        partial.append(physical(RtlNumerics.mul(bf16_from_words(dot), factor.expand(32, 32))))
    ordered = np.stack(packed, axis=0)
    k64_dot = model_weighted_dot(ordered, d["weight_fp8"][:2], 2)
    down64 = physical(RtlNumerics.mul(bf16_from_words(k64_dot), factor.expand(32, 32)))
    if len(down64) != 2048 or abi["vmem_address_end_exclusive"] != 652288:
        raise ValueError("unexpected output or VMEM address bound")

    initial = bytearray(b"\xcd" * 1048576)
    for panel in range(23):
        initial[(A_BASE + 512 * panel) * 4 : (A_BASE + 512 * panel) * 4 + 2048] = pack_bf16_pair_halves(
            g0["source_activation_bf16_words"][panel].astype("<u2").tobytes()
        )
        initial[(G_BASE + 256 * panel) * 4 : (G_BASE + 256 * panel) * 4 + 1024] = g0["weight_fp8"][panel].tobytes()
        initial[(U_BASE + 256 * panel) * 4 : (U_BASE + 256 * panel) * 4 + 1024] = u0["weight_fp8"][panel].tobytes()
    initial[D_BASE * 4 : D_BASE * 4 + 1024] = d["weight_fp8"][0].tobytes()
    for address in (Y_BASE, G_OUT_BASE, U_OUT_BASE, S_OUT_BASE, G1_BASE, U1_BASE, S1_BASE, Y1_BASE):
        initial[address * 4 : address * 4 + 2048] = b"\xa5" * 2048

    torch.set_num_threads(1)
    runs = []
    for run_index in range(2):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317 + 402 * run_index
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        expected = bytearray(initial)
        phase_receipts = []
        for phase_index, program in enumerate(programs):
            uploads = []
            if phase_index == 1:
                for panel in range(23):
                    uploads.extend(
                        [
                            (G_BASE * 4 + panel * 1024, g1["weight_fp8"][1, panel].tobytes()),
                            (U_BASE * 4 + panel * 1024, u1["weight_fp8"][panel].tobytes()),
                        ]
                    )
                uploads.append((D_BASE * 4, d["weight_fp8"][1].tobytes()))
            if phase_index == 2:
                uploads = [
                    (G_BASE * 4, d["weight_fp8"][0].tobytes()),
                    ((G_BASE + 256) * 4, d["weight_fp8"][1].tobytes()),
                ]
            for byte, raw in uploads:
                if byte < G_BASE * 4 or byte + len(raw) > Y_BASE * 4:
                    raise ValueError("host upload outside immutable weight region")
                core.arch_state.write_vmem(0, byte, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                expected[byte : byte + len(raw)] = raw
            if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != expected:
                raise ValueError("VMEM changed beyond immutable weight upload before phase")
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            start = core.cycle_count
            c0 = core.arch_state.read_csrf(0xC00)
            i0 = core.arch_state.read_csrf(0xC01)
            busy0 = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            while not core.is_finished() and core.cycle_count - start < 300000:
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {phase_index} did not halt and drain")
            if phase_index == 0:
                for name, address in (("gate", G_OUT_BASE), ("up", U_OUT_BASE), ("product", S_OUT_BASE)):
                    expected[address * 4 : address * 4 + 2048] = layer[0][name]
                expected[Y_BASE * 4 : Y_BASE * 4 + 2048] = partial[0]
            elif phase_index == 1:
                for name, address in (("gate", G1_BASE), ("up", U1_BASE), ("product", S1_BASE)):
                    expected[address * 4 : address * 4 + 2048] = layer[1][name]
                expected[Y1_BASE * 4 : Y1_BASE * 4 + 2048] = partial[1]
            else:
                expected[Y_BASE * 4 : Y_BASE * 4 + 2048] = down64
            observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            if observed != expected:
                first = next(i for i, (x, y) in enumerate(zip(observed, expected, strict=True)) if x != y)
                raise ValueError(
                    f"phase {phase_index} full VMEM mismatch at {first:#x}: actual={observed[first : first + 16].hex()} expected={expected[first : first + 16].hex()}"
                )
            cycles = core.cycle_count - start
            cdelta = (core.arch_state.read_csrf(0xC00) - c0) & 0xFFFFFFFF
            idelta = (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if cdelta != cycles or idelta <= 0 or busy["DmaExecutionUnit"]:
                raise ValueError("counter or zero-DMA failure")
            phase_receipts.append(
                {
                    "phase": ("first", "second", "down_k64")[phase_index],
                    "cycles": cycles,
                    "cycle_csr_delta": cdelta,
                    "instruction_csr_delta": idelta,
                    "unit_busy_cycles": busy,
                    "mxu0_busy_duty": busy["MatrixExecutionUnitSystolic"] / cycles,
                    "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                    "immutable_upload_bytes": sum(len(raw) for _, raw in uploads),
                    "vmem_sha256": sha(observed),
                    "output_sha256": sha((partial[0], partial[1], down64)[phase_index]),
                }
            )
        core.stop()
        runs.append(phase_receipts)
    if runs[0] != runs[1]:
        raise ValueError("two pinned phased runs differ")
    total_cycles = sum(phase["cycles"] for phase in runs[0])
    total_mxu_busy = sum(phase["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] for phase in runs[0])
    total_vpu_busy = sum(phase["unit_busy_cycles"]["VectorExecutionUnit"] for phase in runs[0])
    useful_final_macs = 4 * 32 * 32 * 720 + 32 * 32 * 64
    result = {
        "schema": "merlin.expert_connected_k64_phased_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "checkpoint": dr["checkpoint"],
        "source_fixtures": abi["source_fixtures"],
        "abi_sha256": sha(args.abi.read_bytes()),
        "atlas_compiler_revision": atlas_revision,
        "atlas_compiler_source_clean": not compiler_dirty,
        "atlas_opt_sha256": sha((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": sha((args.atlas_bin / "atlas-emit").read_bytes()),
        "selected_variant_inventory_sha256": sha(
            (args.atlas_source / "docs/selected-variant-inventory.json").read_bytes()
        ),
        "model_source": identity,
        "model_random_init_seeds": [317, 719],
        "phase_virtual_sha256": abi["phase_virtual_sha256"],
        "first_model_receipt_sha256": sha(args.first_model_receipt.read_bytes()),
        "machine_source_sha256": [
            sha(p.read_bytes()) for p in (args.first_machine, args.second_machine, args.down_machine)
        ],
        "program_sha256": [sha(x) for x in binaries],
        "program_bytes": [len(x) for x in binaries],
        "operations": operations,
        "vmem_capacity_bytes": 1048576,
        "vmem_address_end_exclusive": 652288,
        "imem_capacity_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "host_numerical_intermediate_bytes": 0,
        "phase_transition": "same model Core; halt/drain; model host writes only immutable FP8 weight slots; replace IMEM; reset fetch/control without resetting VMEM",
        "physical_transport_qualified": False,
        "phase_cycle_sum_excludes_host_upload_and_imem_reload": total_cycles,
        "useful_final_macs": useful_final_macs,
        "useful_final_macs_per_device_cycle": useful_final_macs / total_cycles,
        "aggregate_mxu0_busy_duty": total_mxu_busy / total_cycles,
        "aggregate_vpu_busy_duty": total_vpu_busy / total_cycles,
        "redundant_macs_note": "first and second producer programs also compute unused K32 down partials; they are excluded from useful_final_macs",
        "oracle": "independent ordered BF16 fma_bits for K720 gate/up channel tiles and K64 down, selected RTL VPU scaling/tanh/mul and independent FP8 lane packing",
        "intermediate_sha256": [{name: sha(raw) for name, raw in outputs.items()} for outputs in layer],
        "down_k64_output_sha256": sha(down64),
        "runs": runs,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_bytes": result["program_bytes"],
                "cycles": [x["cycles"] for x in runs[0]],
                "down_k64_output_sha256": sha(down64),
            }
        )
    )


if __name__ == "__main__":
    main()
