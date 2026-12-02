#!/usr/bin/env python3
"""Qualify resident pretrained expert producer phases and ordered down reduction."""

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
    G_BASE,
    G_OUT_BASE,
    S_OUT_BASE,
    U_BASE,
    U_OUT_BASE,
    Y_BASE,
    checked,
    sha,
)
from profile_expert_connected_k32 import bf16_from_words, model_weighted_dot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, choices=(4, 64), required=True)
    for name in (
        "phase-dir",
        "full-fixture",
        "full-receipt",
        "activation-fixture",
        "activation-receipt",
        "down-fixture",
        "down-receipt",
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

    full_receipt = json.loads(args.full_receipt.read_text())
    if (
        sha(args.full_fixture.read_bytes()) != full_receipt["fixture_sha256"]
        or full_receipt["schema"] != "smolvla.expert_full_gate_up_weights.v1"
    ):
        raise ValueError("full pretrained gate/up fixture differs")
    with np.load(args.full_fixture, allow_pickle=False) as z:
        full = {name: z[name].copy() for name in z.files}
    for name, value in full.items():
        expected = full_receipt["arrays"][name]
        if list(value.shape) != expected["shape"] or sha(value.tobytes()) != expected["sha256"]:
            raise ValueError(f"source array {name} differs")
    ar, a = checked(args.activation_fixture, args.activation_receipt, ".gate_proj")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    abi = json.loads((args.phase_dir / "abi.json").read_text())
    if (
        abi["schema"] != "merlin.expert_full_phased_virtual_abi.v1"
        or abi["tiles"] != args.tiles
        or abi["source_fixtures"] != {"gate_up": full_receipt["fixture_sha256"], "down": dr["fixture_sha256"]}
        or ar["checkpoint"] != full_receipt["checkpoint"]
        or dr["checkpoint"] != full_receipt["checkpoint"]
    ):
        raise ValueError("source or ABI mismatch")
    # The activation is shared by gate and up. The source fixture already
    # establishes TorchAO packing; each program repacks BF16 on the VPU.
    if a["source_activation_bf16_words"].shape != (23, 32, 32):
        raise ValueError("activation source geometry differs")
    sources = [args.phase_dir / f"producer_{i:02d}.mlir" for i in range(args.tiles)]
    sources.append(args.phase_dir / f"down_k{args.tiles * 32}.mlir")
    for source in sources:
        if sha(source.read_bytes()) != abi["sources_sha256"][source.name]:
            raise ValueError(f"virtual source {source.name} differs from ABI")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Atlas compiler source must be clean")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    model_identity = model_source_identity(args)
    binaries = []
    programs = []
    machine_sha = []
    operation_counts = []
    for source in sources:
        machine = source.with_suffix(".compiled.mlir")
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                "--verify-atlas-generated-schedule",
                str(machine),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        raw = b"".join(
            struct.pack("<I", int(word, 16))
            for word in subprocess.check_output(
                [str(args.atlas_bin / "atlas-emit"), str(machine)], text=True
            ).splitlines()
        )
        decoded = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)], text=True)
        )
        counts = Counter(row["operation"] for row in decoded["instructions"])
        if len(raw) > 65536 or counts["atlas.dma"] or counts["atlas.dma_wait"]:
            raise ValueError("IMEM/zero-DMA gate failed")
        if counts["atlas.mxu_matmul"] != (46 if source != sources[-1] else args.tiles):
            raise ValueError("unexpected matrix work in phased program")
        binaries.append(raw)
        machine_sha.append(sha(machine.read_bytes()))
        programs.append(
            InstantiableProgram(
                [model_instruction(row, inventory, isa) for row in decode_binary(inventory, raw)["instructions"]]
            )
        )
        operation_counts.append(dict(sorted(counts.items())))
    physical = lambda x: pack_bf16_pair_halves(
        x.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
    )
    factor = torch.tensor(2.0**-16, dtype=torch.bfloat16)
    half = torch.tensor(0.5, dtype=torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    expected_products = []
    expected_gate = []
    expected_up = []
    packed = []
    torch.set_num_threads(1)
    for tile in range(args.tiles):
        gate = RtlNumerics.mul(
            bf16_from_words(model_weighted_dot(a["activation_fp8"], full["gate_weight_fp8"][tile], 23)),
            factor.expand(32, 32),
        )
        up = RtlNumerics.mul(
            bf16_from_words(model_weighted_dot(a["activation_fp8"], full["up_weight_fp8"][tile], 23)),
            factor.expand(32, 32),
        )
        gate_half = RtlNumerics.mul(gate, half.expand(32, 32))
        silu = RtlNumerics.mul(gate_half, RtlNumerics.add(one.expand(32, 32), RtlNumerics.unary("tanh", gate_half)))
        product = RtlNumerics.mul(silu, up)
        words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
        independent = np.fromiter(
            (pack_bf16_lane(int(x), 122) for x in words.flat), dtype=np.uint8, count=1024
        ).reshape(32, 32)
        selected = RtlNumerics.to_fp8(product, 122).contiguous().view(torch.uint8).numpy().copy()
        if not np.array_equal(selected, independent):
            raise ValueError(f"tile {tile} activation pack differs from independent lane oracle")
        expected_gate.append(physical(gate))
        expected_up.append(physical(up))
        expected_products.append(physical(product))
        packed.append(selected)
    ordered = model_weighted_dot(np.stack(packed), d["weight_fp8"][: args.tiles], args.tiles)
    expected_down = physical(RtlNumerics.mul(bf16_from_words(ordered), factor.expand(32, 32)))

    expected = bytearray(b"\xcd" * 1048576)
    for panel in range(23):
        start = (A_BASE + 512 * panel) * 4
        expected[start : start + 2048] = pack_bf16_pair_halves(
            a["source_activation_bf16_words"][panel].astype("<u2").tobytes()
        )
    for panel in range(23):
        expected[(G_BASE + 256 * panel) * 4 : (G_BASE + 256 * panel) * 4 + 1024] = full["gate_weight_fp8"][
            0, panel
        ].tobytes()
        expected[(U_BASE + 256 * panel) * 4 : (U_BASE + 256 * panel) * 4 + 1024] = full["up_weight_fp8"][
            0, panel
        ].tobytes()
    for byte in (Y_BASE * 4, G_OUT_BASE * 4, U_OUT_BASE * 4):
        expected[byte : byte + 2048] = b"\xa5" * 2048
    for tile in range(args.tiles):
        byte = (S_OUT_BASE + 512 * tile) * 4
        expected[byte : byte + 2048] = b"\xa5" * 2048
    initial = bytes(expected)
    runs = []
    for run_index in range(2):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317 + 402 * run_index
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        expected = bytearray(initial)
        phases = []
        for phase, program in enumerate(programs):
            uploads = []
            if phase and phase < args.tiles:
                for panel in range(23):
                    uploads.extend(
                        (
                            (G_BASE * 4 + panel * 1024, full["gate_weight_fp8"][phase, panel].tobytes()),
                            (U_BASE * 4 + panel * 1024, full["up_weight_fp8"][phase, panel].tobytes()),
                        )
                    )
            elif phase == args.tiles:
                for panel in range(args.tiles):
                    uploads.append((A_BASE * 4 + panel * 1024, d["weight_fp8"][panel].tobytes()))
            for byte, raw in uploads:
                if phase < args.tiles and not (G_BASE * 4 <= byte and byte + len(raw) <= Y_BASE * 4):
                    raise ValueError("producer upload leaves immutable weight span")
                if phase == args.tiles and not (A_BASE * 4 <= byte and byte + len(raw) <= S_OUT_BASE * 4):
                    raise ValueError("down upload touches numerical product region")
                core.arch_state.write_vmem(0, byte, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                expected[byte : byte + len(raw)] = raw
            if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != expected:
                raise ValueError(f"phase {phase} host staging changed other VMEM bytes")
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
                raise RuntimeError(f"phase {phase} did not halt/drain")
            if phase < args.tiles:
                expected[G_OUT_BASE * 4 : G_OUT_BASE * 4 + 2048] = expected_gate[phase]
                expected[U_OUT_BASE * 4 : U_OUT_BASE * 4 + 2048] = expected_up[phase]
                byte = (S_OUT_BASE + 512 * phase) * 4
                expected[byte : byte + 2048] = expected_products[phase]
                output_sha = sha(expected_products[phase])
            else:
                expected[Y_BASE * 4 : Y_BASE * 4 + 2048] = expected_down
                output_sha = sha(expected_down)
            observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            if observed != expected:
                first = next(
                    i for i, (actual, want) in enumerate(zip(observed, expected, strict=True)) if actual != want
                )
                raise ValueError(
                    f"phase {phase} VMEM mismatch at {first:#x}: got={observed[first : first + 16].hex()} want={expected[first : first + 16].hex()}"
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
                raise ValueError("counters or zero-DMA gate failed")
            phases.append(
                {
                    "phase": phase,
                    "cycles": cycles,
                    "cycle_csr_delta": cdelta,
                    "instruction_csr_delta": idelta,
                    "immutable_upload_bytes": sum(len(raw) for _, raw in uploads),
                    "unit_busy_cycles": busy,
                    "mxu0_busy_duty": busy["MatrixExecutionUnitSystolic"] / cycles,
                    "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                    "output_sha256": output_sha,
                    "vmem_sha256": sha(observed),
                }
            )
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("pinned model runs differ")
    total_cycles = sum(p["cycles"] for p in runs[0])
    mxu_busy = sum(p["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] for p in runs[0])
    vpu_busy = sum(p["unit_busy_cycles"]["VectorExecutionUnit"] for p in runs[0])
    useful_macs = 2 * args.tiles * 32 * 32 * 720 + 32 * 32 * (args.tiles * 32)
    result = {
        "schema": "merlin.expert_full_phased_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "output_scope": abi["output_scope"],
        "tiles": args.tiles,
        "checkpoint": dr["checkpoint"],
        "source_fixtures": abi["source_fixtures"],
        "abi_sha256": sha((args.phase_dir / "abi.json").read_bytes()),
        "virtual_sha256": abi["sources_sha256"],
        "machine_source_sha256": machine_sha,
        "program_sha256": [sha(x) for x in binaries],
        "program_bytes": [len(x) for x in binaries],
        "operation_counts": operation_counts,
        "atlas_compiler_revision": atlas_revision,
        "atlas_opt_sha256": sha((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": sha((args.atlas_bin / "atlas-emit").read_bytes()),
        "selected_variant_inventory_sha256": sha(
            (args.atlas_source / "docs/selected-variant-inventory.json").read_bytes()
        ),
        "model_source": model_identity,
        "random_init_seeds": [317, 719],
        "vmem_capacity_bytes": 1048576,
        "vmem_highest_touched_exclusive": abi["vmem_highest_touched_exclusive"],
        "imem_capacity_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "host_numerical_intermediate_bytes": 0,
        "physical_upload_transport_qualified": False,
        "phase_transition": "same model Core; halt/drain; host writes only immutable FP8 weights; replace IMEM; reset fetch/control without resetting VMEM",
        "memory_check": "every byte of 1 MiB VMEM checked after each upload and each executed phase",
        "oracle": "ordered selected RTL BF16 fma_bits for complete gate/up K720 per channel tile and final down K, selected VPU BF16 tanh/mul and independent FP8 lane pack",
        "product_sha256": [sha(x) for x in expected_products],
        "down_output_sha256": sha(expected_down),
        "device_cycles_excluding_uploads": total_cycles,
        "useful_final_macs": useful_macs,
        "useful_final_macs_per_device_cycle": useful_macs / total_cycles,
        "aggregate_mxu0_busy_duty": mxu_busy / total_cycles,
        "aggregate_vpu_busy_duty": vpu_busy / total_cycles,
        "runs": runs,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"tiles": args.tiles, "device_cycles": total_cycles, "down_output_sha256": sha(expected_down)}))


if __name__ == "__main__":
    main()
