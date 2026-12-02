#!/usr/bin/env python3
"""Qualify one source-derived SiLU(gate)*up VPU tile through resident Atlas IR."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixture",
        "receipt",
        "machine-source",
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

    import numpy as np
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    receipt = json.loads(args.receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_expert_projection_tile.v1"
        or not receipt["module"].endswith(".down_proj")
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pinned expert down source fixture")
    with np.load(args.fixture, allow_pickle=False) as tile:
        gate_source = tile["source_gate_output_float32"].copy()
        up_source = tile["source_up_output_float32"].copy()
        down_source_words = tile["source_activation_bf16_words"].copy()
    if gate_source.shape != (32, 2048) or up_source.shape != (32, 2048):
        raise ValueError("wrong gate/up source shape")
    gate = torch.from_numpy(gate_source[:, :32]).to(torch.bfloat16)
    up = torch.from_numpy(up_source[:, :32]).to(torch.bfloat16)
    half, one = torch.full_like(gate, 0.5), torch.ones_like(gate)
    gate_half = RtlNumerics.mul(gate, half)
    tanh = RtlNumerics.unary("tanh", gate_half)
    silu = RtlNumerics.mul(gate_half, RtlNumerics.add(one, tanh))
    expected = RtlNumerics.mul(silu, up)
    gate_physical = pack_bf16_pair_halves(gate.view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes())
    up_physical = pack_bf16_pair_halves(up.view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes())
    expected_physical = pack_bf16_pair_halves(
        expected.view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
    )
    source_down = torch.from_numpy(down_source_words[0].view(np.int16).copy()).view(torch.bfloat16)
    source_delta = (expected.float() - source_down.float()).abs()

    source = args.machine_source.read_text()
    subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            "--verify-atlas-timing",
            str(args.machine_source),
            "-o",
            os.devnull,
        ],
        check=True,
    )
    words = subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), str(args.machine_source)], text=True
    ).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    program = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(args.machine_source)], text=True
        )
    )
    counts = Counter(row["operation"] for row in program["instructions"])
    if (
        len(image) > 65536
        or len(image) != 4 * len(program["instructions"])
        or counts["atlas.dma"]
        or counts["atlas.dma_wait"]
    ):
        raise ValueError("SiLU program violates IMEM or zero-DMA admission")
    if counts["atlas.vpu_unary"] != 1 or counts["atlas.vpu_binary"] != 4:
        raise ValueError("SiLU formula instruction count differs")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Atlas compiler source must be a clean pinned revision")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    identity = model_source_identity(args)

    vmem = bytearray(b"\xcd" * 1048576)
    vmem[0x84000:0x84800] = gate_physical
    vmem[0x84800:0x85000] = up_physical
    vmem[0x85000:0x85800] = b"\xa5" * 2048
    expected_vmem = bytearray(vmem)
    expected_vmem[0x85000:0x85800] = expected_physical
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(vmem, dtype=torch.uint8))
        core.arch_state.halted = False
        busy_before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        cycle_csr = core.arch_state.read_csrf(0xC00)
        inst_csr = core.arch_state.read_csrf(0xC01)
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("resident SiLU did not halt and drain")
        delta_cycle = (core.arch_state.read_csrf(0xC00) - cycle_csr) & 0xFFFFFFFF
        delta_inst = (core.arch_state.read_csrf(0xC01) - inst_csr) & 0xFFFFFFFF
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        if observed != expected_vmem:
            first = next(i for i, (x, y) in enumerate(zip(observed, expected_vmem, strict=True)) if x != y)
            raise ValueError(
                f"SiLU full VMEM differs at {first:#x}: actual {observed[first : first + 16].hex()} expected {expected_vmem[first : first + 16].hex()}"
            )
        cycles = core.cycle_count - start
        busy = {
            type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if cycles != delta_cycle or delta_inst <= 0 or busy["DmaExecutionUnit"]:
            raise ValueError("SiLU counters or zero-DMA failed")
        samples.append(
            {
                "cycles": cycles,
                "cycle_csr_delta": delta_cycle,
                "instruction_csr_delta": delta_inst,
                "unit_busy_cycles": busy,
                "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                "output_sha256": sha(expected_physical),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("SiLU repetitions differ")
    result = {
        "schema": "merlin.smolvla_expert_silu32_resident_model.v1",
        "execution_tier": "npu_model_only",
        "checkpoint": receipt["checkpoint"],
        "fixture_sha256": receipt["fixture_sha256"],
        "atlas_compiler_revision": atlas_revision,
        "selected_variant_inventory_sha256": sha(
            (args.atlas_source / "docs/selected-variant-inventory.json").read_bytes()
        ),
        "program_origin": "Atlas registered virtual compiler, pinned resident VMEM input/output slots",
        "source_sha256": sha(source.encode()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "imem_capacity_bytes": 65536,
        "vmem_capacity_bytes": 1048576,
        "vmem_staged_bytes": 6144,
        "vmem_address_end_exclusive": 0x85800,
        "memory_check": "all 1 MiB including unstaged bytes and guards",
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
        "formula": "RTL BF16 mul(gate,0.5), exhaustive RTL tanh LUT, RTL add(1,tanh), mul(gate_half,sum), mul(up)",
        "source_down_bf16_difference": {
            "mean_absolute": float(source_delta.mean()),
            "max_absolute": float(source_delta.max()),
            "different_words": int(torch.count_nonzero(expected.view(torch.int16) != source_down.view(torch.int16))),
        },
        "source_inputs": {"gate_physical_sha256": sha(gate_physical), "up_physical_sha256": sha(up_physical)},
        "operation_counts": dict(sorted(counts.items())),
        "model_source": identity,
        "samples": samples,
        "connected_gate_up_projections": False,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"program_bytes": len(image), "cycles": samples[0]["cycles"], "output_sha256": samples[0]["output_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
