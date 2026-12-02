"""Timed model probe for scalar exponent hoist and sticky domain status."""

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.software.program import InstantiableProgram

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "atlas-mlir"), str(ROOT / "atlas-mlir/python")]
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction


def main():
    torch.set_num_threads(1)
    layout = json.loads((ROOT / ".tmp/scalar-hoist-domain-layout.json").read_text())
    binary = (ROOT / ".tmp/scalar-hoist-domain.bin").read_bytes()
    inventory = json.loads((ROOT / "atlas-mlir/docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    results = []
    for label, lhs, rhs, expect_status in [
        ("admitted", 0, 0, 0),
        ("rejected_lhs", 128, 0, 1),
        ("rejected_rhs", 0, -128, 1),
    ]:
        program = InstantiableProgram(instructions)
        addrs = layout["input_addresses"] + layout["exponent_addresses"]
        chunks = [
            bytes([0x38]) * 1024,
            bytes([0x38]) * 2048,
            lhs.to_bytes(4, "little", signed=True) + bytes(2044),
            rhs.to_bytes(4, "little", signed=True) + bytes(2044),
        ]
        base = min(addrs) - 64
        end = layout["status_address"] + 2048 + 64
        memory = np.full(end - base, 0xA5, np.uint8)
        for addr, chunk in zip(addrs, chunks, strict=True):
            memory[addr - base : addr - base + len(chunk)] = np.frombuffer(chunk, np.uint8)
        program.dram_base = base
        program.memory_regions = [(0, torch.from_numpy(memory))]
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317, vmem_size=1048576
        )
        sim = Simulation(config, LoggerConfig(filename="/dev/null"), program, verbose=False)
        state = sim.core.arch_state
        try:
            state.vmem.fill_(0xCD)
            sim.run(max_cycles=2000000)
            stats = sim.get_stats()
            output = bytes(state.read_dram(layout["output_addresses"][0], layout["output_bytes"]).tolist())
            status = int.from_bytes(bytes(state.read_dram(layout["status_address"], 4).tolist()), "little")
            preserved = all(
                bytes(state.read_dram(addr, len(chunk)).tolist()) == chunk
                for addr, chunk in zip(addrs, chunks, strict=True)
            )
            print(
                label,
                "halted",
                state.halted,
                "cycles",
                stats.cycles,
                "status",
                status,
                "errors",
                stats.runtime_errors,
                "preserved",
                preserved,
                flush=True,
            )
            assert state.halted and stats.runtime_errors == 0 and status == expect_status and preserved, (
                label,
                status,
                stats.runtime_errors,
            )
            if not expect_status:
                assert output == np.full(2048, 0x4200, dtype="<u2").tobytes(), label
            results.append(
                dict(
                    case=label,
                    status=status,
                    cycles=stats.cycles,
                    dma_instructions=stats.exu_stats["DMA0"].instructions,
                    output_sha256=hashlib.sha256(output).hexdigest(),
                    input_preserved=preserved,
                )
            )
        finally:
            state.close()
    receipt = dict(
        schema="atlas.scalar_exponent_hoist_domain_probe.v1",
        program_sha256=hashlib.sha256(binary).hexdigest(),
        model_revision="74982e7c68bd28ba6505b4df37290f198102ccce",
        vmem_bytes=1048576,
        results=results,
    )
    (ROOT / ".tmp/scalar-hoist-domain-model.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
