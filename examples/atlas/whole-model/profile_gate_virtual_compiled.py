#!/usr/bin/env python3
"""Check a registered-compiler resident-VMEM gate image against source MXU0 bits."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

from atlas_bringup_gate import digest, mxu0_target_oracle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt output must be fresh")

    import numpy as np
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    compiled = json.loads((args.compiled_dir / "receipt.json").read_text())
    source = compiled.get("source_receipt")
    if (
        compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or not isinstance(source, dict)
        or source.get("schema") != "merlin.smolvla_gate_virtual_source.v1"
        or compiled["virtual_sha256"] != source["virtual_sha256"]
    ):
        raise ValueError("not a successful registered Atlas compiler receipt")
    if compiled["requires_dram"] or compiled["dma_instruction_count"]:
        raise ValueError("compiled image uses DRAM or DMA")
    profile_contract = compiled.get("kernel_cycle_profile")
    if profile_contract is not None and (
        profile_contract.get("schema") != "atlas.dbg1_c00_delta32.v1"
        or profile_contract.get("cycle_register") != "DBG1/C11"
        or "profile-kernel-cycles=true" not in compiled["compiler_pass"]
    ):
        raise ValueError("unknown or unbound compiler cycle profile")
    panels = source["k_panels"]
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("compiled binary differs or exceeds IMEM")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        a_words = fixture["source_activation_bf16_words"][:panels]
        a_fp8 = fixture["activation_fp8"][:panels]
        w_fp8 = fixture["weight_fp8"][:panels]
    a_staged = a_words.reshape(panels, 32, 2, 16).transpose(0, 2, 1, 3).astype("<u2").tobytes()
    w_staged = w_fp8.tobytes()
    oracle_words = mxu0_target_oracle(a_fp8, w_fp8)
    expected_output = oracle_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    if (
        digest(a_staged) != source["bf16_input_staging_sha256"]
        or digest(w_staged) != source["fp8_weight_staging_sha256"]
        or digest(expected_output) != source["target_oracle_vmem_bytes_sha256"]
    ):
        raise ValueError("fixture staging or target oracle differs")
    slots = source["slots_word"]
    first = min(slots.values()) * 4 - 4
    last = (slots["gate_output"] + 512) * 4 + 4
    initial = bytearray((index * 13 + 71) % 256 for index in range(last - first))
    for panel in range(panels):
        a_at = slots[f"activation_{panel}"] * 4 - first
        w_at = slots[f"weight_{panel}"] * 4 - first
        initial[a_at : a_at + 2048] = a_staged[panel * 2048 : (panel + 1) * 2048]
        initial[w_at : w_at + 1024] = w_staged[panel * 1024 : (panel + 1) * 1024]
    out_at = slots["gate_output"] * 4 - first
    initial[out_at : out_at + 2048] = b"\xa5" * 2048
    expected = bytearray(initial)
    expected[out_at : out_at + 2048] = expected_output
    full_expected = bytearray(b"\xcd" * 1048576)
    full_expected[first:last] = expected

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("model inventory does not match compiled RTL")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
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
        core.arch_state.write_vmem(first, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled gate image failed to halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed != full_expected:
            mismatch = next(i for i, (got, want) in enumerate(zip(observed, full_expected, strict=True)) if got != want)
            raise ValueError(f"compiled gate output, input or full-VMEM guard differs at {mismatch:#x}")
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["DmaExecutionUnit"]:
            raise ValueError("DMA was active")
        sample = {
                "device_cycles": core.cycle_count - start,
                "cycle_csr": core.arch_state.read_csrf(0xC00),
                "instruction_csr": core.arch_state.read_csrf(0xC01),
                "unit_busy_cycles": busy,
                "output_sha256": digest(observed[slots["gate_output"] * 4 : slots["gate_output"] * 4 + 2048]),
                "checked_full_vmem_sha256": digest(observed),
            }
        if profile_contract is not None:
            sampled_cycle = core.arch_state.read_csrf(0xC11)
            completed = core.arch_state.read_csrf(0xC10)
            if (
                completed != 1
                or sampled_cycle < sample["device_cycles"] - 16
                or sampled_cycle > sample["device_cycles"]
                or sample["instruction_csr"] < 1
            ):
                raise ValueError("profiled program did not publish a bounded on-chip cycle interval")
            sample["kernel_cycle_delta32_dbg1"] = sampled_cycle
            sample["completion_dbg0"] = completed
        samples.append(sample)
    if samples[0] != samples[1]:
        raise ValueError("two compiled model runs differ")
    receipt = {
        "schema": "merlin.smolvla_gate_virtual_compiled_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "compiler_receipt_sha256": digest((args.compiled_dir / "receipt.json").read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "request_digest": source["request_digest"],
        "model_source": model_source_identity(args),
        "samples": samples,
        "valid_useful_mac_count": 32 * 32 * min(panels * 32, 720),
        "valid_useful_mac_per_cycle": 32 * 32 * min(panels * 32, 720) / samples[0]["device_cycles"],
        "mxu0_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"]
        / samples[0]["device_cycles"],
        "vpu_engine_busy_fraction": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / samples[0]["device_cycles"],
        "engine_busy_note": "includes in-flight pack, MXU relay, weight, readout, and VPU commands",
        "exact_target_oracle": True,
        "checked_vmem_start": 0,
        "checked_vmem_end": 1048576,
        "staged_window_start": first,
        "staged_window_end": last,
        "requires_dram": False,
        "dma_bytes": 0,
    }
    if profile_contract is not None:
        receipt["kernel_cycle_profile"] = {
            "schema": profile_contract["schema"],
            "cycle_counter": "in-program C00 snapshot delta in DBG1/C11",
            "instret_counter": "C01 after ECALL (model does not include JTAG overhead)",
            "cycle_width_bits": 32,
            "board_measured": False,
        }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"cycles": samples[0]["device_cycles"], "program_sha256": compiled["program_sha256"]}))


if __name__ == "__main__":
    main()
