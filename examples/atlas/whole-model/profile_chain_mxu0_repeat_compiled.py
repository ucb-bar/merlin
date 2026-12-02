#!/usr/bin/env python3
"""Replay a synthetic, source-panel MXU0 saturation image with full-VMEM checks."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest
from emit_chain_mxu0_repeat_virtual import _physical_bf16
from emit_unit_utilization_virtual import mxu0_raw_oracle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-dir", "compiled-dir", "atlas-source", "model-root", "model-git-dir", "fixture-npz"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("model receipt output must be fresh")

    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    source_path = args.source_dir / "receipt.json"
    compile_path = args.compiled_dir / "receipt.json"
    source = json.loads(source_path.read_text())
    compiled = json.loads(compile_path.read_text())
    if (
        source["schema"] != "merlin.smolvla_chain_mxu0_repeat_source.v1"
        or source["scope"] != "synthetic_repeated_source_panel_diagnostic_not_model_operator"
        or source["requires_dram"]
        or source["dma_instruction_count"]
        or compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["source_receipt_sha256"] != digest(source_path.read_bytes())
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
        or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
    ):
        raise ValueError("not a profiled, source-bound, no-DRAM synthetic image")
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("program differs or exceeds practical IMEM")
    initial = (args.source_dir / "vmem-input.bin").read_bytes()
    expected = (args.source_dir / "vmem-expected.bin").read_bytes()
    first, last = source["window_start"], source["window_end"]
    if (
        len(initial) != len(expected)
        or len(initial) != last - first
        or digest(initial) != source["input_window_sha256"]
        or digest(expected) != source["expected_window_sha256"]
        or first < 0
        or last > 1048576
    ):
        raise ValueError("source VMEM window differs")
    if digest(args.fixture_npz.read_bytes()) != source["fixture_sha256"]:
        raise ValueError("source fixture differs")
    slots = source["slots_word"]
    repeats = source["repeats"]
    with np.load(args.fixture_npz, allow_pickle=False) as arrays:
        a = arrays["activation_fp8"]
        w = arrays["weight_fp8"]
        if list(a.shape) != [50, 720] or list(w.shape) != [128, 720]:
            raise ValueError("source gate panel shape differs")
        weights = np.repeat(w[None, :32, :32], repeats, axis=0)
        for m, rows in enumerate((a[:32, :32], a[32:50, :32])):
            panel = np.zeros((32, 32), dtype=np.uint8)
            panel[: len(rows)] = rows
            raw = _physical_bf16(mxu0_raw_oracle(np.repeat(panel[None], repeats, axis=0), weights))
            at = slots[f"raw_result_{m}"] * 4 - first
            if digest(raw) != source["output_sha256"][m] or expected[at : at + 2048] != raw:
                raise ValueError("independent repeated-panel output oracle differs")
    full_expected = bytearray(b"\xcd" * 1048576)
    full_expected[first:last] = expected
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected Atlas RTL differs")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    torch.set_num_threads(1)
    samples = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(first, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        prelaunch_sha = digest(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("synthetic compiled image did not halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed != full_expected:
            mismatch = next(i for i, (got, want) in enumerate(zip(observed, full_expected, strict=True)) if got != want)
            raise ValueError(f"output or full-VMEM guard differs at {mismatch:#x}")
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["MatrixExecutionUnitSystolic"] <= 0 or any(
            busy[name] for name in ("MatrixExecutionUnitInner", "VectorExecutionUnit", "DmaExecutionUnit")
        ):
            raise ValueError(f"MXU0 isolation failed: {busy}")
        cycles = core.cycle_count - start
        target_cycles = core.arch_state.read_csrf(0xC11)
        if core.arch_state.read_csrf(0xC10) != 1 or not cycles - 16 <= target_cycles <= cycles:
            raise ValueError("compiler profile window failed")
        samples.append(
            {
                "seed": seed,
                "device_cycles": cycles,
                "kernel_cycle_delta32_dbg1": target_cycles,
                "instruction_csr": core.arch_state.read_csrf(0xC01),
                "prelaunch_full_vmem_sha256": prelaunch_sha,
                "checked_full_vmem_sha256": digest(observed),
                "unit_busy_cycles": busy,
            }
        )
    if any(
        {k: v for k, v in row.items() if k != "seed"} != {k: v for k, v in samples[0].items() if k != "seed"}
        for row in samples[1:]
    ):
        raise ValueError("seeded model replays differ")
    target_cycles = samples[0]["kernel_cycle_delta32_dbg1"]
    receipt = {
        "schema": "merlin.smolvla_chain_mxu0_repeat_model.v1",
        "scope": source["scope"],
        "execution_tier": "npu_model_only",
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1",
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "source_receipt_sha256": digest(source_path.read_bytes()),
        "compiler_receipt_sha256": digest(compile_path.read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "model_source": model_source_identity(args),
        "repeats": repeats,
        "samples": samples,
        "synthetic_operator_valid_macs": source["synthetic_operator_valid_macs"],
        "source_model_useful_macs": None,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "synthetic_valid_mac_per_target_cycle": source["synthetic_operator_valid_macs"] / target_cycles,
        "synthetic_nominal_mxu0_peak_fraction": source["synthetic_operator_valid_macs"] / (1024 * target_cycles),
        "board_runs": 0,
        "requires_dram": False,
        "dma_bytes": 0,
        "checked_full_vmem_bytes": 1048576,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "repeats": repeats,
                "target_cycles": target_cycles,
                "instret": samples[0]["instruction_csr"],
                "synthetic_peak_fraction": receipt["synthetic_nominal_mxu0_peak_fraction"],
            }
        )
    )


if __name__ == "__main__":
    main()
