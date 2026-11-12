#!/usr/bin/env python3
"""Replay a Merlin/Atlas compiled unit ablation against full-VMEM RTL numerics."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

from atlas_bringup_gate import digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sparse-backgrounds",
        action="store_true",
        help="prove sparse host staging with two distinct nonzero omitted-VMEM fills",
    )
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
        source["schema"] != "merlin.smolvla_unit_util_source.v1"
        or source["mode"] not in ("mxu0", "mxu1", "vpu")
        or source["requires_dram"]
        or source["dma_instruction_count"]
        or compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["source_receipt_sha256"] != digest(source_path.read_bytes())
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
        or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
    ):
        raise ValueError("not a profiled, source-bound, no-DRAM compiler image")
    if (
        source["valid_mac_count"] < 0
        or source["valid_mac_count"] > source.get("issued_mac_count", source["valid_mac_count"])
        or source.get("vpu_valid_lane_ops", 0) < 0
        or source.get("vpu_valid_lane_ops", 0) > source.get("vpu_issued_lane_ops", source.get("vpu_valid_lane_ops", 0))
    ):
        raise ValueError("source-valid work exceeds physically issued work")
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("program differs or exceeds practical IMEM")
    initial = (args.source_dir / "vmem-input.bin").read_bytes()
    expected = (args.source_dir / "vmem-expected.bin").read_bytes()
    first, last = source["window_start"], source["window_end"]
    if (
        len(initial) != len(expected)
        or len(initial) != last - first
        or digest(initial) != source["input_sha256"]
        or digest(expected) != source["expected_sha256"]
        or first < 0
        or last > 1048576
    ):
        raise ValueError("source VMEM window differs")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected Atlas RTL differs")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    torch.set_num_threads(1)
    samples = []
    backgrounds = (0x5A, 0xA7) if args.sparse_backgrounds else (0xCD, 0xCD)
    for seed, background in zip((317, 719), backgrounds, strict=True):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(background)
        core.arch_state.write_vmem(first, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        prelaunch_full_vmem = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        prelaunch_full_vmem_sha256 = digest(prelaunch_full_vmem)
        expected_full = bytearray(prelaunch_full_vmem)
        expected_full[first:last] = expected
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled unit ablation did not halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed != expected_full:
            mismatch = next(i for i, (got, want) in enumerate(zip(observed, expected_full, strict=True)) if got != want)
            raise ValueError(
                f"{source['mode']} output or full-VMEM guard differs at {mismatch:#x}: "
                f"got {observed[mismatch]:02x}, want {expected_full[mismatch]:02x}; "
                f"observed32={observed[mismatch : mismatch + 32].hex()} "
                f"expected32={expected_full[mismatch : mismatch + 32].hex()}"
            )
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        selected = (
            "MatrixExecutionUnitSystolic"
            if source["mode"] == "mxu0"
            else "MatrixExecutionUnitInner"
            if source["mode"] == "mxu1"
            else "VectorExecutionUnit"
        )
        others = {"MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit"} - {selected}
        if busy["DmaExecutionUnit"] or busy[selected] <= 0 or any(busy[name] for name in others):
            raise ValueError(f"unit isolation failed: {busy}")
        cycles = core.cycle_count - start
        kernel_cycles = core.arch_state.read_csrf(0xC11)
        instret = core.arch_state.read_csrf(0xC01)
        if core.arch_state.read_csrf(0xC10) != 1 or not cycles - 16 <= kernel_cycles <= cycles or instret <= 0:
            raise ValueError("compiler cycle profile contract failed")
        samples.append(
            {
                "init_seed": seed,
                "omitted_vmem_fill_byte": background,
                "device_cycles": cycles,
                "kernel_cycle_delta32_dbg1": kernel_cycles,
                "instruction_csr": instret,
                "prelaunch_full_vmem_sha256": prelaunch_full_vmem_sha256,
                "unit_busy_cycles": busy,
                "checked_full_vmem_sha256": digest(observed),
                "checked_window_sha256": digest(observed[first:last]),
            }
        )
    varying = {"init_seed", "omitted_vmem_fill_byte", "prelaunch_full_vmem_sha256", "checked_full_vmem_sha256"}
    if {key: value for key, value in samples[0].items() if key not in varying} != {
        key: value for key, value in samples[1].items() if key not in varying
    }:
        raise ValueError("two seeded model replays differ")
    receipt = {
        "schema": "merlin.smolvla_unit_util_compiled_model.v1",
        "execution_tier": "npu_model_only",
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1",
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "board_runs": 0,
        "mode": source["mode"],
        "source_receipt_sha256": digest(source_path.read_bytes()),
        "compiler_receipt_sha256": digest(compile_path.read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "model_source": model_source_identity(args),
        "samples": samples,
        "valid_mac_count": source["valid_mac_count"],
        "issued_mac_count": source.get("issued_mac_count", source["valid_mac_count"]),
        "vpu_scale_elements": source.get("vpu_scale_elements", 0),
        "vpu_valid_lane_ops": source.get("vpu_valid_lane_ops", source.get("vpu_scale_elements", 0)),
        "vpu_issued_lane_ops": source.get("vpu_issued_lane_ops", source.get("vpu_scale_elements", 0)),
        "vpu_op_class_counts": source.get("vpu_op_class_counts", {}),
        "requires_dram": False,
        "dma_bytes": 0,
        "checked_full_vmem_bytes": 1048576,
        "sparse_host_staging_verified": args.sparse_backgrounds,
        "omitted_vmem_backgrounds": list(backgrounds),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "mode": source["mode"],
                "cycles": samples[0]["device_cycles"],
                "profile_cycles": samples[0]["kernel_cycle_delta32_dbg1"],
                "instret": samples[0]["instruction_csr"],
                "busy": samples[0]["unit_busy_cycles"],
            }
        )
    )


if __name__ == "__main__":
    main()
