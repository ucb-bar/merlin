#!/usr/bin/env python3
"""Compare serial and interleaved VMEM-only gate32 tiles in pinned npu_model."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")

    import numpy as np
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    fixture = json.loads(args.fixture_receipt.read_text())
    if (
        fixture["schema"] != "smolvla.atlas_gate_panel.v1"
        or fixture["panel_mnk"] != [32, 32, 32]
        or fixture["output_exponent"] != -16
        or sha(args.fixture_npz.read_bytes()) != fixture["fixture_sha256"]
    ):
        raise ValueError("wrong pinned gate32 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        activation = panel["activation_fp8"].copy()
        weight = panel["weight_fp8"].copy()
        expected_words = panel["expected_bf16_words"].copy()
    for key, array in (("activation_fp8", activation), ("weight_fp8", weight), ("expected_bf16_words", expected_words)):
        if array.shape != (32, 32) or sha(array.tobytes()) != fixture["arrays"][key]["sha256"]:
            raise ValueError(f"fixture {key} differs")
    output = expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    initial = bytearray((index * 13 + 71) % 256 for index in range(0x2008))
    for address, raw in (
        (0x1000, activation.tobytes()),
        (0x1400, weight.tobytes()),
        (0x1800, b"\xa5" * 2048),
        (0x2000, activation.tobytes()),
        (0x2400, weight.tobytes()),
        (0x2800, b"\xa5" * 2048),
    ):
        offset = address - 0x0FFC
        initial[offset : offset + len(raw)] = raw
    reference = bytearray(initial)
    for address in (0x1800, 0x2800):
        offset = address - 0x0FFC
        reference[offset : offset + 2048] = output

    identity = model_source_identity(args)
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    cases = {}
    for mode in ("serial", "interleaved"):
        source = Path(__file__).with_name(f"gate32_two_panel_{mode}.mlir")
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
            check=True,
        )
        words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        if len(image) > 65536:
            raise ValueError("image exceeds practical 64 KiB limit")
        program = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
        )
        if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
            raise ValueError("selected RTL revision differs")
        if (
            any(row["operation"] == "atlas.dma" for row in program["instructions"])
            or program["instructions"][-1]["operation"] != "atlas.trap"
        ):
            raise ValueError("VMEM case contains DMA or lacks final trap")
        instructions = [
            model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
        ]
        samples = []
        for _ in range(2):
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.vmem.fill_(0xCD)
            core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
            core.arch_state.halted = False
            before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            matrix = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
            vector = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
            overlap = 0
            start = core.cycle_count
            while not core.is_finished() and core.cycle_count - start < 100000:
                matrix_before, vector_before = matrix.busy_cycles, vector.busy_cycles
                core.tick()
                if matrix.busy_cycles > matrix_before and vector.busy_cycles > vector_before:
                    overlap += 1
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("model did not halt and drain")
            core.stop()
            observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
            if observed != reference:
                first = next(
                    i for i, (left, right) in enumerate(zip(observed, reference, strict=True)) if left != right
                )
                raise ValueError(f"{mode}: output, input or guard differs at VMEM {0x0FFC + first:#x}")
            dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
            busy = {
                type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if dma.busy_cycles or busy["DmaExecutionUnit"]:
                raise ValueError("VMEM program used DMA")
            cycles = core.cycle_count - start
            samples.append(
                {
                    "device_cycles": cycles,
                    "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                    "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                    "mxu0_vpu_concurrent_busy_cycles": overlap,
                    "unit_busy_cycles": busy,
                    "output_0_sha256": sha(observed[0x804:0x1004]),
                    "output_1_sha256": sha(observed[0x1804:0x2004]),
                    "dma_bytes": 0,
                }
            )
        if samples[0] != samples[1]:
            raise ValueError(f"{mode} model repetitions differ")
        cases[mode] = {
            "source_sha256": sha(source.read_bytes()),
            "program_sha256": sha(image),
            "program_bytes": len(image),
            "samples": samples,
        }
    serial = cases["serial"]["samples"][0]
    interleaved = cases["interleaved"]["samples"][0]
    if (
        serial["unit_busy_cycles"] != interleaved["unit_busy_cycles"]
        or serial["instruction_csr_delta"] != interleaved["instruction_csr_delta"]
        or serial["mxu0_vpu_concurrent_busy_cycles"] != 0
        or interleaved["mxu0_vpu_concurrent_busy_cycles"] <= 0
    ):
        raise ValueError("comparison does not isolate the same work with actual overlap")
    result = {
        "schema": "merlin.gate32_two_panel_vmem_overlap_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "provenance": "hand_scheduled_machine_mlir_not_merlin_native_binding",
        "fixture_sha256": fixture["fixture_sha256"],
        "expected_bf16_sha256": fixture["arrays"]["expected_bf16_words"]["sha256"],
        "model_source": identity,
        "vmem_window_bytes": 8192,
        "vmem_guard_bytes": 8,
        "same_prepacked_panel_twice": True,
        "requires_dram": False,
        "correctness": "both exact pretrained BF16 outputs, all inputs and guards; no DMA",
        "cases": cases,
        "cycle_reduction": serial["device_cycles"] - interleaved["device_cycles"],
        "cycle_reduction_fraction": 1 - interleaved["device_cycles"] / serial["device_cycles"],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "serial_cycles": serial["device_cycles"],
                "interleaved_cycles": interleaved["device_cycles"],
                "overlap_cycles": interleaved["mxu0_vpu_concurrent_busy_cycles"],
            }
        )
    )


if __name__ == "__main__":
    main()
