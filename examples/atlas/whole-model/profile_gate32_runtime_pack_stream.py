#!/usr/bin/env python3
"""Profile repeated on-device BF16-to-FP8 gate tiles in pinned npu_model."""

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

from generate_gate32_runtime_pack_stream import generate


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
    parser.add_argument("--pack-wait", type=int, default=96, choices=(64, 80, 96))
    parser.add_argument("--pop-wait", type=int, default=32, choices=(32, 48))
    parser.add_argument("--scale-wait", type=int, default=64, choices=(64, 80))
    parser.add_argument("--schedule", choices=("baseline", "deferred_stores", "overlapped_stores"), default="baseline")
    parser.add_argument("--matrix-gap", type=int, default=32, choices=(0, 1, 16, 32))
    parser.add_argument("--store-wait", type=int, default=32, choices=(24, 28, 32))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    args.out_dir.mkdir(parents=True)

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
        or (fixture["activation_e8m0_code"], fixture["weight_e8m0_code"]) != (122, 116)
        or sha(args.fixture_npz.read_bytes()) != fixture["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained gate32 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        source_bf16 = panel["source_activation_bf16_words"].copy()
        activation_fp8 = panel["activation_fp8"].copy()
        weight_fp8 = panel["weight_fp8"].copy()
        expected_words = panel["expected_bf16_words"].copy()
    for key, array, dtype in (
        ("activation_fp8", activation_fp8, np.dtype("uint8")),
        ("weight_fp8", weight_fp8, np.dtype("uint8")),
        ("expected_bf16_words", expected_words, np.dtype("uint16")),
    ):
        if array.shape != (32, 32) or array.dtype != dtype or sha(array.tobytes()) != fixture["arrays"][key]["sha256"]:
            raise ValueError(f"fixture {key} differs")
    if source_bf16.shape != (32, 32) or source_bf16.dtype != np.dtype("uint16"):
        raise ValueError("source BF16 activation must be 32x32 uint16")
    output = expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    model_identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    cases = {}
    for panels in (8, 16, 32):
        source = args.out_dir / f"gate32-runtime-{panels}.mlir"
        source.write_text(
            generate(
                panels, args.pack_wait, args.pop_wait, args.scale_wait, args.schedule, args.matrix_gap, args.store_wait
            )
        )
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
            check=True,
        )
        emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in emitted)
        program = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
        )
        op_counts = Counter(row["operation"] for row in program["instructions"])
        expected_ops = {
            "atlas.vpu_pack": panels,
            "atlas.mxu_matmul": panels,
            "atlas.mxu_pop": panels,
            "atlas.vpu_binary": panels,
            "atlas.vstore": 2 * panels,
            "atlas.mxu_push": 1,
            "atlas.vload": 3,
            "atlas.vli": 1,
        }
        if any(op_counts[name] != count for name, count in expected_ops.items()):
            raise ValueError(f"missing or extra tile operations: {op_counts}")
        window = 0xC08 + 2048 * panels
        if (
            len(image) > 65536
            or window > 1024 * 1024
            or program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
            or any(row["operation"] == "atlas.dma" for row in program["instructions"])
            or program["instructions"][-1]["operation"] != "atlas.trap"
        ):
            raise ValueError("candidate exceeds image/VMEM limit or uses unexpected RTL/DMA")
        instructions = [
            model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
        ]
        initial = bytearray((index * 13 + 71) % 256 for index in range(window))
        initial[4:2052] = source_bf16.astype("<u2").tobytes()
        initial[0x804:0xC04] = weight_fp8.tobytes()
        reference = bytearray(initial)
        for index in range(panels):
            offset = 0xC04 + 2048 * index
            initial[offset : offset + 2048] = b"\xa5" * 2048
            reference[offset : offset + 2048] = output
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
            while not core.is_finished() and core.cycle_count - start < 300000:
                matrix_before, vector_before = matrix.busy_cycles, vector.busy_cycles
                core.tick()
                if matrix.busy_cycles > matrix_before and vector.busy_cycles > vector_before:
                    overlap += 1
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("runtime-pack stream did not halt and drain")
            if matrix.total_instructions != 2 * panels + 1 or vector.total_instructions != 2 * panels + 1:
                raise ValueError("MXU0 or VPU did not execute every expected tile operation")
            core.stop()
            observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
            if observed != reference:
                first = next(i for i, (got, want) in enumerate(zip(observed, reference, strict=True)) if got != want)
                raise ValueError(f"output, input, or guard differs at VMEM {0x0FFC + first:#x}")
            packed0 = bytes(core.arch_state.read_mrf_u8(2).numpy().tobytes())
            packed1 = bytes(core.arch_state.read_mrf_u8(4).numpy().tobytes())
            if packed0 != activation_fp8.tobytes() or packed1 != activation_fp8.tobytes():
                raise ValueError("final two VPU packs differ from TorchAO FP8 bytes")
            busy = {
                type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if (
                busy["DmaExecutionUnit"]
                or next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit)).busy_cycles
            ):
                raise ValueError("unexpected DMA")
            samples.append(
                {
                    "device_cycles": core.cycle_count - start,
                    "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                    "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                    "unit_busy_cycles": busy,
                    "mxu0_vpu_concurrent_busy_cycles": overlap,
                    "mxu0_engine_busy_fraction": busy["MatrixExecutionUnitSystolic"] / (core.cycle_count - start),
                    "vpu_engine_busy_fraction": busy["VectorExecutionUnit"] / (core.cycle_count - start),
                    "mxu0_executed_instructions": matrix.total_instructions,
                    "vpu_executed_instructions": vector.total_instructions,
                    "all_outputs_sha256": sha(
                        b"".join(observed[0xC04 + 2048 * i : 0xC04 + 2048 * (i + 1)] for i in range(panels))
                    ),
                    "packed_final_pair_sha256": sha(packed0 + packed1),
                    "dma_bytes": 0,
                }
            )
        if samples[0] != samples[1]:
            raise ValueError("model repetitions differ")
        cases[str(panels)] = {
            "source_sha256": sha(source.read_bytes()),
            "program_sha256": sha(image),
            "program_bytes": len(image),
            "vmem_window_bytes": window - 8,
            "operation_counts": dict(sorted(op_counts.items())),
            "useful_matmul_mac_count": panels * 32 * 32 * 32,
            "samples": samples,
        }
    result = {
        "schema": "merlin.gate32_runtime_pack_reuse_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "fixture_sha256": fixture["fixture_sha256"],
        "source_bf16_sha256": sha(source_bf16.astype("<u2").tobytes()),
        "expected_fp8_sha256": sha(activation_fp8.tobytes()),
        "expected_bf16_sha256": fixture["arrays"]["expected_bf16_words"]["sha256"],
        "model_source": model_identity,
        "vmem_guard_bytes": 8,
        "requires_dram": False,
        "pack_wait_cycles": args.pack_wait,
        "pop_wait_cycles": args.pop_wait,
        "scale_wait_cycles": args.scale_wait,
        "schedule": args.schedule,
        "matrix_gap_cycles": args.matrix_gap,
        "store_wait_cycles": args.store_wait,
        "cases": cases,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v["samples"][0]["device_cycles"] for k, v in cases.items()}))


if __name__ == "__main__":
    main()
