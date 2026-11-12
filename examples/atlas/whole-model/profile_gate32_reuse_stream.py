#!/usr/bin/env python3
"""Check repeated, reused pretrained gate tiles in the pinned Atlas model."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

from generate_gate32_reuse_stream import generate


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
    parser.add_argument("--store-delay", type=int, default=64, choices=(1, 8, 16, 32, 48, 64))
    parser.add_argument("--matrix-wait", type=int, default=160, choices=(64, 80, 96, 112, 128, 144, 160))
    parser.add_argument("--pop-wait", type=int, default=64, choices=(16, 32, 48, 64))
    parser.add_argument("--vpu-wait", type=int, default=128, choices=(32, 48, 64, 96, 128))
    parser.add_argument("--unit", type=int, default=0, choices=(0, 1))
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
        raise ValueError("expected pinned 122/116 pretrained gate32 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        activation = panel["activation_fp8"].copy()
        weight = panel["weight_fp8"].copy()
        expected_words = panel["expected_bf16_words"].copy()
    for key, array in (
        ("activation_fp8", activation),
        ("weight_fp8", weight),
        ("expected_bf16_words", expected_words),
    ):
        if array.shape != (32, 32) or sha(array.tobytes()) != fixture["arrays"][key]["sha256"]:
            raise ValueError(f"fixture array differs: {key}")
    if args.unit == 1:
        from atlas_mlir_native.reference import mxu1_cap448_lane

        dot_words = np.array(
            [
                mxu1_cap448_lane(tuple(map(int, activation[row])), tuple(map(int, weight[col])))
                for row in range(32)
                for col in range(32)
            ],
            dtype="<u2",
        ).reshape(32, 32)
        exponents = (dot_words >> 7) & 255
        if not np.all((exponents >= 17) & (exponents <= 254)):
            raise ValueError("MXU1 dot outside exact BF16 scaling domain")
        expected_words = (dot_words.astype(np.int32) - 0x800).astype("<u2")
    output = expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    cases = {}
    for panels in (2, 4, 8):
        window = 0x808 + 2048 * panels
        if window > 1024 * 1024:
            raise ValueError("case exceeds the conservative 1 MiB VMEM budget")
        initial = bytearray((index * 13 + 71) % 256 for index in range(window))
        initial[4:1028] = activation.tobytes()
        initial[0x404:0x804] = weight.tobytes()
        reference = bytearray(initial)
        for index in range(panels):
            offset = 0x804 + 2048 * index
            initial[offset : offset + 2048] = b"\xa5" * 2048
            reference[offset : offset + 2048] = output
        for mode in ("serial", "interleaved"):
            name = f"{panels}-{mode}"
            source = args.out_dir / f"gate32-reuse-{name}.mlir"
            generated = generate(
                panels, mode, args.store_delay, args.matrix_wait, args.pop_wait, args.vpu_wait, args.unit
            )
            if panels == 8 and mode == "interleaved":
                committed = Path(__file__).with_name(
                    "gate32_reuse_mxu1_8_interleaved.mlir" if args.unit == 1 else "gate32_reuse_8_interleaved.mlir"
                )
                if committed.read_text() != generated:
                    raise ValueError("committed 8-panel candidate differs from generator")
            source.write_text(generated)
            subprocess.run(
                [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
                check=True,
            )
            words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
            image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
            if len(image) > 65536:
                raise ValueError("image exceeds 64 KiB practical cap")
            program = json.loads(
                subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
            )
            if (
                program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
                or any(row["operation"] == "atlas.dma" for row in program["instructions"])
                or program["instructions"][-1]["operation"] != "atlas.trap"
            ):
                raise ValueError("source uses unexpected RTL, DMA, or ending")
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
                matrix_name = "MatrixExecutionUnitInner" if args.unit == 1 else "MatrixExecutionUnitSystolic"
                matrix = next(unit for unit in core.exus if type(unit).__name__ == matrix_name)
                vector = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
                overlap = 0
                start = core.cycle_count
                while not core.is_finished() and core.cycle_count - start < 100000:
                    matrix_before, vector_before = matrix.busy_cycles, vector.busy_cycles
                    core.tick()
                    if matrix.busy_cycles > matrix_before and vector.busy_cycles > vector_before:
                        overlap += 1
                if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                    raise RuntimeError(f"{name} did not halt and drain")
                core.stop()
                observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
                if observed != reference:
                    first = next(
                        i for i, (left, right) in enumerate(zip(observed, reference, strict=True)) if left != right
                    )
                    raise ValueError(f"{name} differs at VMEM {0x0FFC + first:#x}")
                busy = {
                    type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
                    for unit in core.exus
                    if hasattr(unit, "busy_cycles")
                }
                if (
                    busy["DmaExecutionUnit"] != 0
                    or next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit)).busy_cycles != 0
                ):
                    raise ValueError("unexpected DMA")
                samples.append(
                    {
                        "device_cycles": core.cycle_count - start,
                        "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                        "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                        f"mxu{args.unit}_vpu_concurrent_busy_cycles": overlap,
                        "unit_busy_cycles": busy,
                        "all_outputs_sha256": sha(
                            b"".join(observed[0x804 + 2048 * i : 0x804 + 2048 * (i + 1)] for i in range(panels))
                        ),
                        "dma_bytes": 0,
                    }
                )
            if samples[0] != samples[1]:
                raise ValueError(f"{name} model repetitions differ")
            cases[name] = {
                "source_sha256": sha(source.read_bytes()),
                "program_sha256": sha(image),
                "program_bytes": len(image),
                "vmem_window_bytes": window - 8,
                "samples": samples,
            }
        serial = cases[f"{panels}-serial"]["samples"][0]
        interleaved = cases[f"{panels}-interleaved"]["samples"][0]
        if (
            serial["unit_busy_cycles"] != interleaved["unit_busy_cycles"]
            or serial["instruction_csr_delta"] != interleaved["instruction_csr_delta"]
            or serial[f"mxu{args.unit}_vpu_concurrent_busy_cycles"] != 0
            or interleaved[f"mxu{args.unit}_vpu_concurrent_busy_cycles"] <= 0
            or interleaved["device_cycles"] >= serial["device_cycles"]
        ):
            raise ValueError(f"{panels}-panel comparison failed to isolate safe overlap")
    result = {
        "schema": "merlin.gate32_reuse_mxu1_stream_model.v1"
        if args.unit == 1
        else "merlin.gate32_reuse_stream_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "provenance": "hand_scheduled_machine_mlir_not_merlin_native_binding",
        "fixture_sha256": fixture["fixture_sha256"],
        "expected_bf16_sha256": sha(expected_words.astype("<u2").tobytes()),
        **({"matrix_unit": "MXU1"} if args.unit == 1 else {}),
        "model_source": identity,
        "vmem_guard_bytes": 8,
        "same_prepacked_panel_reused": True,
        "requires_dram": False,
        "store_delay_cycles": args.store_delay,
        "matrix_wait_cycles": args.matrix_wait,
        "pop_wait_cycles": args.pop_wait,
        "vpu_wait_cycles": args.vpu_wait,
        "cases": cases,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: row["samples"][0]["device_cycles"] for key, row in cases.items()}))


if __name__ == "__main__":
    main()
