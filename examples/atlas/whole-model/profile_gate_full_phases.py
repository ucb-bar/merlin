#!/usr/bin/env python3
"""Verify all M50/N2048/K720 pretrained gate outputs across three VMEM-only phases."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path

from generate_gate_full_phase import (
    INPUT_BASE,
    OUTPUT_BASE,
    PHASE_FIRST_N_TILE,
    PHASE_N_TILES,
    WEIGHT_BASE,
    generate,
)
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16
from profile_gate32_full_k_tile import independent_oracle, sha

OUTPUT_END = 0xF9000
WINDOW_START = 0x0FFC
WINDOW_END = OUTPUT_END + 4
WEIGHT_BANK_BYTES = 28 * 23 * 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--schedule-machine", choices=("hand", "atlas_list"), default="hand")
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
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    captured = json.loads(args.fixture_receipt.read_text())
    if (
        captured["schema"] != "smolvla.atlas_gate_full_layer.v1"
        or captured["checkpoint"] != "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
        or captured["tile_mnk"] != [50, 2048, 720]
        or captured["padded_m"] != 64
        or captured["n_tiles"] != 64
        or captured["bias_present"]
        or sha(args.fixture_npz.read_bytes()) != captured["fixture_sha256"]
    ):
        raise ValueError("wrong pinned full pretrained gate fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as tile:
        arrays = {name: tile[name].copy() for name in tile.files}
    for name, array in arrays.items():
        recorded = captured["arrays"][name]
        if (
            list(array.shape) != recorded["shape"]
            or str(array.dtype) != recorded["dtype"]
            or sha(array.tobytes()) != recorded["sha256"]
        ):
            raise ValueError(f"full source array {name} differs")
    a_bf16 = arrays["source_activation_bf16_words"]
    a_fp8 = arrays["activation_fp8"]
    w_fp8 = arrays["weight_fp8"]
    if a_bf16.shape != (2, 23, 32, 32) or a_fp8.shape != (2, 23, 32, 32) or w_fp8.shape != (64, 23, 32, 32):
        raise ValueError("wrong full gate panelization")
    if np.any(a_bf16[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 tail has nonzero padded rows")
    if np.any(a_bf16[:, 22, :, 16:]) or np.any(a_fp8[:, 22, :, 16:]) or np.any(w_fp8[:, 22, :, 16:]):
        raise ValueError("K720 tail has nonzero padded columns")
    if len({sha(w_fp8[tile].tobytes()) for tile in range(64)}) != 64:
        raise ValueError("pretrained N tiles are not distinct")

    # Independent output oracle is computed once, then checked against every phase.
    oracle_tiles = np.empty((2, 64, 32, 32), dtype=np.uint16)
    for m_block in range(2):
        for n_tile in range(64):
            oracle_tiles[m_block, n_tile] = (
                independent_oracle(a_fp8[m_block], w_fp8[n_tile], 23)
                if n_tile % 4 < 2
                else scale_to_bf16(mxu1_accumulate(a_fp8[m_block], w_fp8[n_tile], 23))
            )
    if np.any(oracle_tiles[1, :, 18:]):
        raise ValueError("padded M rows unexpectedly contain nonzero output")
    oracle_float = np.empty((64, 2048), dtype=np.float32)
    for m_block in range(2):
        for n_tile in range(64):
            oracle_float[m_block * 32 : (m_block + 1) * 32, n_tile * 32 : (n_tile + 1) * 32] = (
                oracle_tiles[m_block, n_tile].astype(np.uint32) << 16
            ).view(np.float32)
    quality_delta = np.abs(oracle_float[:50] - arrays["source_output_float32"])
    # TorchAO's format-only Linear dequantizes its two captured FP8 operands
    # to FP32 before the contraction. This is a separate quality comparator;
    # it is never used as an on-device intermediate or exact MXU oracle.
    a_codes = a_fp8.transpose(0, 2, 1, 3).reshape(64, 736)[:50, :720].copy()
    w_codes = w_fp8.transpose(0, 2, 1, 3).reshape(2048, 736)[:, :720].copy()
    a_format = torch.from_numpy(a_codes).view(torch.float8_e4m3fn).float() * (2.0**-5)
    w_format = torch.from_numpy(w_codes).view(torch.float8_e4m3fn).float() * (2.0**-11)
    format_only = torch.nn.functional.linear(a_format, w_format).numpy()
    format_delta = np.abs(oracle_float[:50] - format_only)
    source_format_delta = np.abs(format_only - arrays["source_output_float32"])

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    model_identity = model_source_identity(args)
    programs = []
    for phase, n_tiles in enumerate(PHASE_N_TILES):
        source = args.out_dir / f"gate-full-phase-{phase}.mlir"
        if args.schedule_machine == "atlas_list":
            unscheduled = args.out_dir / f"gate-full-phase-{phase}-untimed.mlir"
            unscheduled.write_text(generate(phase, timed=False))
            subprocess.run(
                [
                    str(args.atlas_bin / "atlas-opt"),
                    "--verify-atlas-machine-stream",
                    "--schedule-atlas-stream",
                    "--verify-atlas-machine-stream",
                    "--verify-atlas-timing",
                    str(unscheduled),
                    "-o",
                    str(source),
                ],
                check=True,
            )
        else:
            source.write_text(generate(phase))
            subprocess.run(
                [
                    str(args.atlas_bin / "atlas-opt"),
                    "--verify-atlas-machine-stream",
                    "--verify-atlas-timing",
                    str(source),
                    "-o",
                    os.devnull,
                ],
                check=True,
            )
        words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        metadata = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
        )
        counts = Counter(row["operation"] for row in metadata["instructions"])
        groups = 2 * n_tiles // 4
        expected_ops = {
            "atlas.vload": 6 * 23 * groups,
            "atlas.mxu_push": 4 * 23 * groups,
            "atlas.vpu_pack": 23 * groups,
            "atlas.mxu_matmul": 4 * 23 * groups,
            "atlas.mxu_pop": 4 * groups,
            "atlas.vpu_binary": 4 * groups,
            "atlas.vstore": 8 * groups,
            "atlas.vli": 1,
        }
        if any(counts[op] != count for op, count in expected_ops.items()) or counts["atlas.dma"]:
            raise ValueError(f"phase {phase} operation count differs: {counts}")
        if len(image) > 65536 or metadata["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
            raise ValueError(f"phase {phase} image exceeds IMEM or selected RTL differs")
        instructions = [
            model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
        ]
        programs.append(
            {
                "source_sha256": sha(source.read_bytes()),
                "untimed_source_sha256": sha(unscheduled.read_bytes())
                if args.schedule_machine == "atlas_list"
                else None,
                "program_sha256": sha(image),
                "program_bytes": len(image),
                "operation_counts": dict(sorted(counts.items())),
                "instructions": instructions,
            }
        )

    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    base = bytearray((index * 13 + 71) % 256 for index in range(WINDOW_END - WINDOW_START))
    a_start = INPUT_BASE - WINDOW_START
    w_start = WEIGHT_BASE - WINDOW_START
    o_start = OUTPUT_BASE - WINDOW_START
    base[a_start : a_start + a_bf16.nbytes] = a_bf16.astype("<u2").tobytes()
    base[w_start : w_start + WEIGHT_BANK_BYTES] = b"\xa5" * WEIGHT_BANK_BYTES
    base[o_start : o_start + 262144] = b"\xa5" * 262144
    repetitions = []
    for _ in range(2):
        state = bytearray(base)
        phase_samples = []
        for phase, n_tiles in enumerate(PHASE_N_TILES):
            first = PHASE_FIRST_N_TILE[phase]
            weights = w_fp8[first : first + n_tiles].tobytes()
            state[w_start : w_start + WEIGHT_BANK_BYTES] = b"\xa5" * WEIGHT_BANK_BYTES
            state[w_start : w_start + len(weights)] = weights
            expected = bytearray(state)
            for m_block in range(2):
                for local in range(n_tiles):
                    n_tile = first + local
                    tile_words = oracle_tiles[m_block, n_tile]
                    tile_bytes = tile_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
                    at = o_start + m_block * 64 * 2048 + n_tile * 2048
                    expected[at : at + 2048] = tile_bytes
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.load_program(InstantiableProgram(programs[phase]["instructions"]))
            core.arch_state.vmem.fill_(0xCD)
            core.arch_state.write_vmem(WINDOW_START, 0, torch.frombuffer(state, dtype=torch.uint8))
            core.arch_state.halted = False
            mxu0 = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
            mxu1 = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitInner")
            vpu = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
            start_cycle = core.cycle_count
            mxu_overlap = 0
            while not core.is_finished() and core.cycle_count - start_cycle < 300000:
                busy0, busy1 = mxu0.busy_cycles, mxu1.busy_cycles
                core.tick()
                mxu_overlap += int(mxu0.busy_cycles > busy0 and mxu1.busy_cycles > busy1)
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {phase} did not halt and drain")
            core.stop()
            observed = bytes(core.arch_state.read_vmem(WINDOW_START, 0, len(state)).numpy().tobytes())
            if observed != expected:
                mismatch = next(i for i, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
                raise ValueError(
                    f"phase {phase} output/input/weight/guard differs at VMEM {WINDOW_START + mismatch:#x}"
                )
            groups = 2 * n_tiles // 4
            if (
                mxu0.total_instructions != groups * (4 * 23 + 2)
                or mxu1.total_instructions != groups * (4 * 23 + 2)
                or vpu.total_instructions != groups * (23 + 4) + 1
            ):
                raise ValueError(f"phase {phase} model command count differs")
            busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            if busy["DmaExecutionUnit"]:
                raise ValueError("DMA was active")
            cycles = core.cycle_count - start_cycle
            phase_samples.append(
                {
                    "phase": phase,
                    "device_cycles": cycles,
                    "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                    "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                    "unit_busy_cycles": busy,
                    "mxu0_mxu1_concurrent_busy_cycles": mxu_overlap,
                    "mxu0_engine_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
                    "mxu1_engine_busy_fraction": busy["MatrixExecutionUnitInner"] / cycles,
                    "vpu_engine_busy_fraction": busy["VectorExecutionUnit"] / cycles,
                    "output_region_sha256": sha(observed[o_start : o_start + 262144]),
                    "weight_phase_sha256": sha(weights),
                    "dma_bytes": 0,
                }
            )
            state = bytearray(observed)
        repetitions.append(phase_samples)
    if repetitions[0] != repetitions[1]:
        raise ValueError("full-gate phase repetitions differ")
    total_cycles = sum(sample["device_cycles"] for sample in repetitions[0])
    total_cycle_csr = sum(sample["cycle_csr_delta"] for sample in repetitions[0])
    total_instruction_csr = sum(sample["instruction_csr_delta"] for sample in repetitions[0])
    total_busy = {
        unit: sum(sample["unit_busy_cycles"][unit] for sample in repetitions[0])
        for unit in repetitions[0][0]["unit_busy_cycles"]
    }
    total_mxu_overlap = sum(sample["mxu0_mxu1_concurrent_busy_cycles"] for sample in repetitions[0])
    valid_macs = 50 * 2048 * 720
    phase_weight_upload_bytes = [count * 23 * 1024 for count in PHASE_N_TILES]
    total_weight_upload_bytes = sum(phase_weight_upload_bytes)
    receipt = {
        "schema": "merlin.smolvla_gate_full_phases_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "fixture_sha256": captured["fixture_sha256"],
        "checkpoint": captured["checkpoint"],
        "machine_schedule": args.schedule_machine,
        "model_source": model_identity,
        "vmem_layout": {
            "input": [INPUT_BASE, WEIGHT_BASE],
            "weight_bank": [WEIGHT_BASE, OUTPUT_BASE],
            "output_m64_tiled": [OUTPUT_BASE, OUTPUT_END],
            "window_bytes_including_guards": len(base),
            "reserved_prefix_bytes": INPUT_BASE,
            "high_water_byte": OUTPUT_END,
            "trailing_free_bytes": 1024 * 1024 - OUTPUT_END,
            "trailing_free_after_guard_bytes": 1024 * 1024 - WINDOW_END,
            "valid_m_rows": [32, 18],
            "padded_m_rows": 14,
        },
        "phase_first_n_tiles": list(PHASE_FIRST_N_TILE),
        "phase_n_tiles": list(PHASE_N_TILES),
        "programs": [{key: value for key, value in program.items() if key != "instructions"} for program in programs],
        "samples": repetitions,
        "valid_useful_mac_count": valid_macs,
        "total_device_cycles": total_cycles,
        "total_cycle_csr_delta": total_cycle_csr,
        "total_instruction_csr_delta": total_instruction_csr,
        "total_unit_busy_cycles": total_busy,
        "total_unit_engine_busy_fractions": {unit: count / total_cycles for unit, count in total_busy.items()},
        "total_mxu0_mxu1_concurrent_busy_cycles": total_mxu_overlap,
        "valid_useful_mac_per_cycle": valid_macs / total_cycles,
        "quantized_output_drift_from_source_float32": {
            "mean_absolute": float(quality_delta.mean()),
            "max_absolute": float(quality_delta.max()),
        },
        "quantized_output_drift_from_torchao_format_only_fp32": {
            "mean_absolute": float(format_delta.mean()),
            "max_absolute": float(format_delta.max()),
        },
        "torchao_format_only_fp32_drift_from_source_float32": {
            "mean_absolute": float(source_format_delta.mean()),
            "max_absolute": float(source_format_delta.max()),
        },
        "final_output_region_sha256": repetitions[0][-1]["output_region_sha256"],
        "requires_dram": False,
        "host_intermediate_transfers": 0,
        "immutable_weight_phase_uploads": 3,
        "immutable_weight_phase_upload_bytes": phase_weight_upload_bytes,
        "immutable_weight_total_upload_bytes": total_weight_upload_bytes,
        "modeled_latency": {
            "device_only_cycles": total_cycles,
            "device_only_seconds_formula": f"{total_cycles} / core_hz",
            "including_immutable_upload_seconds_formula": (
                f"{total_cycles} / core_hz + {total_weight_upload_bytes} / upload_bytes_per_second"
            ),
            "illustrative_upload_rate_bytes_per_second": 1_000_000,
            "illustrative_upload_seconds_at_1MB_per_second": total_weight_upload_bytes / 1_000_000,
            "physical_core_hz_measured": False,
            "physical_upload_rate_measured": False,
        },
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"phase_cycles": [s["device_cycles"] for s in repetitions[0]], "total": total_cycles}))


if __name__ == "__main__":
    main()
