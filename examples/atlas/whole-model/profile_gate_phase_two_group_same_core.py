#!/usr/bin/env python3
"""Compare two resident phase-0 gate groups on MXU0 versus mixed MXU0/MXU1."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import torch
from atlas_bringup_gate import digest, mxu0_target_oracle
from emit_gate_full_phase_virtual import layout
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16

PHASE0_WEIGHTS = 28 * 23 * 1024
OUTPUT_START = 0xB9000
OUTPUT_END = 0xF9000
VMEM_BYTES = 1048576
PACK_SCRATCH_END = 0x800


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-group0", type=Path, required=True)
    parser.add_argument("--baseline-group1", type=Path, required=True)
    parser.add_argument("--mixed-group0", type=Path, required=True)
    parser.add_argument("--mixed-group1", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("model receipt output must be fresh")

    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    capture = json.loads(args.fixture_receipt.read_text())
    if (
        capture["schema"] != "smolvla.atlas_gate_full_layer.v1"
        or capture["tile_mnk"] != [50, 2048, 720]
        or capture["bias_present"]
        or digest(args.fixture_npz.read_bytes()) != capture["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained gate source")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        a_words = fixture["source_activation_bf16_words"].copy()
        a_fp8 = fixture["activation_fp8"].copy()
        w_fp8 = fixture["weight_fp8"].copy()
        source_fp32 = fixture["source_output_float32"][:, :128].copy()
    if a_words.shape != (2, 23, 32, 32) or w_fp8.shape != (64, 23, 32, 32):
        raise ValueError("source panel geometry changed")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padded input rows changed")
    if len({digest(w_fp8[n].tobytes()) for n in range(4)}) != 4:
        raise ValueError("the four source weight tiles are not distinct")
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2").tobytes()
    upload = w_fp8[:28].tobytes()
    if len(staged_a) != 0x17000 or len(upload) != PHASE0_WEIGHTS:
        raise ValueError("phase-0 resident staging size changed")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    rtl = inventory["selected_sources"]["rtl_revision"]

    compiled_dirs = {
        "mxu0_only": (args.baseline_group0, args.baseline_group1),
        "mixed_units": (args.mixed_group0, args.mixed_group1),
    }
    oracles: dict[str, dict[tuple[int, int], bytes]] = {}
    source_errors = {}
    decoded = {}
    image_meta = {}
    compiler_tool_sha256 = None
    for variant, groups in compiled_dirs.items():
        mixed = variant == "mixed_units"
        oracle_bytes = {}
        oracle_float = np.empty((64, 128), dtype=np.float32)
        for m in range(2):
            for n in range(4):
                result = (
                    scale_to_bf16(mxu1_accumulate(a_fp8[m], w_fp8[n], 23))
                    if mixed and n % 2
                    else mxu0_target_oracle(a_fp8[m], w_fp8[n])
                )
                if m == 1 and np.any(result[18:]):
                    raise ValueError("padded output rows are nonzero")
                oracle_bytes[m, n] = result.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
                oracle_float[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = (
                    result.astype(np.uint32) << 16
                ).view(np.float32)
        delta = np.abs(oracle_float[:50] - source_fp32)
        source_errors[variant] = {"mean_absolute": float(delta.mean()), "max_absolute": float(delta.max())}
        oracles[variant] = oracle_bytes
        image_meta[variant] = []
        decoded[variant] = []
        for group, directory in enumerate(groups):
            compiled_path = directory / "receipt.json"
            compiled = json.loads(compiled_path.read_text())
            source = compiled["source_receipt"]
            image = (directory / "program.bin").read_bytes()
            expected_schema = (
                "merlin.smolvla_gate_full_phase_n64_mixed_virtual_source.v1"
                if mixed
                else "merlin.smolvla_gate_full_phase_n64_virtual_source.v1"
            )
            if (
                compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
                or compiled["mode_flag"] != "--atlas-bringup-no-dram"
                or compiled["selected_rtl_revision"] != rtl
                or compiled["program_sha256"] != digest(image)
                or len(image) > 65536
                or compiled["requires_dram"]
                or compiled["dma_instruction_count"]
                or source["schema"] != expected_schema
                or source["fixture_sha256"] != capture["fixture_sha256"]
                or source["virtual_sha256"] != compiled["virtual_sha256"]
                or not source["resident_full_vmem"]
                or source["phase"] != 0
                or source["group"] != group
                or source["global_n_tile_start"] != group * 2
                or source["slot_words"] != layout(0, group)[1]
                or source.get("output_units") != ([0, 1, 0, 1] if mixed else None)
                or source["activation_staging_sha256"] != digest(staged_a)
                or source["weight_staging_sha256"]
                != [digest(w_fp8[n].tobytes()) for n in (group * 2, group * 2 + 1)]
                or source["target_oracle_vmem_bytes_sha256"]
                != [digest(oracle_bytes[m, n]) for m in range(2) for n in (group * 2, group * 2 + 1)]
            ):
                raise ValueError(f"{variant} group {group} source/compile contract differs")
            if compiler_tool_sha256 is None:
                compiler_tool_sha256 = compiled["compiler_tool_sha256"]
            elif compiled["compiler_tool_sha256"] != compiler_tool_sha256:
                raise ValueError("comparison used different Atlas compiler binaries")
            decoded_rows = decode_binary(inventory, image)["instructions"]
            matmuls = {
                unit: sum(
                    row["operation"] == "atlas.mxu_matmul" and row["fields"]["unit"] == unit
                    for row in decoded_rows
                )
                for unit in (0, 1)
            }
            if matmuls != ({0: 46, 1: 46} if mixed else {0: 92, 1: 0}):
                raise ValueError(f"{variant} group {group} omitted or reassigned source matmuls")
            decoded[variant].append([model_instruction(row, inventory, isa) for row in decoded_rows])
            image_meta[variant].append(
                {
                    "group": group,
                    "image_sha256": compiled["program_sha256"],
                    "image_bytes": len(image),
                    "compiler_receipt_sha256": digest(compiled_path.read_bytes()),
                    "source_request_digest": source["request_digest"],
                    "matmul_counts_by_unit": {str(unit): count for unit, count in matmuls.items()},
                }
            )

    torch.set_num_threads(1)
    results = {}
    for variant in compiled_dirs:
        samples = []
        for run, seed in enumerate((317, 719)):
            config = DefaultHardwareConfig()
            config.arch_state_config = dataclasses.replace(
                config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
            )
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.arch_state.vmem.fill_(0xCD)
            expected = bytearray(b"\xcd" * VMEM_BYTES)
            core.arch_state.write_vmem(0, 0x1000, torch.frombuffer(bytearray(staged_a), dtype=torch.uint8))
            expected[0x1000:0x18000] = staged_a
            core.arch_state.write_vmem(0, 0x18000, torch.frombuffer(bytearray(upload), dtype=torch.uint8))
            expected[0x18000 : 0x18000 + len(upload)] = upload
            core.arch_state.write_vmem(
                0, OUTPUT_START, torch.frombuffer(bytearray(b"\xa5" * (OUTPUT_END - OUTPUT_START)), dtype=torch.uint8)
            )
            expected[OUTPUT_START:OUTPUT_END] = b"\xa5" * (OUTPUT_END - OUTPUT_START)
            groups = []
            total_cycles = total_instret = 0
            total_busy: dict[str, int] = {}
            overlap = {"mxu0_mxu1": 0, "mxu0_vpu": 0, "mxu1_vpu": 0}
            for group in range(2):
                core.load_program(InstantiableProgram(decoded[variant][group]))
                core.ifu.reset()
                core._reset_s1()
                core.arch_state.pc = 0
                core.arch_state.halted = False
                core.arch_state.in_delay_slot = False
                cycle_before = core.cycle_count
                instret_before = core.arch_state.read_csrf(0xC01)
                engines = {type(unit).__name__: unit for unit in core.exus if hasattr(unit, "busy_cycles")}
                busy_before = {name: unit.busy_cycles for name, unit in engines.items()}
                concurrent = {key: 0 for key in overlap}
                while not core.is_finished() and core.cycle_count - cycle_before < 100000:
                    before = {name: unit.busy_cycles for name, unit in engines.items()}
                    core.tick()
                    m0 = engines["MatrixExecutionUnitSystolic"].busy_cycles > before["MatrixExecutionUnitSystolic"]
                    m1 = engines["MatrixExecutionUnitInner"].busy_cycles > before["MatrixExecutionUnitInner"]
                    vpu = engines["VectorExecutionUnit"].busy_cycles > before["VectorExecutionUnit"]
                    concurrent["mxu0_mxu1"] += int(m0 and m1)
                    concurrent["mxu0_vpu"] += int(m0 and vpu)
                    concurrent["mxu1_vpu"] += int(m1 and vpu)
                if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                    raise RuntimeError(f"{variant} run {run} group {group} did not halt and drain")
                observed = core.arch_state.read_vmem(0, 0, VMEM_BYTES).numpy().tobytes()
                for m in range(2):
                    for n in (group * 2, group * 2 + 1):
                        at = OUTPUT_START + (m * 64 + n) * 2048
                        expected[at : at + 2048] = oracles[variant][m, n]
                if observed[PACK_SCRATCH_END:] != expected[PACK_SCRATCH_END:]:
                    at = next(i for i in range(PACK_SCRATCH_END, VMEM_BYTES) if observed[i] != expected[i])
                    raise ValueError(f"{variant} run {run} group {group} VMEM differs at {at:#x}")
                cycles = core.cycle_count - cycle_before
                instret = (core.arch_state.read_csrf(0xC01) - instret_before) & 0xFFFFFFFF
                if (core.arch_state.read_csrf(0xC00) & 0xFFFFFFFF) != (core.cycle_count & 0xFFFFFFFF):
                    raise ValueError("cycle CSR differs from Core cycle count")
                busy = {name: unit.busy_cycles - busy_before[name] for name, unit in engines.items()}
                if busy["DmaExecutionUnit"]:
                    raise ValueError("DMA was active")
                total_cycles += cycles
                total_instret += instret
                for name, value in busy.items():
                    total_busy[name] = total_busy.get(name, 0) + value
                for name, value in concurrent.items():
                    overlap[name] += value
                groups.append(
                    {
                        "group": group,
                        "cycles": cycles,
                        "instret": instret,
                        "output_sha256": [
                            digest(
                                observed[
                                    OUTPUT_START + (m * 64 + n) * 2048 : OUTPUT_START + (m * 64 + n + 1) * 2048
                                ]
                            )
                            for m in range(2)
                            for n in (group * 2, group * 2 + 1)
                        ],
                        "full_vmem_sha256": digest(observed),
                        "busy_cycles": busy,
                        "concurrent_busy_cycles": concurrent,
                    }
                )
            core.stop()
            samples.append(
                {
                    "compute_cycles": total_cycles,
                    "instret_sum": total_instret,
                    "unit_busy_cycles_sum": total_busy,
                    "concurrent_busy_cycles_sum": overlap,
                    "final_full_vmem_sha256": digest(observed),
                    "output_region_sha256": digest(observed[OUTPUT_START:OUTPUT_END]),
                    "groups": groups,
                }
            )
        if samples[0] != samples[1]:
            raise ValueError(f"{variant} two same-Core complete runs differ")
        cycles = samples[0]["compute_cycles"]
        busy = samples[0]["unit_busy_cycles_sum"]
        results[variant] = {
            "images": image_meta[variant],
            "output_units": [0, 1, 0, 1] if variant == "mixed_units" else [0, 0, 0, 0],
            "valid_useful_macs": 50 * 128 * 720,
            "valid_useful_mac_per_compute_cycle": 50 * 128 * 720 / cycles,
            "source_fp32_absolute_error": source_errors[variant],
            "engine_busy_fraction": {
                "mxu0": busy["MatrixExecutionUnitSystolic"] / cycles,
                "mxu1": busy["MatrixExecutionUnitInner"] / cycles,
                "vpu": busy["VectorExecutionUnit"] / cycles,
            },
            "samples": samples,
        }
    baseline = results["mxu0_only"]["samples"][0]["compute_cycles"]
    mixed = results["mixed_units"]["samples"][0]["compute_cycles"]
    receipt = {
        "schema": "merlin.smolvla_gate_phase0_two_group_mixed_same_core_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "model_source": model_source_identity(args),
        "selected_rtl_revision": rtl,
        "compiler_tool_sha256": compiler_tool_sha256,
        "source_fixture_sha256": capture["fixture_sha256"],
        "phase": 0,
        "groups": [0, 1],
        "one_core_per_variant_per_run": True,
        "vmem_rehydrated_between_launches": False,
        "host_writes_between_launches": "none",
        "immutable_prequantized_weight_upload_bytes_before_first_launch": PHASE0_WEIGHTS,
        "upload_cycles_measured": False,
        "checked_vmem_bytes_each_launch": VMEM_BYTES - PACK_SCRATCH_END,
        "private_pack_scratch": [0, PACK_SCRATCH_END],
        "persistent_output_region": [OUTPUT_START, OUTPUT_END],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "exact_unit_specific_target_oracles": True,
        "mixed_over_baseline_valid_mac_per_cycle_ratio": baseline / mixed,
        "results": results,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"baseline_cycles": baseline, "mixed_cycles": mixed, "mixed_speedup": baseline / mixed}))


if __name__ == "__main__":
    main()
