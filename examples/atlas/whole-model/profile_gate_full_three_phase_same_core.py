#!/usr/bin/env python3
"""Prove three gate phases on one retained-VMEM Core per model run."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import torch
from atlas_bringup_gate import digest, mxu0_target_oracle
from emit_gate_full_phase_virtual import PHASE_N_TILES, layout
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-root", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host-packet-dir", type=Path)
    parser.add_argument("--mixed-units", action="store_true")
    parser.add_argument("--expect-kernel-profile", action="store_true")
    parser.add_argument("--distinct-backgrounds", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("model receipt output must be fresh")
    if args.host_packet_dir is not None and args.host_packet_dir.exists():
        parser.error("host packet directory must be fresh")
    if args.host_packet_dir is not None and (not args.expect_kernel_profile or not args.distinct_backgrounds):
        parser.error("host packet requires profiled images and distinct omitted-byte backgrounds")
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    manifest_path = args.compiled_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["schema"]
        != (
            "merlin.smolvla_gate_full_three_phase_mixed_compile.v1"
            if args.mixed_units
            else "merlin.smolvla_gate_full_three_phase_compile.v1"
        )
        or manifest["total_images"] != 32
        or manifest["phase_n_tiles"] != list(PHASE_N_TILES)
        or manifest["requires_dram"]
        or manifest["dma_instruction_count"]
        or manifest["largest_program_bytes"] > 65536
        or bool(manifest.get("profile_flag")) != args.expect_kernel_profile
    ):
        raise ValueError("not the complete no-DRAM three-phase compiled gate manifest")
    if digest(args.fixture_npz.read_bytes()) != manifest["source_fixture_sha256"]:
        raise ValueError("source fixture differs from compilation")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        a_words = fixture["source_activation_bf16_words"].copy()
        a_fp8 = fixture["activation_fp8"].copy()
        w_fp8 = fixture["weight_fp8"].copy()
        source_fp32 = fixture["source_output_float32"].copy()
    if a_words.shape != (2, 23, 32, 32) or w_fp8.shape != (64, 23, 32, 32):
        raise ValueError("full pretrained gate panel geometry differs")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padded source rows are not zero")
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2").tobytes()
    oracle_bytes: dict[tuple[int, int], bytes] = {}
    oracle_float = np.empty((64, 2048), dtype=np.float32)
    for m in range(2):
        for n in range(64):
            oracle = (
                scale_to_bf16(mxu1_accumulate(a_fp8[m], w_fp8[n], 23))
                if args.mixed_units and n % 2
                else mxu0_target_oracle(a_fp8[m], w_fp8[n])
            )
            if m == 1 and np.any(oracle[18:]):
                raise ValueError("padded M rows are not zero")
            oracle_bytes[m, n] = oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
            oracle_float[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = (oracle.astype(np.uint32) << 16).view(
                np.float32
            )
    delta = np.abs(oracle_float[:50] - source_fp32)
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != manifest["selected_rtl_revision"]:
        raise ValueError("selected RTL differs from compile manifest")
    instructions = {}
    entries = manifest["entries"]
    if [(entry["phase"], entry["group"]) for entry in entries] != [
        (phase, group) for phase, count in enumerate(PHASE_N_TILES) for group in range(count // 2)
    ]:
        raise ValueError("phase/group order does not cover all N32 tiles")
    for entry in entries:
        compiled_dir = args.compiled_root / entry["compiled_dir"]
        compiled = json.loads((compiled_dir / "receipt.json").read_text())
        source = compiled["source_receipt"]
        image = (compiled_dir / "program.bin").read_bytes()
        n0 = entry["global_n_tile_start"]
        if (
            compiled["program_sha256"] != entry["program_sha256"]
            or digest(image) != entry["program_sha256"]
            or len(image) != entry["program_bytes"]
            or len(image) > 65536
            or compiled["compiler_source_revision"] != manifest["compiler_source_revision"]
            or compiled["compiler_tool_sha256"] != manifest["compiler_tool_sha256"]
            or (args.mixed_units and compiled["source_receipt_sha256"] != entry["source_receipt_sha256"])
            or compiled["selected_rtl_revision"] != manifest["selected_rtl_revision"]
            or compiled["requires_dram"]
            or compiled["dma_instruction_count"]
            or not source["resident_full_vmem"]
            or source["schema"]
            != (
                "merlin.smolvla_gate_full_phase_n64_mixed_virtual_source.v1"
                if args.mixed_units
                else "merlin.smolvla_gate_full_phase_n64_virtual_source.v1"
            )
            or source.get("output_units") != ([0, 1, 0, 1] if args.mixed_units else None)
            or source["global_n_tile_start"] != n0
            or source["slot_words"] != layout(entry["phase"], entry["group"])[1]
            or source["activation_staging_sha256"] != digest(staged_a)
            or source["weight_staging_sha256"] != [digest(w_fp8[n].tobytes()) for n in (n0, n0 + 1)]
            or source["target_oracle_vmem_bytes_sha256"]
            != [digest(oracle_bytes[m, n]) for m in range(2) for n in (n0, n0 + 1)]
            or (
                compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
                if args.expect_kernel_profile
                else compiled.get("kernel_cycle_profile") is not None
            )
            or compiled.get("kernel_cycle_profile") != entry.get("kernel_cycle_profile")
        ):
            raise ValueError(f"phase {entry['phase']} group {entry['group']} source or image differs")
        decoded = decode_binary(inventory, image)["instructions"]
        matmuls = {
            unit: sum(row["operation"] == "atlas.mxu_matmul" and row["fields"]["unit"] == unit for row in decoded)
            for unit in (0, 1)
        }
        if matmuls != ({0: 46, 1: 46} if args.mixed_units else {0: 92, 1: 0}):
            raise ValueError(f"phase {entry['phase']} group {entry['group']} matrix update count differs")
        instructions[entry["phase"], entry["group"]] = [model_instruction(row, inventory, isa) for row in decoded]

    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    samples = []
    for run in range(2):
        config.arch_state_config = dataclasses.replace(config.arch_state_config, init_seed=317 + 402 * run)
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        background = (0xCD, 0x5A)[run] if args.distinct_backgrounds else 0xCD
        core.arch_state.vmem.fill_(background)
        expected = bytearray(bytes([background]) * 1048576)
        core.arch_state.write_vmem(0, 0x1000, torch.frombuffer(bytearray(staged_a), dtype=torch.uint8))
        expected[0x1000:0x18000] = staged_a
        core.arch_state.write_vmem(0, 0xB9000, torch.frombuffer(bytearray(b"\xa5" * 262144), dtype=torch.uint8))
        expected[0xB9000:0xF9000] = b"\xa5" * 262144
        phase_samples = []
        total_cycles = total_instret = 0
        total_busy: dict[str, int] = {}
        for phase, count in enumerate(PHASE_N_TILES):
            first_n = sum(PHASE_N_TILES[:phase])
            upload = w_fp8[first_n : first_n + count].tobytes()
            if len(upload) != manifest["phase_weight_upload_bytes"][phase]:
                raise ValueError("phase immutable weight upload length differs")
            core.arch_state.write_vmem(0, 0x18000, torch.frombuffer(bytearray(upload), dtype=torch.uint8))
            expected[0x18000 : 0x18000 + len(upload)] = upload
            group_samples = []
            for group in range(count // 2):
                entry = entries[sum(PHASE_N_TILES[:phase]) // 2 + group]
                n0 = entry["global_n_tile_start"]
                core.load_program(InstantiableProgram(instructions[phase, group]))
                core.ifu.reset()
                core._reset_s1()
                core.arch_state.pc = 0
                core.arch_state.halted = False
                core.arch_state.in_delay_slot = False
                start = core.cycle_count
                cycle_before = core.arch_state.read_csrf(0xC00)
                instret_before = core.arch_state.read_csrf(0xC01)
                busy_before = {
                    type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")
                }
                while not core.is_finished() and core.cycle_count - start < 100000:
                    core.tick()
                if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                    raise RuntimeError(f"phase {phase} group {group} did not halt and drain")
                observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
                for m in range(2):
                    for n in (n0, n0 + 1):
                        at = 0xB9000 + (m * 64 + n) * 2048
                        expected[at : at + 2048] = oracle_bytes[m, n]
                if observed[0x800:] != expected[0x800:]:
                    at = next(index for index in range(0x800, 1048576) if observed[index] != expected[index])
                    raise ValueError(f"run {run} phase {phase} group {group} VMEM differs at {at:#x}")
                busy = {
                    type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
                    for unit in core.exus
                    if hasattr(unit, "busy_cycles")
                }
                if busy["DmaExecutionUnit"]:
                    raise ValueError(f"run {run} phase {phase} group {group} used DMA")
                cycles = core.cycle_count - start
                instret = (core.arch_state.read_csrf(0xC01) - instret_before) & 0xFFFFFFFF
                cycle_delta = (core.arch_state.read_csrf(0xC00) - cycle_before) & 0xFFFFFFFF
                if cycles - cycle_delta != (2 if args.expect_kernel_profile else 0) or instret <= 0:
                    raise ValueError("cycle CSR and interval differ")
                kernel_cycles = core.arch_state.read_csrf(0xC11) if args.expect_kernel_profile else None
                if args.expect_kernel_profile and (
                    core.arch_state.read_csrf(0xC10) != 1 or not cycles - 16 <= kernel_cycles <= cycles
                ):
                    raise ValueError(f"run {run} phase {phase} group {group} DBG1 profile differs")
                total_cycles += cycles
                total_instret += instret
                for name, value in busy.items():
                    total_busy[name] = total_busy.get(name, 0) + value
                group_samples.append(
                    {
                        "group": group,
                        "program_sha256": entry["program_sha256"],
                        "cycles": cycles,
                        "cycle_delta32_c00": cycle_delta,
                        "instret": instret,
                        "kernel_cycles_dbg1": kernel_cycles,
                        "output_tile_sha256": [digest(oracle_bytes[m, n]) for m in range(2) for n in (n0, n0 + 1)],
                        "full_vmem_sha256": digest(observed),
                    }
                )
                print(json.dumps({"run": run, "phase": phase, "group": group, "cycles": cycles}), flush=True)
            phase_samples.append(
                {
                    "phase": phase,
                    "immutable_weight_upload_bytes": len(upload),
                    "immutable_weight_upload_sha256": digest(upload),
                    "groups": group_samples,
                }
            )
        core.stop()
        if observed[0xB9000:0xF9000] != expected[0xB9000:0xF9000]:
            raise ValueError("full persistent output region differs")
        samples.append(
            {
                "omitted_vmem_background_byte": background,
                "compute_cycles": total_cycles,
                "kernel_cycles_dbg1_sum": (
                    sum(group["kernel_cycles_dbg1"] for phase in phase_samples for group in phase["groups"])
                    if args.expect_kernel_profile
                    else None
                ),
                "instret_sum": total_instret,
                "unit_busy_cycles_sum": total_busy,
                "full_vmem_sha256": digest(observed),
                "output_region_sha256": digest(observed[0xB9000:0xF9000]),
                "phase_samples": phase_samples,
            }
        )
    if args.distinct_backgrounds:
        for key in (
            "compute_cycles",
            "kernel_cycles_dbg1_sum",
            "instret_sum",
            "unit_busy_cycles_sum",
            "output_region_sha256",
        ):
            if samples[0][key] != samples[1][key]:
                raise ValueError(f"two backgrounds differ in {key}")
        for phase0, phase1 in zip(samples[0]["phase_samples"], samples[1]["phase_samples"], strict=True):
            if (phase0["phase"], phase0["immutable_weight_upload_sha256"]) != (
                phase1["phase"],
                phase1["immutable_weight_upload_sha256"],
            ):
                raise ValueError("two backgrounds differ in phase upload")
            for group0, group1 in zip(phase0["groups"], phase1["groups"], strict=True):
                if {k: v for k, v in group0.items() if k != "full_vmem_sha256"} != {
                    k: v for k, v in group1.items() if k != "full_vmem_sha256"
                }:
                    raise ValueError("two backgrounds differ in image output or counters")
    elif samples[0] != samples[1]:
        raise ValueError("two complete three-phase model runs differ")
    cycles = samples[0]["compute_cycles"]
    busy = samples[0]["unit_busy_cycles_sum"]
    valid_macs = 50 * 2048 * 720
    receipt = {
        "schema": (
            "merlin.smolvla_gate_full_three_phase_mixed_same_core_model.v1"
            if args.mixed_units
            else "merlin.smolvla_gate_full_three_phase_same_core_model.v1"
        ),
        **({"output_units_per_group": [0, 1, 0, 1]} if args.mixed_units else {}),
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "one_core_per_complete_run": True,
        "distinct_omitted_vmem_backgrounds": args.distinct_backgrounds,
        "vmem_rehydrated_between_launches": False,
        "host_writes_between_launches": "immutable_prequantized_weights_only",
        "model_source": model_source_identity(args),
        "compile_manifest_sha256": digest(manifest_path.read_bytes()),
        "selected_rtl_revision": manifest["selected_rtl_revision"],
        "total_images": 32,
        "kernel_cycle_profile": (
            {"schema": "atlas.dbg1_c00_delta32.v1", "cycle_register": "DBG1/C11"}
            if args.expect_kernel_profile
            else None
        ),
        **(
            {
                "logical_output_elements": 50 * 2048,
                "padded_output_elements": 64 * 2048,
                "target_oracle_output_tiles": 2 * 64,
                "engine_busy_includes_weight_push_pop": True,
                "physical_imem_reload_cycles_measured": False,
                "compute_cycles_excluding_upload_and_imem_reload": cycles,
            }
            if args.mixed_units
            else {}
        ),
        "phase_n_tiles": list(PHASE_N_TILES),
        "phase_weight_upload_bytes": manifest["phase_weight_upload_bytes"],
        "total_immutable_weight_upload_bytes": sum(manifest["phase_weight_upload_bytes"]),
        "upload_cycles_measured": False,
        "compute_cycles_excluding_upload": cycles,
        "instret_sum": samples[0]["instret_sum"],
        "unit_busy_cycles_sum": busy,
        "mxu0_engine_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
        "mxu1_engine_busy_fraction": busy["MatrixExecutionUnitInner"] / cycles,
        "vpu_engine_busy_fraction": busy["VectorExecutionUnit"] / cycles,
        "valid_useful_macs": valid_macs,
        "valid_useful_mac_per_compute_cycle": valid_macs / cycles,
        "valid_useful_mac_per_kernel_cycle_dbg1": (
            valid_macs / samples[0]["kernel_cycles_dbg1_sum"] if args.expect_kernel_profile else None
        ),
        "source_fp32_mean_absolute_error": float(delta.mean()),
        "source_fp32_max_absolute_error": float(delta.max()),
        "exact_target_oracle": True,
        "checked_vmem_bytes_each_launch": 1048576 - 2048,
        "private_pack_scratch": [0, 2048],
        "persistent_output_region": [0xB9000, 0xF9000],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "samples": samples,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.host_packet_dir is not None:
        packet_dir = args.host_packet_dir.resolve()
        packet_dir.mkdir(parents=True)
        (packet_dir / "activation_bf16_physical.bin").write_bytes(staged_a)
        (packet_dir / "output_sentinel.bin").write_bytes(b"\xa5" * 262144)
        output_region = bytearray(262144)
        for m in range(2):
            for n in range(64):
                start = (m * 64 + n) * 2048
                output_region[start : start + 2048] = oracle_bytes[m, n]
        (packet_dir / "expected_output_region.bin").write_bytes(output_region)
        uploads = []
        for phase, count in enumerate(PHASE_N_TILES):
            first_n = sum(PHASE_N_TILES[:phase])
            raw = w_fp8[first_n : first_n + count].tobytes()
            name = f"phase{phase}_weights_fp8.bin"
            (packet_dir / name).write_bytes(raw)
            uploads.append(
                {"phase": phase, "vmem_byte": 0x18000, "file": name, "bytes": len(raw), "sha256": digest(raw)}
            )
        for entry in entries:
            raw = (args.compiled_root / entry["compiled_dir"] / "program.bin").read_bytes()
            if len(raw) != entry["program_bytes"] or digest(raw) != entry["program_sha256"]:
                raise ValueError("program changed during host packet export")
            (packet_dir / f"program_p{entry['phase']}g{entry['group']:02d}.bin").write_bytes(raw)
        packet = {
            "schema": "merlin.smolvla_gate_full_three_phase_profiled_host_packet.v1",
            "source_fixture_sha256": manifest["source_fixture_sha256"],
            "compile_manifest_sha256": digest(manifest_path.read_bytes()),
            "model_receipt_sha256": digest(args.out.read_bytes()),
            "mode_flag": "--atlas-bringup-no-dram",
            "profile_flag": manifest.get("profile_flag"),
            "mixed_units": args.mixed_units,
            "selected_rtl_revision": manifest["selected_rtl_revision"],
            "vmem_limit_bytes": 1048576,
            "imem_limit_bytes": 65536,
            "initial_omitted_vmem_bytes": "not staged; two uniform backgrounds qualified, arbitrary values not exhaustively proven",
            "omitted_vmem_tested_backgrounds": [0xCD, 0x5A],
            "activation": {
                "vmem_byte": 0x1000,
                "file": "activation_bf16_physical.bin",
                "bytes": len(staged_a),
                "sha256": digest(staged_a),
            },
            "output_initial": {
                "vmem_byte": 0xB9000,
                "file": "output_sentinel.bin",
                "bytes": 262144,
                "sha256": digest(b"\xa5" * 262144),
            },
            "output_expected": {
                "vmem_byte": 0xB9000,
                "file": "expected_output_region.bin",
                "bytes": len(output_region),
                "sha256": digest(output_region),
            },
            "phase_uploads": uploads,
            "entries": [
                {
                    "phase": entry["phase"],
                    "group": entry["group"],
                    "program_file": f"program_p{entry['phase']}g{entry['group']:02d}.bin",
                    "program_bytes": entry["program_bytes"],
                    "program_sha256": entry["program_sha256"],
                    "kernel_cycles_dbg1_model": samples[0]["phase_samples"][entry["phase"]]["groups"][entry["group"]][
                        "kernel_cycles_dbg1"
                    ],
                    "cycle_delta32_c00_model": samples[0]["phase_samples"][entry["phase"]]["groups"][entry["group"]][
                        "cycle_delta32_c00"
                    ],
                    "instret_delta32_c01_model": samples[0]["phase_samples"][entry["phase"]]["groups"][entry["group"]][
                        "instret"
                    ],
                    "output_tiles": [
                        {
                            "vmem_byte": 0xB9000 + (m * 64 + n) * 2048,
                            "bytes": 2048,
                            "sha256": digest(oracle_bytes[m, n]),
                        }
                        for m in range(2)
                        for n in (entry["global_n_tile_start"], entry["global_n_tile_start"] + 1)
                    ],
                }
                for entry in entries
            ],
        }
        (packet_dir / "manifest.json").write_text(json.dumps(packet, indent=2) + "\n")
    print(json.dumps({"compute_cycles": cycles, "valid_mac_per_cycle": valid_macs / cycles}))


if __name__ == "__main__":
    main()
