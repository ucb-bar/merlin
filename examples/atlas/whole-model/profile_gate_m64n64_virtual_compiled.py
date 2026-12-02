#!/usr/bin/env python3
"""Verify a compiler-generated M50-padded/N64-or-N128/K720 gate slice."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from collections import Counter
from pathlib import Path

from atlas_bringup_gate import digest, mxu0_target_oracle
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--n-tiles", type=int, choices=(2, 4), default=2)
    parser.add_argument("--mixed-units", action="store_true")
    parser.add_argument("--n-group-tiles", type=int, choices=(1, 2, 4))
    parser.add_argument("--prepacked-activation", action="store_true")
    parser.add_argument("--resident-pack-cache", action="store_true")
    parser.add_argument("--pack-lookahead", action="store_true")
    parser.add_argument("--program-json", type=Path)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export-loader-dir", type=Path)
    parser.add_argument("--export-full-state-dir", type=Path, help="export seed-317 full pre/post VMEM images")
    parser.add_argument(
        "--sparse-zero-init", action="store_true", help="zero all VMEM, stage only inputs and CD output sentinel"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt output must be fresh")
    if args.export_loader_dir is not None and args.export_loader_dir.exists():
        parser.error("loader export directory must be fresh")
    if args.export_full_state_dir is not None and args.export_full_state_dir.exists():
        parser.error("full-state export directory must be fresh")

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

    compiled_path = args.compiled_dir / "receipt.json"
    compiled = json.loads(compiled_path.read_text())
    source = compiled.get("source_receipt")
    if (
        compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or not isinstance(source, dict)
        or source.get("schema")
        != (
            f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_mixed_virtual_source.v1"
            if args.mixed_units
            else f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_virtual_source.v1"
        )
        or (source["logical_m"], source["padded_m"], source["n"], source["k"]) != (50, 64, args.n_tiles * 32, 720)
        or source.get("n_group_tiles", args.n_tiles) != (args.n_group_tiles or args.n_tiles)
        or source.get("prepacked_activation", False) != args.prepacked_activation
        or source.get("resident_pack_cache", False) != args.resident_pack_cache
        or source.get("pack_lookahead", False) != args.pack_lookahead
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
    ):
        raise ValueError("not the pinned M64 resident gate slice compile receipt")
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("binary hash or IMEM capacity differs")
    profiled = compiled.get("kernel_cycle_profile") is not None
    if profiled and compiled["kernel_cycle_profile"].get("schema") != "atlas.dbg1_c00_delta32.v1":
        raise ValueError("unsupported kernel-cycle profile window")
    source_site_fixture = source.get("source_fixture_schema") == "smolvla.atlas_full_session_gate_fixture.v1"
    chain_fixture = source.get("source_fixture_schema") == "smolvla.atlas_quantized_chain_gate_fixture.v1"
    session_fixture = source_site_fixture or chain_fixture
    if digest(args.fixture_npz.read_bytes()) != source["fixture_sha256"]:
        raise ValueError("pinned source fixture bytes differ")
    if session_fixture:
        capture_path = args.fixture_npz.with_name("receipt.json")
        capture = json.loads(capture_path.read_text())
        if (
            digest(capture_path.read_bytes()) != source["source_capture_receipt_sha256"]
            or capture["quantization_id"] != source["quantization_id"]
            or capture["fixture_sha256"] != source["fixture_sha256"]
            or (source["activation_e8m0_code"], source["weight_e8m0_code"]) != (121, 115)
            or source["output_scale_power"] != -18
            or (
                chain_fixture
                and (
                    source.get("quantized_chain_activation") is not True
                    or source.get("prefix_cache_sha256") != capture.get("prefix_cache_sha256")
                    or capture.get("matches_exported_quantized_flow_input") is not True
                )
            )
        ):
            raise ValueError("source-site or quantized-chain binding differs")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        if session_fixture:
            a_words = np.zeros((64, 736), dtype=np.uint16)
            a_words[:50, :720] = fixture["activation_bf16_words" if chain_fixture else "source_activation_bf16_words"]
            a_words = a_words.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
            a_fp8 = np.zeros((64, 736), dtype=np.uint8)
            a_fp8[:50, :720] = fixture["activation_fp8"]
            a_fp8 = a_fp8.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
            w_fp8 = np.zeros((128, 736), dtype=np.uint8)
            w_fp8[:, :720] = fixture["weight_fp8"]
            w_fp8 = w_fp8.reshape(4, 32, 23, 32).transpose(0, 2, 1, 3).copy()
            reference_fp32 = fixture["quantized_gate_output_fp32" if chain_fixture else "source_output_fp32"].copy()
            torchao_fp32 = None if chain_fixture else fixture["torchao_output_fp32"].copy()
        else:
            a_words = fixture["source_activation_bf16_words"].copy()
            a_fp8 = fixture["activation_fp8"].copy()
            w_fp8 = fixture["weight_fp8"][: args.n_tiles].copy()
            reference_fp32 = fixture["source_output_float32"][:, : args.n_tiles * 32].copy()
            torchao_fp32 = None
    if a_words.shape != (2, 23, 32, 32) or w_fp8.shape != (args.n_tiles, 23, 32, 32):
        raise ValueError("wrong M64/N source geometry")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padded input rows differ")
    staged_a = (
        a_fp8.astype("u1").tobytes()
        if args.prepacked_activation
        else a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2").tobytes()
    )
    activation_tile_bytes = 1024 if args.prepacked_activation else 2048
    staged_w = [w_fp8[n].tobytes() for n in range(args.n_tiles)]
    if (
        digest(staged_a) != source["input_staging_sha256"]
        or [digest(row) for row in staged_w] != source["weight_staging_sha256"]
    ):
        raise ValueError("source staging hashes differ")
    oracles = [
        [
            scale_to_bf16(mxu1_accumulate(a_fp8[m], w_fp8[n], 23), source.get("output_scale_power", -16))
            if args.mixed_units and n % 2
            else mxu0_target_oracle(a_fp8[m], w_fp8[n], source.get("output_scale_power", -16))
            for n in range(args.n_tiles)
        ]
        for m in range(2)
    ]
    if any(np.any(oracles[1][n][18:]) for n in range(args.n_tiles)):
        raise ValueError("M50 padded output rows are not zero")
    outputs = [
        oracles[m][n].reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
        for m in range(2)
        for n in range(args.n_tiles)
    ]
    if [digest(row) for row in outputs] != source["target_oracle_vmem_bytes_sha256"]:
        raise ValueError("independent target oracle hash differs")
    slots = source["slots_word"]
    first = min(slots.values()) * 4 - 4
    external_end = (slots[f"gate_output_1_{args.n_tiles - 1}"] + 512) * 4
    last = external_end + 4
    report = (args.compiled_dir / "compiled.mlir").read_text()
    used = re.search(r"frame_words_used = (\d+) : i32", report)
    if used is None:
        raise ValueError("compiler spill report is missing")
    spill_end = 0x84000 + int(used.group(1)) * 4
    if spill_end < external_end or spill_end > 0xC0000:
        raise ValueError("private spill extent escapes selected bank-2 frame")
    # AtlasVirtualAllocation reserves these two 1 KiB tiles for PACK and
    # PACK relayout in the bank-2 resident mode.  Larger N slices can leave
    # their final scratch values there; neither tile is an external boundary.
    pack_scratch_begin, pack_scratch_end = 0x20000, 0x20800
    initial = (
        bytearray(last - first)
        if args.sparse_zero_init
        else bytearray((index * 13 + 71) % 256 for index in range(last - first))
    )
    for m in range(2):
        for panel in range(23):
            at = slots[f"activation_{m}_{panel}"] * 4 - first
            source_at = (m * 23 + panel) * activation_tile_bytes
            initial[at : at + activation_tile_bytes] = staged_a[source_at : source_at + activation_tile_bytes]
    for n in range(args.n_tiles):
        for panel in range(23):
            at = slots[f"weight_{n}_{panel}"] * 4 - first
            initial[at : at + 1024] = staged_w[n][panel * 1024 : (panel + 1) * 1024]
    expected = bytearray(initial)
    for m in range(2):
        for n in range(args.n_tiles):
            at = slots[f"gate_output_{m}_{n}"] * 4 - first
            initial[at : at + 2048] = (b"\xcd" if args.sparse_zero_init else b"\xa5") * 2048
            expected[at : at + 2048] = outputs[m * args.n_tiles + n]
    full_expected = bytearray((b"\x00" if args.sparse_zero_init else b"\xcd") * 1048576)
    full_expected[first:last] = expected
    cache_begin = slots["packed_cache_0"] * 4 if args.resident_pack_cache else None
    cache_end = (slots["packed_cache_22"] + 256) * 4 if args.resident_pack_cache else None
    expected_cache = a_fp8[1].astype("u1").tobytes() if args.resident_pack_cache else None
    if args.resident_pack_cache and cache_end - cache_begin != len(expected_cache):
        raise ValueError("resident FP8 cache extent differs")

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected RTL differs")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    operation_counts = None
    if args.program_json is not None:
        program = json.loads(args.program_json.read_text())
        operation_counts = {
            unit: Counter(
                row["operation"]
                for row in program["instructions"]
                if row["operation"].startswith("atlas.mxu_") and row["fields"]["unit"] == unit
            )
            for unit in (0, 1)
        }
        expected_matmuls = 2 * 23 * (args.n_tiles // 2 if args.mixed_units else args.n_tiles)
        if operation_counts[0]["atlas.mxu_matmul"] != expected_matmuls or operation_counts[1]["atlas.mxu_matmul"] != (
            expected_matmuls if args.mixed_units else 0
        ):
            raise ValueError("compiled image omitted or reassigned useful matrix updates")
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    samples = []
    for seed in (317, 719):
        config.arch_state_config = dataclasses.replace(config.arch_state_config, init_seed=seed)
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0 if args.sparse_zero_init else 0xCD)
        core.arch_state.write_vmem(first, 0, torch.frombuffer(initial, dtype=torch.uint8))
        prelaunch_full_vmem = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        prelaunch_full_vmem_sha256 = digest(prelaunch_full_vmem)
        if seed == 317 and args.export_full_state_dir is not None:
            args.export_full_state_dir.mkdir(parents=True)
            (args.export_full_state_dir / "prelaunch.vmem.bin").write_bytes(prelaunch_full_vmem)
        core.arch_state.halted = False
        start = core.cycle_count
        engines = {type(unit).__name__: unit for unit in core.exus if hasattr(unit, "busy_cycles")}
        # Index bits are MXU0, MXU1, VPU.  Count the same target cycles as
        # the device interval, including cycles when all three are idle.
        busy_histogram = {f"{mask:03b}": 0 for mask in range(8)}
        compute_only_histogram = {f"{mask:03b}": 0 for mask in range(8)}
        while not core.is_finished() and core.cycle_count - start < 300000:
            before = {name: unit.busy_cycles for name, unit in engines.items()}
            compute_before = {
                name: any(op.kind == "compute" for op in engines[name]._ops)
                for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner")
            }
            core.tick()
            m0 = engines["MatrixExecutionUnitSystolic"].busy_cycles > before["MatrixExecutionUnitSystolic"]
            m1 = engines["MatrixExecutionUnitInner"].busy_cycles > before["MatrixExecutionUnitInner"]
            vpu = engines["VectorExecutionUnit"].busy_cycles > before["VectorExecutionUnit"]
            busy_histogram[f"{int(m0)}{int(m1)}{int(vpu)}"] += 1
            compute_after = {name: any(op.kind == "compute" for op in engines[name]._ops) for name in compute_before}
            c0 = compute_before["MatrixExecutionUnitSystolic"] or compute_after["MatrixExecutionUnitSystolic"]
            c1 = compute_before["MatrixExecutionUnitInner"] or compute_after["MatrixExecutionUnitInner"]
            compute_only_histogram[f"{int(c0)}{int(c1)}{int(vpu)}"] += 1
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled M64/N gate slice failed to halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if seed == 317 and args.export_full_state_dir is not None:
            (args.export_full_state_dir / "postlaunch.vmem.bin").write_bytes(observed)
        for begin, end in (
            (0, pack_scratch_begin),
            (pack_scratch_end, external_end),
            (spill_end, 1048576),
        ):
            if observed[begin:end] != full_expected[begin:end]:
                mismatch = next(i for i in range(begin, end) if observed[i] != full_expected[i])
                raise ValueError(f"compiled M64/N output, input or VMEM guard differs at {mismatch:#x}")
        if args.resident_pack_cache and observed[cache_begin:cache_end] != expected_cache:
            raise ValueError("resident FP8 pack cache differs from captured Atlas FP8 bytes")
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["DmaExecutionUnit"]:
            raise ValueError("DMA was active")
        cycles = core.cycle_count - start
        kernel_cycles = core.arch_state.read_csrf(0xC11) if profiled else None
        if profiled and (core.arch_state.read_csrf(0xC10) != 1 or not cycles - 16 <= kernel_cycles <= cycles):
            raise ValueError("DBG1 kernel-cycle profile failed")
        if sum(busy_histogram.values()) != cycles:
            raise ValueError("busy histogram does not cover the target-cycle interval")
        if sum(compute_only_histogram.values()) != cycles:
            raise ValueError("compute-only histogram does not cover the full model interval")
        for bit, name in enumerate(("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")):
            if sum(count for state, count in busy_histogram.items() if state[bit] == "1") != busy[name]:
                raise ValueError(f"busy histogram differs from {name} counter")
        overlap01 = sum(count for state, count in busy_histogram.items() if state[:2] == "11")
        overlap0v = sum(count for state, count in busy_histogram.items() if state[0] == state[2] == "1")
        overlap1v = sum(count for state, count in busy_histogram.items() if state[1] == state[2] == "1")
        samples.append(
            {
                "device_cycles": cycles,
                "kernel_cycle_delta32_dbg1": kernel_cycles,
                "cycle_csr": core.arch_state.read_csrf(0xC00),
                "instruction_csr": core.arch_state.read_csrf(0xC01),
                "prelaunch_full_vmem_sha256": prelaunch_full_vmem_sha256,
                "unit_busy_cycles": busy,
                "mxu0_mxu1_vpu_busy_histogram": busy_histogram,
                "mxu0_mxu1_compute_only_vpu_busy_histogram": compute_only_histogram,
                "mxu_compute_only_busy_cycles": {
                    "0": sum(count for state, count in compute_only_histogram.items() if state[0] == "1"),
                    "1": sum(count for state, count in compute_only_histogram.items() if state[1] == "1"),
                },
                "output_sha256": [
                    digest(observed[slots[f"gate_output_{m}_{n}"] * 4 : slots[f"gate_output_{m}_{n}"] * 4 + 2048])
                    for m in range(2)
                    for n in range(args.n_tiles)
                ],
                "full_vmem_sha256": digest(observed),
                "pack_scratch_sha256": digest(observed[pack_scratch_begin:pack_scratch_end]),
                "private_spill_sha256": digest(observed[external_end:spill_end]),
                "resident_pack_cache_sha256": digest(observed[cache_begin:cache_end])
                if args.resident_pack_cache
                else None,
                "mxu0_mxu1_concurrent_busy_cycles": overlap01,
                "mxu0_vpu_concurrent_busy_cycles": overlap0v,
                "mxu1_vpu_concurrent_busy_cycles": overlap1v,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("two compiled M64/N model runs differ")
    oracle_float = np.empty((64, args.n_tiles * 32), dtype=np.float32)
    for m in range(2):
        for n in range(args.n_tiles):
            oracle_float[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = (oracles[m][n].astype(np.uint32) << 16).view(
                np.float32
            )
    delta = np.abs(oracle_float[:50] - reference_fp32)
    torchao_delta = np.abs(oracle_float[:50] - torchao_fp32) if torchao_fp32 is not None else None
    cycles = samples[0]["device_cycles"]
    target_cycles = samples[0]["kernel_cycle_delta32_dbg1"] if profiled else cycles
    useful_macs = 50 * args.n_tiles * 32 * 720
    if (
        source.get("valid_useful_mac_count", useful_macs) != useful_macs
        or source.get("issued_mac_count", 64 * args.n_tiles * 32 * 736) != 64 * args.n_tiles * 32 * 736
        or source.get("vpu_output_scale_valid_lane_ops", 50 * args.n_tiles * 32) != 50 * args.n_tiles * 32
        or source.get("vpu_output_scale_issued_lane_ops", 64 * args.n_tiles * 32) != 64 * args.n_tiles * 32
    ):
        raise ValueError("source-valid or padded-issued work count changed")
    useful_macs_by_unit = {
        str(unit): 50 * sum((n % 2 if args.mixed_units else 0) == unit for n in range(args.n_tiles)) * 32 * 720
        for unit in (0, 1)
    }
    n_group_tiles = args.n_group_tiles or args.n_tiles
    receipt = {
        "schema": (
            f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_mixed_virtual_compiled_model.v1"
            if args.mixed_units
            else f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_virtual_compiled_model.v1"
        ),
        "output_units": [n % 2 if args.mixed_units else 0 for _m in range(2) for n in range(args.n_tiles)],
        "execution_tier": "npu_model_only",
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1"
        if profiled
        else "npu_model.program_start_to_drained_ecall.v1",
        "device_cycles_window_id": "npu_model.program_start_to_drained_ecall.v1",
        "busy_histogram_window_id": "npu_model.program_start_to_drained_ecall.v1",
        "compute_only_histogram_window_id": "npu_model.program_start_to_drained_ecall.v1",
        "compute_only_event_definition": (
            "per cycle any live npu_model MXU _Operation.kind == compute before or after Core.tick; "
            "excludes standalone weight/activation pushes and pops; provisional RTL computeBusy analogue"
        ),
        "board_runs": 0,
        "compiler_receipt_sha256": digest(compiled_path.read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "request_digest": source["request_digest"],
        "quantization_id": source.get("quantization_id"),
        "source_fixture_schema": source.get("source_fixture_schema"),
        "quantized_chain_activation": source.get("quantized_chain_activation", False),
        "prefix_cache_sha256": source.get("prefix_cache_sha256"),
        "model_source": model_source_identity(args),
        "random_init_seeds": [317, 719],
        "samples": samples,
        "target_cycles": target_cycles,
        "exact_target_oracle": True,
        "valid_m_rows": [32, 18],
        "padded_m_rows": 14,
        "valid_useful_mac_count": useful_macs,
        "issued_mac_count": source.get("issued_mac_count", 64 * args.n_tiles * 32 * 736),
        "valid_useful_mac_per_cycle": useful_macs / cycles,
        "valid_useful_mac_per_target_cycle": useful_macs / target_cycles,
        "valid_useful_macs_by_unit": useful_macs_by_unit,
        "valid_mxu_peak_fraction_by_unit": {
            unit: count / (32 * 32 * cycles) for unit, count in useful_macs_by_unit.items()
        },
        "valid_mxu_peak_fraction_by_unit_target_window": {
            unit: count / (32 * 32 * target_cycles) for unit, count in useful_macs_by_unit.items()
        },
        "nominal_mxu_peak_macs_per_cycle_by_unit": {"0": 1024, "1": 1024},
        "peak_basis": "structural_nominal",
        "nominal_peak_basis": (
            "32x32x32 MACs per 32-cycle tile initiation; structural upper bound, not calibrated physical MXU1 peak"
        ),
        "source_unique_vpu_pack_elements": 0 if args.prepacked_activation else 50 * 720,
        "issued_valid_vpu_pack_elements": 0
        if args.prepacked_activation
        else 50 * 720 * (1 if args.resident_pack_cache else args.n_tiles // n_group_tiles),
        "prepacked_activation_diagnostic": args.prepacked_activation,
        "resident_pack_cache": args.resident_pack_cache,
        "pack_lookahead": args.pack_lookahead,
        "valid_vpu_scale_elements": 50 * args.n_tiles * 32,
        "issued_vpu_scale_elements": source.get("vpu_output_scale_issued_lane_ops", 64 * args.n_tiles * 32),
        "memory_model": "bringup_no_dram_vmem_only",
        "full_vmem_state_export": {
            "directory": str(args.export_full_state_dir.resolve()),
            "seed": 317,
            "prelaunch_file": "prelaunch.vmem.bin",
            "postlaunch_file": "postlaunch.vmem.bin",
            "bytes_per_image": 1048576,
        }
        if args.export_full_state_dir is not None
        else None,
        "initial_vmem_policy": "zero_plus_sparse_inputs_cd_output"
        if args.sparse_zero_init
        else "cd_fill_plus_all_external_slots",
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "mxu0_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] / cycles,
        "mxu1_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitInner"] / cycles,
        "vpu_engine_busy_fraction": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / cycles,
        "reference_fp32_scope": "quantized_chain_gate_output" if chain_fixture else "source_model_gate_output",
        "reference_fp32_mean_absolute_error": float(delta.mean()),
        "reference_fp32_max_absolute_error": float(delta.max()),
        "source_fp32_mean_absolute_error": float(delta.mean()) if not chain_fixture else None,
        "source_fp32_max_absolute_error": float(delta.max()) if not chain_fixture else None,
        "quantized_chain_fp32_mean_absolute_error": float(delta.mean()) if chain_fixture else None,
        "quantized_chain_fp32_max_absolute_error": float(delta.max()) if chain_fixture else None,
        "torchao_fp32_mean_absolute_error": float(torchao_delta.mean()) if torchao_delta is not None else None,
        "torchao_fp32_max_absolute_error": float(torchao_delta.max()) if torchao_delta is not None else None,
        "checked_vmem_start": 0,
        "checked_vmem_end": 1048576,
        "private_spill_range": [external_end, spill_end],
        "private_pack_scratch_range": [pack_scratch_begin, pack_scratch_end],
        "checked_vmem_bytes": 1048576 - (spill_end - external_end) - (pack_scratch_end - pack_scratch_begin),
        "compiled_mxu_operation_counts": {str(unit): dict(counts) for unit, counts in operation_counts.items()}
        if operation_counts is not None
        else None,
        "requires_dram": False,
        "dma_bytes": 0,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.export_loader_dir is not None:
        export = args.export_loader_dir
        export.mkdir(parents=True)
        activation_bytes = staged_a
        weight_bytes = b"".join(staged_w)
        output_bytes = b"".join(outputs)
        program_bytes = image
        regions = (
            ("activation", "activation.bin", slots["activation_0_0"] * 4, activation_bytes),
            ("weight", "weight.bin", slots["weight_0_0"] * 4, weight_bytes),
            ("expected_output", "expected-output.bin", slots["gate_output_0_0"] * 4, output_bytes),
        )
        if slots["weight_0_0"] * 4 != slots["activation_0_0"] * 4 + len(activation_bytes) or slots[
            "gate_output_0_0"
        ] * 4 != slots["weight_0_0"] * 4 + len(weight_bytes):
            raise ValueError("loader regions are not contiguous")
        manifest_regions = []
        for purpose, filename, at, data in regions:
            if at % 4 or len(data) % 4:
                raise ValueError("loader region must be word aligned")
            (export / filename).write_bytes(data)
            manifest_regions.append(
                {
                    "purpose": purpose,
                    "file": filename,
                    "vmem_byte_address": at,
                    "word_count": len(data) // 4,
                    "sha256": digest(data),
                }
            )
        (export / "program.bin").write_bytes(program_bytes)
        loader_manifest = {
            "schema": "merlin.atlas_sparse_resident_loader.v1",
            "scope": receipt["reference_fp32_scope"],
            "quantization_id": source.get("quantization_id"),
            "program_file": "program.bin",
            "program_sha256": digest(program_bytes),
            "program_imem_words": len(program_bytes) // 4,
            "input_regions": manifest_regions[:2],
            "expected_output_region": manifest_regions[2],
            "expected_output_tile_sha256": [digest(row) for row in outputs],
            "model_receipt_sha256": digest(args.out.read_bytes()),
            "model_prelaunch_full_vmem_sha256": samples[0]["prelaunch_full_vmem_sha256"],
            "full_vmem_hash_requires_cd_fill": True,
            "sparse_loader_checks_only_declared_outputs": True,
            "board_runs": 0,
        }
        (export / "manifest.json").write_text(json.dumps(loader_manifest, indent=2) + "\n")
    print(json.dumps({"cycles": cycles, "valid_mac_per_cycle": useful_macs / cycles}))


if __name__ == "__main__":
    main()
