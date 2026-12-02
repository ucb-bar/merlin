#!/usr/bin/env python3
"""Qualify the compiler-generated source-derived down K64 DMA tile.

This is a diagnostic boundary from the older [122, 116] quantization fixture.
The host stages source tensors in DRAM; all packing, accumulation and scaling
run in Atlas. It is not a connected or full SmolVLA layer.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def qualify(args: argparse.Namespace) -> tuple[dict, dict[str, bytes]]:
    import numpy as np
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.configs.rtl_math import fma_bits
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    model_identity = model_source_identity(args)
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_root), "rev-parse", "HEAD"], text=True
    ).strip()

    receipt = json.loads(args.fixture_receipt.read_text())
    abi = json.loads(args.virtual_abi.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_expert_projection_tile.v1"
        or not receipt["module"].endswith(".down_proj")
        or receipt["tile_mnk"] != [32, 32, 2048]
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
        or abi["mode"] != "dram"
        or abi["panel_count"] != 2
        or abi["fixture_sha256"] != receipt["fixture_sha256"]
        or abi["e8m0_codes"] != [122, 116]
        or sha(args.virtual_source.read_bytes()) != abi["source_sha256"]
    ):
        raise ValueError("source fixture or DRAM virtual ABI differs")
    with np.load(args.fixture, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    for key, array in arrays.items():
        recorded = receipt["arrays"][key]
        if list(array.shape) != recorded["shape"] or sha(array.tobytes()) != recorded["sha256"]:
            raise ValueError(f"source tensor {key} differs")

    activation = arrays["source_activation_bf16_words"]
    weight = arrays["weight_fp8"]
    panel_payloads = []
    for panel in range(2):
        physical_activation = pack_bf16_pair_halves(activation[panel].astype("<u2").tobytes())
        physical_weight = weight[panel].tobytes()
        source_row = abi["input_panels"][panel]
        if (
            sha(physical_activation) != source_row["activation_physical_sha256"]
            or sha(physical_weight) != source_row["weight_sha256"]
        ):
            raise ValueError("DRAM operand differs from source ABI")
        panel_payloads.extend((physical_activation, physical_weight))

    # Independent ordered RTL arithmetic witness. This avoids comparing one
    # model execution with another execution of the same compiled program.
    acc = np.zeros((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(2):
                for k in range(32):
                    value = fma_bits(int(arrays["activation_fp8"][panel, row, k]), int(weight[panel, col, k]), value)
            acc[row, col] = value
    exponent = receipt["activation_e8m0_code"] + receipt["weight_e8m0_code"] - 254
    factor = torch.tensor(2.0**exponent, dtype=torch.bfloat16)
    acc_bf16 = torch.from_numpy(acc.view(np.int16).copy()).view(torch.bfloat16)
    expected_words = RtlNumerics.mul(acc_bf16, factor.expand_as(acc_bf16)).view(torch.int16).numpy().view(np.uint16)
    expected_output = pack_bf16_pair_halves(expected_words.astype("<u2").tobytes())

    image = args.program.read_bytes()
    inventory = json.loads((args.atlas_root / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, image)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    metadata = json.loads(args.program_json.read_text())
    machine_ir = args.machine_ir.read_text()
    if (
        "atlas.generated_from_virtual" not in machine_ir
        or "atlas.virtual_source_memory_contract" not in machine_ir
        or 'atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' not in machine_ir
        or "atlas.dma" not in machine_ir
    ):
        raise ValueError("program is not the profiled DRAM virtual compiler lowering")
    counts = Counter(row["operation"] for row in metadata["instructions"])
    if (
        len(image) > 65536
        or metadata["word_count"] * 4 != len(image)
        or counts["atlas.dma"] != 5
        or counts["atlas.dma_wait"] != 5
        or counts["atlas.mxu_matmul"] != 2
        or counts["atlas.vpu_pack"] != 4
        or counts["atlas.vpu_binary"] != 1
    ):
        raise ValueError("compiled instruction or IMEM admission differs")

    base = 0x90000000
    output_address = 0x90040000
    span_bytes = output_address + len(expected_output) - base
    placements = [
        (base, panel_payloads[0], "activation_panel_0"),
        (base + 0x800, panel_payloads[1], "weight_panel_0"),
        (base + 0x1000, panel_payloads[2], "activation_panel_1"),
        (base + 0x1800, panel_payloads[3], "weight_panel_1"),
    ]
    torch.set_num_threads(1)
    samples = []
    backgrounds = {
        "0x5a": b"\x5a" * span_bytes,
        "prng812": np.random.default_rng(812).integers(0, 256, span_bytes, dtype=np.uint8).tobytes(),
    }
    initial_hashes = {}
    final_hashes = {}
    for background, fill in backgrounds.items():
        initial = bytearray(fill)
        for address, payload, _ in placements:
            initial[address - base : address - base + len(payload)] = payload
        initial[output_address - base : output_address - base + 2048] = b"\xa5" * 2048
        expected_dram = bytearray(initial)
        expected_dram[output_address - base : output_address - base + 2048] = expected_output
        initial_hashes[background] = sha(initial)
        final_hashes[background] = sha(expected_dram)
        for seed in (317, 719):
            config = DefaultHardwareConfig()
            config.arch_state_config = dataclasses.replace(
                config.arch_state_config,
                numerics="rtl",
                randomize_init=True,
                init_seed=seed,
                vmem_size=1048576,
            )
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.write_dram(base, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
            core.arch_state.halted = False
            unit_before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            csr_cycle_before = core.arch_state.read_csrf(0xC00)
            csr_inst_before = core.arch_state.read_csrf(0xC01)
            dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
            dma_load_beats = dma_store_beats = 0
            start = core.cycle_count
            while not core.is_finished() and core.cycle_count - start < 100000:
                core.tick()
                beat = dma.last_cycle.a
                if beat is not None:
                    if beat[2]:
                        dma_store_beats += 1
                    else:
                        dma_load_beats += 1
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise ValueError("compiler-generated DMA tile failed to halt and drain")
            cycles = core.cycle_count - start
            c00 = (core.arch_state.read_csrf(0xC00) - csr_cycle_before) & 0xFFFFFFFF
            c01 = (core.arch_state.read_csrf(0xC01) - csr_inst_before) & 0xFFFFFFFF
            dbg0 = core.arch_state.read_csrf(0xC10)
            dbg1 = core.arch_state.read_csrf(0xC11)
            observed = bytes(core.arch_state.read_dram(base, span_bytes).numpy().tobytes())
            busy = {
                type(unit).__name__: unit.busy_cycles - unit_before[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            core.stop()
            if observed != expected_dram:
                first = next(
                    i for i, (left, right) in enumerate(zip(observed, expected_dram, strict=True)) if left != right
                )
                raise ValueError(
                    f"DRAM or guard differs at {base + first:#x}: {observed[first]:#x} != {expected_dram[first]:#x}"
                )
            if (
                dbg0 != 1
                or not 0 < dbg1 <= c00 <= cycles
                or c01 <= 0
                or dma_load_beats * config.dma_beat_bytes != 6144
                or dma_store_beats * config.dma_beat_bytes != 2048
            ):
                raise ValueError(
                    f"DBG/CSR/DMA contract differs: {cycles=} {c00=} {c01=} {dbg0=} {dbg1=} {dma_load_beats=} {dma_store_beats=}"
                )
            samples.append(
                {
                    "background": background,
                    "seed": seed,
                    "program_start_to_drained_ecall_cycles": cycles,
                    "c00_delta": c00,
                    "c01_delta": c01,
                    "target_cycles_dbg1": dbg1,
                    "completion_dbg0": dbg0,
                    "dram_output_sha256": sha(observed[output_address - base :]),
                    "dram_full_span_sha256": sha(observed),
                    "dma_load_bytes": dma_load_beats * config.dma_beat_bytes,
                    "dma_store_bytes": dma_store_beats * config.dma_beat_bytes,
                    "unit_busy_cycles_program_window": busy,
                }
            )
    dynamic_keys = (
        "program_start_to_drained_ecall_cycles",
        "c00_delta",
        "c01_delta",
        "target_cycles_dbg1",
        "completion_dbg0",
        "dram_output_sha256",
        "dma_load_bytes",
        "dma_store_bytes",
        "unit_busy_cycles_program_window",
    )
    if any(
        {key: row[key] for key in dynamic_keys} != {key: samples[0][key] for key in dynamic_keys} for row in samples[1:]
    ):
        raise ValueError("two background patterns and two initialization seeds differ")
    regions = [
        {"name": name, "physical_address": address, "bytes": len(payload), "sha256": sha(payload)}
        for address, payload, name in placements
    ]
    regions.append(
        {"name": "output_prefill", "physical_address": output_address, "bytes": 2048, "sha256": sha(b"\xa5" * 2048)}
    )
    result = {
        "schema": "merlin.smolvla_down_k64_dram_model.v1",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "pretrained_down_only_k64_older_quantization",
        "checkpoint": receipt["checkpoint"],
        "source_module": receipt["module"],
        "fixture_sha256": receipt["fixture_sha256"],
        "virtual_source_sha256": abi["source_sha256"],
        "machine_ir_sha256": sha(args.machine_ir.read_bytes()),
        "atlas_compiler_revision": atlas_revision,
        "selected_variant_inventory_sha256": sha(
            (args.atlas_root / "docs/selected-variant-inventory.json").read_bytes()
        ),
        "selected_rtl_revision": metadata["selected_rtl_revision"],
        "model_source": model_identity,
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "quantization_codes": [122, 116],
        "tile_mnk": [32, 32, 64],
        "imem_capacity_bytes": 65536,
        "vmem_capacity_bytes": 1048576,
        "dram_base": base,
        "dram_span_bytes": span_bytes,
        "memory_path_id": "npu_model.ee290sim_vcs_probe.curve.v1",
        "firesim_memory_path_id": "firesim.serialtl_chiptop1_axi_fased_ddr3.v1",
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1",
        "source_useful_macs": 32 * 32 * 64,
        "mxu0_peak_macs_per_cycle": 1024,
        "peak_basis": "structural_nominal",
        "source_useful_mxu0_fraction_model": (32 * 32 * 64) / (1024 * samples[0]["target_cycles_dbg1"]),
        "expected_dram_output_sha256": sha(expected_output),
        "initial_dram_span_sha256_by_background": initial_hashes,
        "expected_final_dram_span_sha256_by_background": final_hashes,
        "sparse_background_invariance": "0x5a and PRNG812 span backgrounds; seeds 317 and 719; exact output and DBG1/C01; compiler source-memory contract limits DMA reads to the four operand regions",
        "dram_input_regions": regions,
        "dma_bytes": {"load": 6144, "store": 2048, "total": 8192},
        "operation_counts": dict(sorted(counts.items())),
        "numerical_oracle": "independent selected RTL ordered FP8 FMA plus RTL BF16 scale; full declared DRAM span exact",
        "model_memory_timing_note": "EE290Sim VCS curve; not calibrated to FireSim tethered FASED DDR3",
        "samples": samples,
    }
    blobs = {name: payload for _, payload, name in placements}
    blobs["output_prefill"] = b"\xa5" * 2048
    blobs["expected_output"] = expected_output
    blobs["program"] = image
    blobs["virtual_source"] = args.virtual_source.read_bytes()
    blobs["virtual_abi"] = args.virtual_abi.read_bytes()
    blobs["program_json"] = args.program_json.read_bytes()
    blobs["machine_ir"] = args.machine_ir.read_bytes()
    return result, blobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixture",
        "fixture-receipt",
        "virtual-abi",
        "virtual-source",
        "program",
        "program-json",
        "machine-ir",
        "atlas-root",
        "model-root",
        "model-git-dir",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--export-loader-dir", type=Path)
    args = parser.parse_args()
    result, blobs = qualify(args)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.export_loader_dir:
        output_dir = args.export_loader_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        extensions = {"virtual_source": ".mlir", "machine_ir": ".mlir", "virtual_abi": ".json", "program_json": ".json"}
        for name, payload in blobs.items():
            (output_dir / f"{name}{extensions.get(name, '.bin')}").write_bytes(payload)
        region_records = []
        for region in result["dram_input_regions"]:
            name = region["name"]
            payload = blobs[name]
            if len(payload) != region["bytes"] or sha(payload) != region["sha256"]:
                raise ValueError("sparse loader region differs from qualified model")
            region_records.append({**region, "path": f"{name}.bin"})
        loader = {
            "schema": "merlin.atlas_sparse_dram_loader.v1",
            "workload_scope": "diagnostic",
            "diagnostic_kind": result["diagnostic_kind"],
            "memory_path_id": result["firesim_memory_path_id"],
            "source_fixture_sha256": result["fixture_sha256"],
            "virtual_source_sha256": result["virtual_source_sha256"],
            "model_receipt_path": args.out.name,
            "model_receipt_sha256": sha(args.out.read_bytes()),
            "program": {
                "path": "program.bin",
                "bytes": len(blobs["program"]),
                "sha256": result["program_sha256"],
                "imem_limit_bytes": 65536,
            },
            "dram_write_regions": region_records,
            "expected_output": {
                "physical_address": 0x90040000,
                "path": "expected_output.bin",
                "bytes": 2048,
                "sha256": result["expected_dram_output_sha256"],
            },
            "model_reference": {
                "window_id": result["measurement_window_id"],
                "target_cycles_dbg1": result["samples"][0]["target_cycles_dbg1"],
                "instret_c01": result["samples"][0]["c01_delta"],
                "dma_load_bytes": 6144,
                "dma_store_bytes": 2048,
            },
            "host_elf_nonoverlap": "checked by FireSim host builder for its actual ELF",
            "dram_background_scope": "four replay backgrounds prove output/DBG1 invariant; only sparse declared writes required by compiled source-memory contract",
        }
        (output_dir / "sparse_loader.json").write_text(json.dumps(loader, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_sha256": result["program_sha256"],
                "target_cycles_dbg1": result["samples"][0]["target_cycles_dbg1"],
                "output_sha256": result["expected_dram_output_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
