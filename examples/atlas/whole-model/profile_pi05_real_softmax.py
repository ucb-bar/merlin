#!/usr/bin/env python3
"""Run generated π₀.₅ expert softmax region 117 on source-derived scores.

The host score/mask admission and packing are checked separately. This runs
only the selected device region, with pinned RTL numerics and DMA curve.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def packed_tile(values: np.ndarray, *, row_start: int, col_start: int, pad: int, pad_row: int | None = None) -> bytes:
    logical = np.full((32, 32), pad, dtype="<u2")
    row_end, col_end = min(row_start + 32, 400), min(col_start + 32, 1018)
    if pad_row is not None and col_end > col_start:
        logical[row_end - row_start :, : col_end - col_start] = pad_row
    if row_end > row_start and col_end > col_start:
        logical[: row_end - row_start, : col_end - col_start] = values[row_start:row_end, col_start:col_end]
    return logical.reshape(32, 2, 16).transpose(1, 0, 2).copy().tobytes()


def unpack_tile(raw: bytes) -> np.ndarray:
    if len(raw) != 2048:
        raise ValueError("softmax tile is not 2048 bytes")
    return np.frombuffer(raw, dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-prepare", type=Path, required=True)
    parser.add_argument("--host-prepare-files", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--atlas-mlir-root", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-bin", type=Path, required=True)
    parser.add_argument("--physical-output-bin", type=Path)
    parser.add_argument("--max-cycles", type=int, default=100_000_000)
    parser.add_argument("--progress-every", type=int, default=1_000_000)
    args = parser.parse_args()
    if (
        args.out.exists()
        or args.output_bin.exists()
        or (args.physical_output_bin and args.physical_output_bin.exists())
    ):
        parser.error("fresh output paths required")
    sys.path.insert(0, str(args.atlas_mlir_root.resolve()))
    sys.path.insert(0, str(args.atlas_mlir_root.resolve() / "python"))
    sys.path.insert(0, str(args.merlin_root.resolve() / "src"))
    sys.path.insert(0, str(args.model_root.resolve()))
    import npu_model
    from atlas_mlir_native.binding import check_io_memory_manifest
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve() / "npu_model"):
        raise ValueError("loaded npu_model source differs")
    identity = model_source_identity(args)
    if identity["revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5":
        raise ValueError("npu_model revision differs")
    if (
        sha((args.model_root / "npu_model/configs/rtl_math.py").read_bytes())
        != "ba3e207c471e4e0f4ceb1aa5f1279ebfb174a07182f76c46dc47c301f9327797"
    ):
        raise ValueError("RTL arithmetic source differs")
    host_raw = args.host_prepare.read_bytes()
    host = json.loads(host_raw)
    if (
        host["schema"]
        not in (
            "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1",
            "merlin.atlas_pi05_measured_score_softmax_prepare.v1",
        )
        or not host["generated_host_prepare_accepted"]
        or host["scores_shape"] != [1, 8, 50, 1018]
    ):
        raise ValueError("source host preparation differs")
    files = {}
    for name, record in host["files"].items():
        raw = (args.host_prepare_files / name).read_bytes()
        if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
            raise ValueError(f"source or packed softmax bytes differ: {name}")
        files[name] = raw
    if set(files) != {
        "source-scores-f32.bin",
        "source-mask-f32.bin",
        "encoded-scores-bf16.bin",
        "encoded-keep-bf16.bin",
    }:
        raise ValueError("softmax input set differs")
    scores = np.frombuffer(files["source-scores-f32.bin"], dtype="<f4").reshape(1, 8, 50, 1018)
    mask = np.frombuffer(files["source-mask-f32.bin"], dtype="<f4").reshape(1, 1, 50, 1018)
    encoded = np.frombuffer(files["encoded-scores-bf16.bin"], dtype="<u2").reshape(400, 1018)
    keep = np.frombuffer(files["encoded-keep-bf16.bin"], dtype="<u2").reshape(400, 1018)
    manifest_raw = (args.compiled / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    with codegen_options(CodegenOptions(io_memory_bytes=manifest["io_memory_bytes"])):
        check_io_memory_manifest(manifest)
    execution_raw = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_raw)
    plan = json.loads((args.compiled / "row-softmax-plan.json").read_text())
    program = (args.compiled / "program.bin").read_bytes()
    if (
        manifest["schema"] != "atlas.row_loop_compilation.v1"
        or manifest["binary_sha256"] != sha(program)
        or manifest["execution_plan_sha256"] != sha(execution_raw)
        or execution["schema"] != "atlas.row_loop_execution_plan.v1"
        or execution["shape"] != [400, 1018]
        or execution["groups"] != 13
        or execution["readonly_stride_bytes"] != 131072
        or execution["output_stride_bytes"] < 32 * 2048
        or execution["output_stride_bytes"] % 2048
        or plan["column_tiles"] != 32
        or plan["mask_application"] != "multiply-exponentials-before-global-row-sum"
    ):
        raise ValueError("compiled softmax plan differs")
    inventory = json.loads((args.atlas_mlir_root / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, program)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    curve_path = args.model_root / "npu_model/configs/memory_curves/ee290sim_vcs_probe.json"
    if (
        config.dma_memory_backend != "curve"
        or config.dma_memory_params != {"curves": "ee290sim_vcs_probe.json"}
        or sha(curve_path.read_bytes()) != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
    ):
        raise ValueError("npu_model memory curve differs")
    core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
    core.load_program(InstantiableProgram(instructions))
    core.arch_state.vmem.fill_(0xCD)
    core.arch_state.halted = True
    dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
    if not isinstance(dma.backend, CurveMemoryBackend):
        raise ValueError("Core did not instantiate calibrated curve memory")
    readonly = execution["readonly_base"]
    output = execution["output_base"]
    base = readonly - 64
    end = output + execution["groups"] * execution["output_stride_bytes"] + 64
    initial = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    score_bytes = keep_bytes = 0
    for group in range(13):
        for col in range(32):
            score_tile = packed_tile(encoded, row_start=group * 32, col_start=col * 32, pad=0xC200)
            keep_tile = packed_tile(keep, row_start=group * 32, col_start=col * 32, pad=0, pad_row=0x3F80)
            score_address = readonly + group * execution["readonly_stride_bytes"] + col * 2048
            keep_address = score_address + 65536
            initial[score_address - base : score_address - base + 2048] = score_tile
            initial[keep_address - base : keep_address - base + 2048] = keep_tile
            score_bytes += 2048
            keep_bytes += 2048
    core.arch_state.write_dram(base, torch.frombuffer(initial, dtype=torch.uint8))
    core.ifu.reset()
    core._reset_s1()
    state = core.arch_state
    state.pc = state.npc = state.execute_pc = 0
    state.redirect_requested = state.in_delay_slot = False
    state.current_uop = None
    state.base = 0
    state.halt_reason = None
    state._csr_values[0xC03] = 0
    state.halted = False
    before_cycles = core.cycle_count
    before_port_cycles = dma.backend.port_cycles
    issued = Counter()
    beats = Counter()
    while not core.is_finished() and core.cycle_count - before_cycles < args.max_cycles:
        core.tick()
        uop = core.issued_uop
        if uop is not None:
            issued[uop.insn.exu.name, uop.insn.mnemonic] += 1
        beat = dma.last_cycle.a
        if beat is not None:
            _, address, is_store = beat
            kind = "store" if is_store else "load"
            beats[kind] += 1
            if not (readonly <= address < end):
                raise ValueError(f"DMA touched undeclared DRAM: {address:#x}")
        if args.progress_every and (core.cycle_count - before_cycles) % args.progress_every == 0:
            print(f"softmax device cycles {core.cycle_count - before_cycles}", file=sys.stderr, flush=True)
    if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
        raise RuntimeError(f"softmax program failed to halt and drain within {args.max_cycles} cycles")
    unit_busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
    device_cycles = core.cycle_count - before_cycles
    if any(value < 0 or value > device_cycles for value in unit_busy.values()):
        raise ValueError("unit busy counter exceeds device duration")
    core.stop()
    observed = bytes(core.arch_state.read_dram(base, len(initial)).numpy().tobytes())
    output_codes = np.zeros((400, 1018), dtype="<u2")
    physical_output = bytearray()
    for group in range(13):
        for col in range(32):
            address = output + group * execution["output_stride_bytes"] + col * 2048
            tile_raw = observed[address - base : address - base + 2048]
            physical_output.extend(tile_raw)
            tile = unpack_tile(tile_raw)
            row_end, col_end = min(group * 32 + 32, 400), min(col * 32 + 32, 1018)
            output_codes[group * 32 : row_end, col * 32 : col_end] = tile[: row_end - group * 32, : col_end - col * 32]
    output_raw = output_codes.tobytes()
    args.output_bin.write_bytes(output_raw)
    if args.physical_output_bin is not None:
        args.physical_output_bin.write_bytes(physical_output)
    actual = (output_codes.astype("<u4") << 16).view("<f4").reshape(1, 8, 50, 1018)
    source_probs = torch.softmax(
        torch.from_numpy(scores.copy()) + torch.from_numpy(mask.copy()), dim=-1, dtype=torch.float32
    ).numpy()
    rounded_scores = torch.from_numpy(scores.copy()).to(torch.bfloat16).float()
    rounded_probs = torch.softmax(
        rounded_scores.masked_fill(torch.from_numpy(mask.copy()) != 0, float("-inf")), dim=-1
    ).numpy()

    def error(expected: np.ndarray) -> dict:
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        return {"rms": float(np.sqrt(np.mean(delta * delta))), "max_abs": float(np.max(np.abs(delta)))}

    if not np.isfinite(actual).all():
        raise ValueError("device softmax produced nonfinite probabilities")
    receipt = {
        "schema": "merlin.atlas_pi05_expert_real_softmax_profile.v1",
        "scope": (
            "one_measured_score_input_expert_attention_softmax_device_region"
            if host["schema"] == "merlin.atlas_pi05_measured_score_softmax_prepare.v1"
            else "one_source_derived_expert_layer_0_attention_softmax_device_region"
        ),
        "score_origin": host.get("score_origin", "source_derived_unmeasured_scores"),
        "host_prepare_sha256": sha(host_raw),
        "program_sha256": sha(program),
        "compiled_manifest_sha256": sha(manifest_raw),
        "execution_plan_sha256": sha(execution_raw),
        "model_revision": identity["revision"],
        "model_source_tree": identity.get("source_tree"),
        "memory_backend": "CurveMemoryBackend",
        "memory_curve_sha256": sha(curve_path.read_bytes()),
        "numerics": "rtl",
        "score_shape": [1, 8, 50, 1018],
        "groups": 13,
        "packed_score_bytes": score_bytes,
        "packed_keep_bytes": keep_bytes,
        "input_image_sha256": sha(bytes(initial)),
        "input_image_bytes": len(initial),
        "device_model_cycles": core.cycle_count - before_cycles,
        "unit_busy_cycles": unit_busy,
        "unit_busy_fraction": {name: busy / device_cycles for name, busy in unit_busy.items()},
        "dram_port_cycles": dma.backend.port_cycles - before_port_cycles,
        "dma_load_bytes": beats["load"] * config.dma_beat_bytes,
        "dma_store_bytes": beats["store"] * config.dma_beat_bytes,
        "issued_instructions": {f"{unit}:{name}": count for (unit, name), count in sorted(issued.items())},
        "output_sha256": sha(output_raw),
        "output_bytes": len(output_raw),
        "output_physical_sha256": sha(physical_output),
        "output_physical_bytes": len(physical_output),
        "output_range": [float(actual.min()), float(actual.max())],
        "output_row_sums_range": [float(actual.sum(axis=-1).min()), float(actual.sum(axis=-1).max())],
        "error_vs_source_f32": error(source_probs),
        "error_vs_bf16_score_proxy": error(rounded_probs),
        "device_region_executed": True,
        "host_isa_executed": False,
        "composed_layer_executed": False,
        "rtl_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"cycles": receipt["device_model_cycles"], "source_rms_error": receipt["error_vs_source_f32"]["rms"]}
        )
    )


if __name__ == "__main__":
    main()
