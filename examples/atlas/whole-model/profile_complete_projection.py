#!/usr/bin/env python3
"""Measure compiled Atlas matrix panels with pinned npu_model memory and numerics.

The default uses deterministic FP8 witnesses and an independent scalar oracle.
The optional π₀.₅ real-operand mode checks one camera's checkpoint-derived
matrix body against source and format-only outputs; it is not a complete
convolution, representative calibration, or host dispatch measurement.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bf16(value: float) -> bytes:
    return struct.pack("<H", struct.unpack("<I", struct.pack("<f", value))[0] >> 16)


def panel_inputs(body, *, m_begin: int, n_begin: int, m_valid: int, n_valid: int, variant: int):
    """0x38 is E4M3 +1, 0x40 is +2, and 0xb8 is -1."""
    m, n, k = body.extents
    assert m_valid <= m and n_valid <= n and variant in (0, 1)
    active = (0, k - 1)
    a_row = bytearray(k)
    for index in active:
        a_row[index] = 0x38 if variant == 0 else 0x40
    a = bytes(a_row) * m_valid + bytes(k * (m - m_valid))
    w = bytearray(n * k)
    for col in range(n_valid):
        value = 0xB8 if (n_begin + col) % 2 else 0x38
        for index in active:
            w[col * k + index] = value
    return a, bytes(w)


def expected_panel(body, *, n_begin: int, m_valid: int, n_valid: int, variant: int) -> bytes:
    """Independent quantized scalar dot product, packed in Atlas pair halves."""
    expected = bytearray(body.buffer_bytes[2])
    n_tiles = body.counts[1]
    for row in range(m_valid):
        for col in range(n_valid):
            value = 2 * (1 + variant) * (-1 if (n_begin + col) % 2 else 1)
            tile = (row // 32) * n_tiles + col // 32
            lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
            expected[tile * 2048 + lane * 2 : tile * 2048 + lane * 2 + 2] = bf16(value)
    return bytes(expected)


def real_patch_inputs(body, *, m_begin: int, n_begin: int, m_valid: int, n_valid: int, operands: dict):
    bm, bn, k = body.extents
    patches, weights = operands["patches"], operands["weights"]
    a = patches[m_begin * k : (m_begin + m_valid) * k] + bytes((bm - m_valid) * k)
    w = weights[n_begin * k : (n_begin + n_valid) * k] + bytes((bn - n_valid) * k)
    return a, w


def real_patch_metrics(
    physical: bytes, m: int, n: int, operands: dict, valid_shape: tuple[int, int] | None = None
) -> dict:
    import numpy as np

    n_tiles = (n + 31) // 32
    raw = np.zeros((m, n), dtype=np.float32)
    for tile_m in range((m + 31) // 32):
        for tile_n in range(n_tiles):
            tile_offset = (tile_m * n_tiles + tile_n) * 2048
            half_bits = np.frombuffer(physical, dtype="<u2", count=1024, offset=tile_offset)
            tile = (half_bits.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32).astype("<u4") << 16).view("<f4")
            rows, cols = min(32, m - tile_m * 32), min(32, n - tile_n * 32)
            raw[tile_m * 32 : tile_m * 32 + rows, tile_n * 32 : tile_n * 32 + cols] = tile[:rows, :cols]
    valid_m, valid_n = valid_shape or (m, n)
    raw = raw[:valid_m, :valid_n].copy()
    manifest = operands["manifest"]
    activation_code = manifest.get("activation_e8m0_code", manifest.get("image_e8m0_code"))
    scale = 2.0 ** (activation_code + manifest["weight_e8m0_code"] - 254)
    full_m, full_n, _ = operands["manifest"]["matrix_shape"]
    bias = np.frombuffer(operands["bias"], dtype="<f4").reshape(1, full_n)[:, :valid_n]
    actual = raw * scale + bias
    if not np.isfinite(actual).all():
        raise ValueError("compiled patch output contains nonfinite values")

    def errors(reference: bytes) -> dict:
        expected = np.frombuffer(reference, dtype="<f4").reshape(full_m, full_n)[:valid_m, :valid_n]
        delta = np.abs(actual - expected)
        return {
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "rms": float(np.sqrt(np.mean(delta * delta))),
        }

    return {
        "raw_matrix_sha256": sha(raw.tobytes()),
        "scaled_biased_output_sha256": sha(actual.tobytes()),
        "scale_product": scale,
        "error_vs_source_f32": errors(operands["source"]),
        "error_vs_format_only_f32": errors(operands["format"]),
    }


def load_real_patch_operands(directory: Path, expected_shape: tuple[int, int, int]) -> dict:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != "merlin.pi05_patch_matrix_real_operands.v1" or manifest["matrix_shape"] != list(
        expected_shape
    ):
        raise ValueError("real patch operand shape or schema differs")
    payloads = {}
    for name, record in manifest["files"].items():
        payload = (directory / name).read_bytes()
        if len(payload) != record["bytes"] or sha(payload) != record["sha256"]:
            raise ValueError(f"real patch operand bytes differ: {name}")
        payloads[name] = payload
    m, n, k = expected_shape
    sizes = {"patches-e4m3.bin": m * k, "weights-e4m3.bin": n * k, "bias-f32.bin": n * 4}
    sizes.update({"source-output-f32.bin": m * n * 4, "format-output-f32.bin": m * n * 4})
    if any(len(payloads[name]) != size for name, size in sizes.items()):
        raise ValueError("real patch operand byte lengths differ")
    return {
        "manifest": manifest,
        "manifest_sha256": sha(manifest_path.read_bytes()),
        "patches": payloads["patches-e4m3.bin"],
        "weights": payloads["weights-e4m3.bin"],
        "bias": payloads["bias-f32.bin"],
        "source": payloads["source-output-f32.bin"],
        "format": payloads["format-output-f32.bin"],
    }


def load_real_projection_operands(directory: Path, expected_shape: tuple[int, int, int], *, generic=False) -> dict:
    """Load one source-backed GEMM, retaining the checkpoint projection schema."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected_schema = "merlin.atlas_real_matrix_operands.v1" if generic else "merlin.atlas_real_projection_operands.v1"
    if manifest["schema"] != expected_schema or manifest["matrix_shape"] != list(expected_shape):
        raise ValueError("real matrix operand shape or schema differs")
    payloads = {}
    for name, record in manifest["files"].items():
        payload = (directory / name).read_bytes()
        if len(payload) != record["bytes"] or sha(payload) != record["sha256"]:
            raise ValueError(f"real projection operand bytes differ: {name}")
        payloads[name] = payload
    m, n, k = expected_shape
    sizes = {
        "activation-e4m3.bin": m * k,
        "weight-e4m3.bin": n * k,
        "source-output-f32.bin": m * n * 4,
        "format-output-f32.bin": m * n * 4,
    }
    if set(payloads) != set(sizes) or any(len(payloads[name]) != size for name, size in sizes.items()):
        raise ValueError("real projection operand byte lengths differ")
    return {
        "manifest": manifest,
        "manifest_sha256": sha(manifest_path.read_bytes()),
        "patches": payloads["activation-e4m3.bin"],
        "weights": payloads["weight-e4m3.bin"],
        "bias": bytes(n * 4),
        "source": payloads["source-output-f32.bin"],
        "format": payloads["format-output-f32.bin"],
    }


def make_fixture(
    folder: Path,
    name: str,
    binary: bytes,
    packed: tuple[bytes, bytes],
    expected: bytes,
    input_addresses: list[int],
    output_address: int,
    initial: bytes,
    base: int,
) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "program.bin").write_bytes(binary)
    (folder / "expected.bin").write_bytes(expected)
    properties = [
        "schema=atlas.rtl_tile_fixture.v3",
        f"name={name}",
        f"program_sha256={sha(binary)}",
        f"output.address={output_address:#x}",
        f"output_count={len(expected) // 2048}",
        "max_cycles=1500000",
    ]
    count = 0
    staged_hashes = []
    for address, payload in zip(input_addresses, packed, strict=True):
        padded_size = (len(payload) + 2047) // 2048 * 2048
        next_boundary = min(other for other in (*input_addresses, output_address) if other > address)
        if address + padded_size > next_boundary or address + padded_size > base + len(initial):
            raise ValueError("fixture padding overlaps a declared buffer")
        staged = initial[address - base : address - base + padded_size]
        if staged[: len(payload)] != payload:
            raise ValueError("fixture input differs from staged DRAM")
        staged_hashes.append(sha(staged))
        for offset in range(0, padded_size, 2048):
            chunk = staged[offset : offset + 2048]
            (folder / f"input-{count}.bin").write_bytes(chunk)
            properties.append(f"input.{count}.address={address + offset:#x}")
            count += 1
    properties.append(f"input_count={count}")
    (folder / "manifest.properties").write_text("\n".join(properties) + "\n")
    return {
        "path": str(folder),
        "program_sha256": sha(binary),
        "input_count": count,
        "output_sha256": sha(expected),
        "input_sha256": [sha(x) for x in packed],
        "staged_input_sha256": staged_hashes,
        "input_padding": "original_guard_bytes_to_2048_boundary",
    }


def resource_bound(launches, dma, config, load_beats, store_beats, port_cycles_delta):
    from npu_model.hardware import mxu, vpu, xlu
    from npu_model.hardware.lsu import LSU_OP_LATENCIES
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.hardware.mxu import MatrixExecutionUnitSystolic
    from npu_model.hardware.vpu import VectorExecutionUnit
    from npu_model.isa_types import EXU

    def mxu_cycles(commands):
        kinds = Counter()
        for mnemonic, count in commands.items():
            kinds[MatrixExecutionUnitSystolic._kind(mnemonic)] += count
        ports = set().union(*(set(choice) for choices in mxu.PORT_CHOICES.values() for choice in choices))
        cycles = 0
        for size in range(1, len(ports) + 1):
            for group in itertools.combinations(sorted(ports), size):
                held = sum(
                    count * min(len(set(choice) & set(group)) for choice in mxu.PORT_CHOICES[kind])
                    for kind, count in kinds.items()
                )
                cycles = max(cycles, math.ceil(held * mxu.PORT_CYCLES / size))
        pushes = Counter()
        for kind, count in kinds.items():
            path = MatrixExecutionUnitSystolic._push_path(kind)
            if path is not None:
                pushes[path] += count
        return max(cycles, *(count * mxu.PORT_CYCLES for count in pushes.values()), 0)

    def vpu_cycles(commands):
        both = sum(
            vpu.issue_cycles(name) * count for name, count in commands.items() if VectorExecutionUnit._double(name)
        )
        one = {
            name: vpu.issue_cycles(name) * count
            for name, count in commands.items()
            if not VectorExecutionUnit._double(name)
        }
        paired = math.ceil(sum(one.values()) / vpu.ISSUE_SLOTS)
        serial = max(
            (sum(one[other] for other in one if VectorExecutionUnit._share_logic(name, other)) for name in one),
            default=0,
        )
        return both + max(paired, serial)

    by_unit = {}
    for (unit, mnemonic), count in launches.items():
        by_unit.setdefault(unit, Counter())[mnemonic] += count
    backend = dma.backend
    dram = port_cycles_delta
    if isinstance(backend, CurveMemoryBackend) and backend.enforce_peak:
        dram = max(0, load_beats + store_beats - 1) / backend.peak_bandwidth
    resources = {
        "DRAM": math.ceil(dram),
        "MXU0": mxu_cycles(by_unit.get(EXU.MATRIX_SYSTOLIC, Counter())),
        "MXU1": mxu_cycles(by_unit.get(EXU.MATRIX_INNER, Counter())),
        "VPU": vpu_cycles(by_unit.get(EXU.VECTOR, Counter())),
        "XLU": xlu.TRANSPOSE_CYCLES * by_unit.get(EXU.XLU, Counter()).total(),
        "S1": launches.total(),
    }
    memory = by_unit.get(EXU.LSU, Counter())
    for path in ("vload", "vstore"):
        resources[path.upper()] = LSU_OP_LATENCIES[path] * memory[path]
    return resources


def measure(args):
    sys.path.insert(0, str(args.atlas_mlir_root.resolve()))
    sys.path.insert(0, str(args.atlas_mlir_root.resolve() / "python"))
    sys.path.insert(0, str(args.merlin_root.resolve() / "src"))
    sys.path.insert(0, str(args.model_root.resolve()))
    import npu_model
    import torch
    from atlas_mlir_native.binding import check_io_memory_manifest
    from atlas_mlir_native.looped_tiling import prepare_execution_plan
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

    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    t0 = time.perf_counter()
    identity = model_source_identity(args)
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve() / "npu_model"):
        raise ValueError("imported model differs from checked source tree")
    torch.set_num_threads(1)
    compiled = args.compiled.resolve()
    manifest = json.loads((compiled / "manifest.json").read_text())
    check_io_memory_manifest(manifest)
    request = KernelRequest.from_record(json.loads((compiled / "source-request.json").read_text()))
    full, body, stream = prepare_execution_plan(request)
    if (stream is not None and stream.reduction_launches != 1) or len(request.nodes) != 3:
        raise ValueError("expected one unseeded matrix contraction with complete K per launch")
    launch_counts = (1, 1) if stream is None else stream.launch_counts
    block_tiles = body.counts[:2] if stream is None else stream.block_tiles
    execution = json.loads((compiled / "execution_plan.json").read_text())
    if execution["shape"] != list(body.extents[:2]) or execution.get("streaming") != (
        None if stream is None else stream.record()
    ):
        raise ValueError("compiled execution plan differs from recomputed panels")
    binary = (compiled / "program.bin").read_bytes()
    if sha(binary) != manifest["binary_sha256"]:
        raise ValueError("program differs from manifest")
    inventory = json.loads((args.atlas_mlir_root / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    if config.dma_memory_backend != "curve" or config.dma_memory_params != {"curves": "ee290sim_vcs_probe.json"}:
        raise ValueError("the selected default memory is not the VCS-calibrated curve")
    curve_path = args.model_root / "npu_model/configs/memory_curves/ee290sim_vcs_probe.json"
    curve = json.loads(curve_path.read_text())
    if curve["accessBytes"] != config.dma_beat_bytes:
        raise ValueError("curve beat size differs from hardware")
    logger = Logger(LoggerConfig(filename=os.devnull))
    core = Core(config, logger)
    program = InstantiableProgram(instructions)
    core.load_program(program)
    core.arch_state.vmem.fill_(0xCD)
    core.arch_state.halted = True
    dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
    if not isinstance(dma.backend, CurveMemoryBackend):
        raise ValueError("Core did not instantiate the curve backend")
    cold_setup_seconds = time.perf_counter() - t0
    m, n, k = full.extents
    real_patch = args.real_patch_operands is not None
    generic_matrix = args.real_matrix_operands is not None
    real_projection = args.real_projection_operands is not None or generic_matrix
    if sum((real_patch, args.real_projection_operands is not None, generic_matrix)) > 1:
        raise ValueError("select only one real operand mode")
    real_operands = (
        load_real_patch_operands(args.real_patch_operands, (m, n, k))
        if real_patch
        else load_real_projection_operands(
            args.real_matrix_operands if generic_matrix else args.real_projection_operands,
            (m, n, k),
            generic=generic_matrix,
        )
        if real_projection
        else None
    )
    if real_patch and (m, n, k) != (256, 1152, 588):
        raise ValueError("real patch operand mode requires pinned π₀.₅ geometry")
    projection_name = None
    if real_projection and not generic_matrix:
        projection_scope = real_operands["manifest"]["scope"]
        projection_name = projection_scope.removeprefix("pi05_expert_layer_0_").removesuffix(
            "_projection_real_checkpoint_weight_seeded_source_activation"
        )
        if projection_name not in ("q", "k", "v", "o", "gate", "up", "down"):
            raise ValueError("unsupported real projection operand scope")
    first_panel = args.real_patch_first_panel or args.real_projection_first_panel
    output_dir = (
        args.real_patch_output_dir
        if real_patch
        else args.real_matrix_output_dir
        if generic_matrix
        else args.real_projection_output_dir
    )
    if real_operands:
        if output_dir is None:
            raise ValueError("real output directory is required for independent verification")
        output_dir.mkdir(parents=True, exist_ok=False)
    bm, bn, _ = body.extents
    output_address = execution["output_addresses"][0]
    input_addresses = execution["input_addresses"]
    base = min(*input_addresses, output_address) - 64
    end = (
        max(
            output_address + body.buffer_bytes[2],
            *(address + size for address, size in zip(input_addresses, body.buffer_bytes[:2], strict=True)),
        )
        + 64
    )
    guard = bytes((index * 13 + 71) % 256 for index in range(end - base))
    receipt = {
        "schema": (
            "atlas.real_patch_matrix_body_profile.v1"
            if real_patch
            else "atlas.real_source_matrix_profile.v1"
            if generic_matrix
            else "atlas.real_checkpoint_projection_profile.v1"
            if real_projection
            else "atlas.complete_projection_profile.v1"
        ),
        "scope": (
            "one_real_camera_first_matrix_panel"
            if real_patch and first_panel
            else "one_real_camera_flattened_matrix_body"
            if real_patch
            else "one_real_source_matrix_complete_shape"
            if generic_matrix
            else "one_real_checkpoint_projection_first_panel"
            if first_panel
            else "one_real_checkpoint_projection_complete_shape"
            if real_projection
            else "complete_source_shape"
        ),
        "operand_kind": (
            "one_public_camera_and_pinned_pi05_checkpoint_e4m3; not representative calibration"
            if real_patch
            else real_operands["manifest"]["operand_kind"]
            if generic_matrix
            else (
                f"public_pi05_checkpoint_{projection_name}_weight_and_seeded_source_activation_e4m3; "
                "not representative calibration"
            )
            if real_projection
            else "deterministic_synthetic_admitted_e4m3; not model accuracy"
        ),
        "numerical_policy": body.qualified_policy,
        "source_shape": [m, n, k],
        "operand_shapes": [[m, k], [n, k]],
        "operand_scales": (
            [
                2.0
                ** (
                    real_operands["manifest"].get(
                        "activation_e8m0_code", real_operands["manifest"].get("image_e8m0_code")
                    )
                    - 127
                ),
                2.0 ** (real_operands["manifest"]["weight_e8m0_code"] - 127),
            ]
            if real_operands
            else [1.0, 1.0]
        ),
        "scale_contract": (
            "E8M0 scales pinned in operand manifest; raw E4M3 input bits, offline output rescale and source bias"
            if real_patch
            else real_operands["manifest"]["scale_contract"]
            if generic_matrix
            else "E8M0 scales pinned in operand manifest; raw E4M3 input bits, offline output rescale, zero bias"
            if real_projection
            else "raw E4M3 input bits; no dynamic scale operands"
        ),
        "real_operand_manifest_sha256": real_operands["manifest_sha256"] if real_operands else None,
        "body_shape": list(body.extents),
        "launch_counts": list(launch_counts),
        "measured_launch_counts": [1, 1] if first_panel else list(launch_counts),
        "launch_order": ["m", "n"],
        "persistent_core": True,
        "launch_restart": "IFU/S1/PC/dmaBaseReg only; preserve DMA backend, registers, VMEM, DRAM and CSR",
        "program_sha256": sha(binary),
        "execution_plan_sha256": sha((compiled / "execution_plan.json").read_bytes()),
        "model_revision": identity["revision"],
        "model_source_tree": identity.get("source_tree"),
        "memory_contract": {
            "backend": "CurveMemoryBackend",
            "curve": curve_path.name,
            "curve_sha256": sha(curve_path.read_bytes()),
            "curve_source": curve.get("source"),
            "curve_latency_mode": curve.get("latencyMode"),
            "numerics": "rtl",
            "dram_base": config.arch_state_config.dram_base,
            "dram_size": config.arch_state_config.dram_size,
            "vmem_size": config.arch_state_config.vmem_size,
            "dma_beat_bytes": config.dma_beat_bytes,
            "dma_channels": config.dma_num_channels,
            "dma_max_in_flight": config.dma_max_in_flight,
            "dma_max_transfer_bytes": config.dma_max_transfer_bytes,
        },
        "cold_setup_seconds": cold_setup_seconds,
        "warmup_complete_shapes": args.warmup,
        "samples": [],
        "rtl_fixture": None,
        "rtl_status": "unverified",
    }
    try:
        for iteration in range(args.warmup + args.repetitions):
            variant = 0 if real_operands else iteration % 2
            full_output = bytearray(full.buffer_bytes[2])
            full_expected = bytearray(full.buffer_bytes[2])
            seen_tiles = set()
            sample = {
                "variant": variant,
                "launches": [],
                "device_cycles": 0,
                "dma_load_bytes": 0,
                "dma_store_bytes": 0,
                "resource_bound_cycles": 0,
                "resource_charges": Counter(),
                "dma_bytes_by_operand": Counter(),
                "unit_busy_cycles": Counter(),
            }
            t_run = time.perf_counter()
            for mi in range(1 if first_panel else launch_counts[0]):
                for ni in range(1 if first_panel else launch_counts[1]):
                    m_begin, n_begin = mi * bm, ni * bn
                    m_valid, n_valid = min(bm, m - m_begin), min(bn, n - n_begin)
                    if real_operands:
                        a, w = real_patch_inputs(
                            body,
                            m_begin=m_begin,
                            n_begin=n_begin,
                            m_valid=m_valid,
                            n_valid=n_valid,
                            operands=real_operands,
                        )
                    else:
                        a, w = panel_inputs(
                            body, m_begin=m_begin, n_begin=n_begin, m_valid=m_valid, n_valid=n_valid, variant=variant
                        )
                    packed = materialize_looped_mnk_inputs(
                        body, {body.source.nodes[0].id: a, body.source.nodes[1].id: w}
                    )
                    expected = (
                        bytes(body.buffer_bytes[2])
                        if real_operands
                        else expected_panel(body, n_begin=n_begin, m_valid=m_valid, n_valid=n_valid, variant=variant)
                    )
                    initial = bytearray(guard)
                    for address, data in zip(input_addresses, packed, strict=True):
                        initial[address - base : address - base + len(data)] = data
                    core.arch_state.write_dram(base, torch.frombuffer(initial, dtype=torch.uint8))
                    state = core.arch_state
                    if not state.halted or any(unit.has_in_flight for unit in core.exus):
                        raise RuntimeError("previous launch did not halt and drain")
                    # Match ScalarCore hostStart: retain architectural and DMA
                    # state across launches, resetting only fetch/control.
                    core.ifu.reset()
                    core._reset_s1()
                    state.pc = state.npc = state.execute_pc = 0
                    state.redirect_requested = state.in_delay_slot = False
                    state.current_uop = None
                    state.base = 0
                    state.halt_reason = None
                    state._csr_values[0xC03] = 0
                    state.halted = False
                    before_cycles = core.cycle_count
                    before_port_cycles = dma.backend.port_cycles
                    before_unit_busy = {
                        type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")
                    }
                    launches = Counter()
                    beats = Counter()
                    by_operand = Counter()
                    while not core.is_finished() and core.cycle_count - before_cycles < args.max_cycles_per_launch:
                        core.tick()
                        uop = core.issued_uop
                        if uop is not None:
                            launches[uop.insn.exu, uop.insn.mnemonic] += 1
                        beat = dma.last_cycle.a
                        if beat is not None:
                            _, address, is_store = beat
                            kind = "store" if is_store else "load"
                            beats[kind] += 1
                            if is_store and output_address <= address < output_address + len(expected):
                                by_operand["output_store"] += config.dma_beat_bytes
                            elif not is_store and input_addresses[0] <= address < input_addresses[0] + len(packed[0]):
                                by_operand["activation_load"] += config.dma_beat_bytes
                            elif not is_store and input_addresses[1] <= address < input_addresses[1] + len(packed[1]):
                                by_operand["weight_load"] += config.dma_beat_bytes
                            else:
                                raise ValueError(f"DMA touched an undeclared address: {address:#x}")
                    if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                        raise RuntimeError(f"launch {(mi, ni)} did not finish and drain")
                    core.stop()
                    observed = bytes(core.arch_state.read_dram(base, len(initial)).numpy().tobytes())
                    output_start = output_address - base
                    output_end = output_start + len(expected)
                    if real_operands:
                        observed_guard = observed[:output_start] + observed[output_end:]
                        initial_guard = initial[:output_start] + initial[output_end:]
                        matched = observed_guard == initial_guard
                    else:
                        initial[output_start:output_end] = expected
                        matched = observed == initial
                    if not matched:
                        first = next(
                            index
                            for index, (left, right) in enumerate(
                                zip(
                                    observed_guard if real_operands else observed,
                                    initial_guard if real_operands else initial,
                                    strict=True,
                                )
                            )
                            if left != right
                        )
                        raise ValueError(f"launch {(mi, ni)} output or guard differs at {base + first:#x}")
                    output = observed[output_address - base : output_address - base + len(expected)]
                    if iteration == 0 and mi == 0 and ni == 0 and (not real_operands or args.real_rtl_fixture):
                        receipt["rtl_fixture"] = make_fixture(
                            args.out.parent / (args.out.stem + "-rtl-fixture"),
                            args.fixture_name,
                            binary,
                            packed,
                            output if real_operands else expected,
                            input_addresses,
                            output_address,
                            bytes(initial),
                            base,
                        )
                    for local_m in range(body.counts[0]):
                        for local_n in range(body.counts[1]):
                            global_m = mi * block_tiles[0] + local_m
                            global_n = ni * block_tiles[1] + local_n
                            if global_m >= full.counts[0] or global_n >= full.counts[1]:
                                continue
                            key = (global_m, global_n)
                            if key in seen_tiles:
                                raise ValueError("output tile was written twice")
                            seen_tiles.add(key)
                            source = (local_m * body.counts[1] + local_n) * 2048
                            dest = (global_m * full.counts[1] + global_n) * 2048
                            full_output[dest : dest + 2048] = output[source : source + 2048]
                            if not real_operands:
                                full_expected[dest : dest + 2048] = expected[source : source + 2048]
                    launch_cycles = core.cycle_count - before_cycles
                    unit_busy = {
                        type(unit).__name__: unit.busy_cycles - before_unit_busy[type(unit).__name__]
                        for unit in core.exus
                        if hasattr(unit, "busy_cycles")
                    }
                    if any(value < 0 or value > launch_cycles for value in unit_busy.values()):
                        raise ValueError("unit busy counter exceeds launch duration")
                    charges = resource_bound(
                        launches,
                        dma,
                        config,
                        beats["load"],
                        beats["store"],
                        dma.backend.port_cycles - before_port_cycles,
                    )
                    bound = max(charges.values())
                    sample["device_cycles"] += launch_cycles
                    sample["dma_load_bytes"] += beats["load"] * config.dma_beat_bytes
                    sample["dma_store_bytes"] += beats["store"] * config.dma_beat_bytes
                    sample["resource_bound_cycles"] += bound
                    sample["resource_charges"].update(charges)
                    sample["dma_bytes_by_operand"].update(by_operand)
                    sample["unit_busy_cycles"].update(unit_busy)
                    sample["launches"].append(
                        {
                            "m_panel": mi,
                            "n_panel": ni,
                            "valid_shape": [m_valid, n_valid, k],
                            "device_cycles": launch_cycles,
                            "dma_load_bytes": beats["load"] * config.dma_beat_bytes,
                            "dma_store_bytes": beats["store"] * config.dma_beat_bytes,
                            "resource_bound_cycles": bound,
                            "bottleneck": max(charges, key=charges.get),
                            "unit_busy_cycles": unit_busy,
                        }
                    )
                    if args.progress_every and len(sample["launches"]) % args.progress_every == 0:
                        print(
                            f"{args.fixture_name}: execution {iteration + 1}/{args.warmup + args.repetitions}, "
                            f"launch {len(sample['launches'])}/"
                            f"{1 if first_panel else math.prod(launch_counts)}",
                            flush=True,
                        )
            expected_tiles = body.counts[0] * body.counts[1] if first_panel else full.counts[0] * full.counts[1]
            if len(seen_tiles) != expected_tiles or (not real_operands and full_output != full_expected):
                raise ValueError("assembled full output differs from the independent reference")
            sample["profile_wall_seconds_including_staging_and_checks"] = time.perf_counter() - t_run
            result_bytes = output if first_panel else bytes(full_output)
            sample["output_sha256"] = sha(result_bytes)
            if real_operands:
                valid = (min(bm, m), min(bn, n)) if first_panel else None
                comparison = real_patch_metrics(
                    result_bytes, bm if valid else m, bn if valid else n, real_operands, valid
                )
                if real_projection:
                    comparison["scaled_output_sha256"] = comparison.pop("scaled_biased_output_sha256")
                    comparison["bias_applied"] = False
                sample["numerical_comparison"] = comparison
                if iteration >= args.warmup:
                    output_name = f"sample-{iteration - args.warmup:02d}.bin"
                    (output_dir / output_name).write_bytes(result_bytes)
                    sample["output_file"] = output_name
            sample["resource_charges"] = dict(sample["resource_charges"])
            sample["dma_bytes_by_operand"] = dict(sample["dma_bytes_by_operand"])
            sample["unit_busy_cycles"] = dict(sample["unit_busy_cycles"])
            cycles = sample["device_cycles"]
            sample["unit_busy_fraction"] = {name: busy / cycles for name, busy in sample["unit_busy_cycles"].items()}
            sample["useful_flops"] = 2 * (min(bm, m) * min(bn, n) if first_panel else m * n) * k
            sample["useful_flops_per_cycle"] = sample["useful_flops"] / cycles
            sample["mxu0_peak_flops_per_cycle"] = 2048
            sample["mxu0_peak_fraction"] = sample["useful_flops_per_cycle"] / 2048
            sample["dma_bytes_per_cycle"] = (sample["dma_load_bytes"] + sample["dma_store_bytes"]) / cycles
            sample["resource_bound_utilization"] = sample["resource_bound_cycles"] / cycles
            if iteration >= args.warmup:
                receipt["samples"].append(sample)
                args.out.write_text(json.dumps(receipt, indent=2) + "\n")
        if model_source_identity(args) != identity:
            raise ValueError("model source changed during profiling")
        cycle_values = [row["device_cycles"] for row in receipt["samples"]]
        spread = (max(cycle_values) - min(cycle_values)) / min(cycle_values)
        receipt["repeatability"] = {
            "cycle_spread": max(cycle_values) - min(cycle_values),
            "relative_spread": spread,
            "criterion": "relative spread <= 1e-5 across complete-shape samples",
            "passed": spread <= 1e-5,
        }
        if real_operands and len({sample["output_sha256"] for sample in receipt["samples"]}) != 1:
            raise ValueError("real operand output differs across repeated samples")
        receipt["correctness"] = (
            "first panel and surrounding memory guarded; real output compared to source and format-only"
            if first_panel
            else "all panels and surrounding memory guarded; real output compared to source and format-only"
            if real_operands
            else "all panels, complete output, inputs, and surrounding memory exact"
        )
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    finally:
        core.close()
        logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture-name", required=True)
    parser.add_argument("--atlas-mlir-root", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=0, help="checked complete-shape runs before retained samples")
    parser.add_argument("--max-cycles-per-launch", type=int, default=1500000)
    parser.add_argument("--io-memory-bytes", type=int, help="same selected device I/O window used at compilation")
    parser.add_argument("--progress-every", type=int, default=8)
    parser.add_argument("--real-patch-operands", type=Path, help="one pinned public camera and checkpoint operand set")
    parser.add_argument("--real-projection-operands", type=Path, help="checkpoint-weight GEMM operand set")
    parser.add_argument("--real-matrix-operands", type=Path, help="source-backed generic GEMM operand set")
    parser.add_argument(
        "--real-patch-first-panel", action="store_true", help="measure one panel of real dense operands"
    )
    parser.add_argument("--real-patch-output-dir", type=Path, help="raw measured outputs for independent verification")
    parser.add_argument("--real-projection-first-panel", action="store_true", help="measure one projection panel")
    parser.add_argument("--real-projection-output-dir", type=Path, help="raw measured projection outputs")
    parser.add_argument("--real-matrix-output-dir", type=Path, help="raw measured generic GEMM outputs")
    parser.add_argument("--real-rtl-fixture", action="store_true", help="retain one real first-panel RTL fixture")
    args = parser.parse_args()
    if args.real_patch_first_panel and not args.real_patch_operands:
        parser.error("first-panel mode requires real patch operands")
    if args.real_projection_first_panel and not args.real_projection_operands:
        parser.error("projection first-panel mode requires real projection operands")
    if (
        sum(
            path is not None
            for path in (args.real_patch_operands, args.real_projection_operands, args.real_matrix_operands)
        )
        > 1
    ):
        parser.error("select only one real operand mode")
    if args.real_matrix_operands is not None and args.real_matrix_output_dir is None:
        parser.error("real matrix operands require an output directory")
    if args.real_rtl_fixture and not (
        (args.real_patch_operands and args.real_patch_first_panel)
        or (args.real_projection_operands and args.real_projection_first_panel)
    ):
        parser.error("real RTL fixture requires real first-panel mode")
    if args.repetitions < 2 or args.warmup < 0 or args.out.exists() or not args.out.parent.is_dir():
        parser.error("at least two repetitions and a fresh output path are required")
    sys.path.insert(0, str(args.merlin_root.resolve() / "src"))
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

    with codegen_options(CodegenOptions(io_memory_bytes=args.io_memory_bytes)):
        result = measure(args)
    print(
        json.dumps(
            {
                "source_shape": result["source_shape"],
                "device_cycles": [row["device_cycles"] for row in result["samples"]],
                "correctness": result["correctness"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
