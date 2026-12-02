#!/usr/bin/env python3
"""Run a generated full-shape binary BF16 pointwise region on pinned npu_model.

The generated C source encodes and packs both f32 inputs. This diagnostic
accepts source values from files; it is not a host ISA or complete-model run.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_c_helpers(source: Path, region: str, parent: Path):
    temporary = tempfile.TemporaryDirectory(prefix="pointwise-host-", dir=parent)
    harness = Path(temporary.name) / "pointwise_host.c"
    library = Path(temporary.name) / "pointwise_host.so"
    wrappers = [f'#include "{source.resolve()}"']
    for operand in range(2):
        wrappers.append(
            f'__attribute__((visibility("default"))) int host_encode_{operand}'
            f"(const float *in,uint8_t *out) {{return {region}_encode_{operand}(in,out);}}"
        )
        wrappers.append(
            f'__attribute__((visibility("default"))) void host_pack_{operand}'
            f"(uint8_t *out,const uint8_t *in) {{{region}_pack_{operand}(out,in);}}"
        )
    wrappers.extend(
        (
            f'__attribute__((visibility("default"))) void host_pair'
            f"(uint8_t *out,const uint8_t *in,int pack) {{{region}_pair(out,in,pack);}}",
        )
    )
    harness.write_text("\n".join(wrappers) + "\n")
    try:
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-fPIC",
                "-shared",
                "-fvisibility=hidden",
                "-ffunction-sections",
                "-fdata-sections",
                "-Wl,--gc-sections",
                "-I",
                str(source.parent),
                str(harness),
                "-o",
                str(library),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        c = ctypes.CDLL(str(library))
    except Exception:
        temporary.cleanup()
        raise
    for name in ("host_encode_0", "host_encode_1"):
        function = getattr(c, name)
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        function.restype = ctypes.c_int
    for name in ("host_pack_0", "host_pack_1"):
        function = getattr(c, name)
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        function.restype = None
    c.host_pair.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    c.host_pair.restype = None
    return temporary, c


def reference_product(encoded: list[np.ndarray]) -> bytes:
    left = torch.from_numpy(encoded[0].view("<u2").copy()).view(torch.bfloat16)
    right = torch.from_numpy(encoded[1].view("<u2").copy()).view(torch.bfloat16)
    torch.set_num_threads(1)
    return (left * right).contiguous().view(torch.int16).numpy().view("<u2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--generated-c", type=Path, required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--input0-f32", type=Path, required=True)
    parser.add_argument("--input1-f32", type=Path, required=True)
    parser.add_argument("--atlas-mlir-root", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=50000000)
    parser.add_argument("--progress-every", type=int, default=1000000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.output_dir.exists() or args.repetitions < 1:
        parser.error("fresh output paths and at least one repetition required")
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
        raise ValueError("loaded model source differs")
    identity = model_source_identity(args)
    if identity["revision"] != args.model_revision:
        raise ValueError("npu_model revision differs")
    manifest_raw = (args.compiled / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    with codegen_options(CodegenOptions(io_memory_bytes=manifest["io_memory_bytes"])):
        check_io_memory_manifest(manifest)
    execution_raw = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_raw)
    program = (args.compiled / "program.bin").read_bytes()
    if (
        manifest["schema"] != "atlas.native_pointwise_compilation.v1"
        or manifest["binary_sha256"] != digest(program)
        or manifest["execution_plan_sha256"] != digest(execution_raw)
        or execution["schema"] != "atlas.pointwise_execution_plan.v1"
        or execution["tiling"]["tile_shape"] != [32, 32]
        or execution["tiling"]["element_bytes"] != 2
        or execution["input_buffer_bytes"] != [execution["tiling"]["packed_bytes"]] * 2
        or execution["output_bytes"] != execution["tiling"]["packed_bytes"]
    ):
        raise ValueError("compiled full-shape binary pointwise region differs")
    rows, cols = execution["shape"]
    count = rows * cols
    inputs = [np.fromfile(path, dtype="<f4") for path in (args.input0_f32, args.input1_f32)]
    if any(len(item) != count or not np.isfinite(item).all() for item in inputs):
        raise ValueError("pointwise f32 input count or finite domain differs")
    temporary, c = load_c_helpers(args.generated_c, args.region, args.out.parent)
    try:
        encoded = [np.empty(count * 2, dtype=np.uint8) for _ in range(2)]
        packed = [np.empty(execution["tiling"]["packed_bytes"], dtype=np.uint8) for _ in range(2)]
        physical = [np.empty_like(packed[0]) for _ in range(2)]
        for index in range(2):
            status = getattr(c, f"host_encode_{index}")(inputs[index].ctypes.data, encoded[index].ctypes.data)
            if status:
                raise ValueError(f"generated C input {index} rejected f32 values: {status}")
            getattr(c, f"host_pack_{index}")(packed[index].ctypes.data, encoded[index].ctypes.data)
            for offset in range(0, len(packed[index]), 2048):
                c.host_pair(physical[index].ctypes.data + offset, packed[index].ctypes.data + offset, 1)
        expected = reference_product(encoded)
    finally:
        temporary.cleanup()
    curve_path = args.model_root / "npu_model/configs/memory_curves/ee290sim_vcs_probe.json"
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    if (
        config.dma_memory_backend != "curve"
        or config.dma_memory_params != {"curves": "ee290sim_vcs_probe.json"}
        or digest(curve_path.read_bytes()) != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
    ):
        raise ValueError("calibrated model memory differs")
    inventory = json.loads((args.atlas_mlir_root / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, program)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    addresses = execution["input_addresses"]
    output_address = execution["output_addresses"][0]
    base = min(*addresses, output_address) - 64
    end = (
        max(
            output_address + execution["output_bytes"],
            *(address + size for address, size in zip(addresses, execution["input_buffer_bytes"], strict=True)),
        )
        + 64
    )
    initial = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    for address, image in zip(addresses, physical, strict=True):
        initial[address - base : address - base + len(image)] = image.tobytes()
    args.output_dir.mkdir(parents=True)
    samples = []
    for repetition in range(args.repetitions):
        logger = Logger(LoggerConfig(filename=os.devnull))
        core = Core(config, logger)
        try:
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.vmem.fill_(0xCD)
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
            dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
            if not isinstance(dma.backend, CurveMemoryBackend):
                raise ValueError("model did not instantiate calibrated memory")
            before_cycles = core.cycle_count
            before_port_cycles = dma.backend.port_cycles
            beats = Counter()
            issued = Counter()
            while not core.is_finished() and core.cycle_count - before_cycles < args.max_cycles:
                core.tick()
                uop = core.issued_uop
                if uop is not None:
                    issued[uop.insn.exu.name, uop.insn.mnemonic] += 1
                beat = dma.last_cycle.a
                if beat is not None:
                    _, address, is_store = beat
                    if not (base <= address < end):
                        raise ValueError(f"pointwise DMA left declared I/O window: {address:#x}")
                    beats["store" if is_store else "load"] += 1
                if args.progress_every and (core.cycle_count - before_cycles) % args.progress_every == 0:
                    print(f"pointwise repetition {repetition} cycles {core.cycle_count - before_cycles}", flush=True)
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("pointwise program did not halt and drain")
            core.stop()
            observed = bytes(core.arch_state.read_dram(base, len(initial)).numpy().tobytes())
            start, stop = output_address - base, output_address - base + execution["output_bytes"]
            if observed[:start] != initial[:start] or observed[stop:] != initial[stop:]:
                raise ValueError("pointwise output touched input or guard bytes")
            physical_output = observed[start:stop]
            row_major_tiles = np.empty(len(physical_output), dtype=np.uint8)
            for offset in range(0, len(physical_output), 2048):
                tile = np.frombuffer(physical_output, dtype="<u2", count=1024, offset=offset)
                row_major_tile = tile.reshape(2, 32, 16).transpose(1, 0, 2).copy()
                row_major_tiles[offset : offset + 2048] = row_major_tile.view(np.uint8).reshape(2048)
            logical = np.empty(count * 2, dtype=np.uint8)
            # The generated assembly mapping is checked against a separate
            # NumPy extraction of every valid tile lane below.
            tiles_n = (cols + 31) // 32
            logical_bits = np.empty((rows, cols), dtype="<u2")
            for mr in range((rows + 31) // 32):
                for nc in range(tiles_n):
                    offset = (mr * tiles_n + nc) * 2048
                    tile = row_major_tiles[offset : offset + 2048].view("<u2").reshape(32, 32)
                    valid_r, valid_c = min(32, rows - mr * 32), min(32, cols - nc * 32)
                    logical_bits[mr * 32 : mr * 32 + valid_r, nc * 32 : nc * 32 + valid_c] = tile[:valid_r, :valid_c]
            logical[:] = np.frombuffer(logical_bits.tobytes(), dtype=np.uint8)
            if logical.tobytes() != expected:
                mismatches = np.flatnonzero(
                    np.frombuffer(logical.tobytes(), dtype="<u2") != np.frombuffer(expected, dtype="<u2")
                )
                raise ValueError(f"pointwise model differs from BF16 reference at {int(mismatches[0])}")
            output_name = f"sample-{repetition:02d}.bin"
            (args.output_dir / output_name).write_bytes(logical.tobytes())
            samples.append(
                {
                    "device_model_cycles": core.cycle_count - before_cycles,
                    "dram_port_cycles": dma.backend.port_cycles - before_port_cycles,
                    "dma_load_bytes": beats["load"] * config.dma_beat_bytes,
                    "dma_store_bytes": beats["store"] * config.dma_beat_bytes,
                    "issued_instructions": {f"{unit}:{name}": value for (unit, name), value in sorted(issued.items())},
                    "output_sha256": digest(logical.tobytes()),
                    "physical_output_sha256": digest(physical_output),
                    "output_file": output_name,
                }
            )
        finally:
            core.close()
            logger.close()
    if len({sample["output_sha256"] for sample in samples}) != 1:
        raise ValueError("pointwise output differs between repetitions")
    receipt = {
        "schema": "atlas.real_pointwise_application_region_profile.v1",
        "scope": "one_compiled_full_shape_pointwise_region_only",
        "region": args.region,
        "shape": [rows, cols],
        "input0_sha256": digest(args.input0_f32.read_bytes()),
        "input1_sha256": digest(args.input1_f32.read_bytes()),
        "generated_c_sha256": digest(args.generated_c.read_bytes()),
        "program_sha256": digest(program),
        "compiled_manifest_sha256": digest(manifest_raw),
        "execution_plan_sha256": digest(execution_raw),
        "model_revision": identity["revision"],
        "model_source_tree": identity.get("source_tree"),
        "memory_backend": "CurveMemoryBackend",
        "memory_curve_sha256": digest(curve_path.read_bytes()),
        "numerics": "rtl",
        "io_memory_bytes": manifest["io_memory_bytes"],
        "host_c_encoded_and_packed": True,
        "full_output_matches_independent_bf16_multiply": True,
        "samples": samples,
        "host_isa_executed": False,
        "composed_layer_executed": False,
        "rtl_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "cycles": [sample["device_model_cycles"] for sample in samples],
                "output_sha256": samples[0]["output_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
