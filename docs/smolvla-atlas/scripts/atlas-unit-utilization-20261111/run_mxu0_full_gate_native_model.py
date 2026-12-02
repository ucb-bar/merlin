"""Task-local exact replay of generic semantic MXU0 loop variants.

The source-derived cap240 fixture is an alternate quantization policy, not the
302-site pinned TorchAO chain. It is fixed across both compiler variants.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.configs.rtl_math import fma_bits
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.software.program import InstantiableProgram

ROOT = Path(__file__).resolve().parent.parent
ATLAS = ROOT / "atlas-mlir"
MERLIN = ROOT / "merlin"
sys.path.insert(0, str(ATLAS))
sys.path.insert(0, str(ATLAS / "python"))
sys.path.insert(0, str(MERLIN / "src"))
sys.path.insert(0, str(ATLAS / "test"))

from atlas_mlir_native.layout import pack_bf16_pair_halves  # noqa: E402
from atlas_mlir_native.looped_tiling import prepare_plan  # noqa: E402
from test_looped_mnk import source_request  # noqa: E402
from tools.check_program_decode import decode_binary  # noqa: E402
from tools.model_instructions import model_instruction  # noqa: E402

from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs  # noqa: E402


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def source_arrays() -> tuple[np.ndarray, np.ndarray, dict]:
    fixture = MERLIN / "examples/atlas/whole-model/fixtures/gate_full_m50n2048"
    arrays = np.load(fixture / "tile.npz")
    receipt = json.loads((fixture / "receipt.json").read_text())
    tiled_a = arrays["activation_fp8"]
    tiled_w = arrays["weight_fp8"]
    assert tiled_a.shape == (2, 23, 32, 32)
    assert tiled_w.shape == (64, 23, 32, 32)
    assert np.all(tiled_a[:, -1, :, 16:] == 0)
    assert np.all(tiled_w[:, -1, :, 16:] == 0)
    a = tiled_a.transpose(0, 2, 1, 3).reshape(64, 736)[:50, :720].copy()
    w = tiled_w.transpose(0, 2, 1, 3).reshape(2048, 736)[:, :720].copy()
    for name, values in (("activation", a), ("weight", w)):
        code = values & 127
        if np.any((code != 0) & ((code < 8) | (code > 119))):
            raise ValueError(f"{name} exceeds the raw native cap240 domain")
    return a, w, receipt


def oracle_bytes(a_packed: bytes, w_packed: bytes) -> bytes:
    library_path = ROOT / ".tmp/libordered-fma-native-gate.so"
    if not library_path.is_file():
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(MERLIN / "examples/atlas/whole-model/ordered_fma_oracle.cpp"),
                "-o",
                str(library_path),
            ],
            check=True,
        )
    library = ctypes.CDLL(str(library_path))
    library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
    library.atlas_ordered_fma.restype = ctypes.c_uint16
    rng = np.random.default_rng(20261111)
    source_codes = np.frombuffer(a_packed + w_packed, dtype=np.uint8)
    for _ in range(2000):
        x, y = (int(v) for v in rng.choice(source_codes, 2))
        z = int(rng.integers(0, 65536))
        if library.atlas_ordered_fma(x, y, z) != fma_bits(x, y, z):
            raise ValueError("independent C++ ordered FMA disagrees with model reference")
    library.atlas_ordered_dot.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
    ]
    a = np.frombuffer(a_packed, dtype=np.uint8).reshape(2, 23, 32, 32)
    w = np.frombuffer(w_packed, dtype=np.uint8).reshape(64, 23, 32, 32)
    result = bytearray()
    for mt in range(2):
        for nt in range(64):
            a_tile = np.ascontiguousarray(a[mt])
            w_tile = np.ascontiguousarray(w[nt])
            raw = np.zeros((32, 32), dtype=np.uint16)
            library.atlas_ordered_dot(
                a_tile.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w_tile.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                23,
                raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            result += pack_bf16_pair_halves(raw.astype("<u2", copy=False).tobytes())
    assert len(result) == 2 * 64 * 2048
    return bytes(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("ordered", "resident-a"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-cycles", type=int, default=30000000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    a, w, source = source_arrays()
    plan = prepare_plan(source_request(50, 2048, 720))
    a_packed, w_packed = materialize_looped_mnk_inputs(plan, {"a": a.tobytes(), "w": w.tobytes()})
    assert len(a_packed) == plan.buffer_bytes[0]
    assert len(w_packed) == plan.buffer_bytes[1]
    expected = oracle_bytes(a_packed, w_packed)
    (ROOT / ".tmp/mxu0-full-gate-oracle-physical.bin").write_bytes(expected)
    compiled = ROOT / ".tmp" / f"mxu0-gate-full-{args.policy}-optimized"
    execution = json.loads((compiled / "execution_plan.json").read_text())
    assert execution["codegen"]["operand_reuse"] == args.policy
    assert execution["input_buffer_bytes"] == [len(a_packed), len(w_packed)]
    assert execution["output_bytes"] == len(expected)
    addresses = execution["input_addresses"]
    output_address = execution["output_addresses"][0]
    base = min(addresses) - 64
    end = output_address + len(expected) + 64
    initial = np.full(end - base, 0xA5, dtype=np.uint8)
    for address, raw in zip(addresses, (a_packed, w_packed), strict=True):
        initial[address - base : address - base + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    binary = (compiled / "program.bin").read_bytes()
    inventory = json.loads((ATLAS / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    program = InstantiableProgram([model_instruction(row, inventory, isa) for row in decoded["instructions"]])
    program.dram_base = base
    program.memory_regions = [(0, torch.from_numpy(initial))]
    config = DefaultHardwareConfig()
    config.arch_state_config = replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=args.seed, vmem_size=1048576
    )
    t0 = time.monotonic()
    simulation = Simulation(config, LoggerConfig(filename="/dev/null"), program, verbose=False)
    state = simulation.core.arch_state
    try:
        state.vmem.fill_(0xCD)
        simulation.run(max_cycles=args.max_cycles)
        stats = simulation.get_stats()
        actual = bytes(state.read_dram(output_address, len(expected)).tolist())
        preserved = all(
            bytes(state.read_dram(address, len(raw)).tolist()) == raw
            for address, raw in zip(addresses, (a_packed, w_packed), strict=True)
        )
        correct = actual == expected
        result = {
            "schema": "atlas.mxu0_full_gate_native_resident_model.v1",
            "source_quantization_scope": "source-derived cap240 policy ablation, same pretrained SmolVLA expert gate but not pinned 302-site codes",
            "shape": [50, 2048, 720],
            "source_fixture_sha256": source["fixture_sha256"],
            "source_scale_codes": [source["activation_e8m0_code"], source["weight_e8m0_code"]],
            "activation_fp8_sha256": digest(a.tobytes()),
            "weight_fp8_sha256": digest(w.tobytes()),
            "packed_activation_sha256": digest(a_packed),
            "packed_weight_sha256": digest(w_packed),
            "independent_oracle_source_sha256": digest(
                (MERLIN / "examples/atlas/whole-model/ordered_fma_oracle.cpp").read_bytes()
            ),
            "oracle_output_physical_sha256": digest(expected),
            "compiler_pipeline": "registered --atlas-compile",
            "compiler_operand_reuse": args.policy,
            "compiler_program_sha256": digest(binary),
            "compiler_program_bytes": len(binary),
            "model_revision": "74982e7c68bd28ba6505b4df37290f198102ccce",
            "seed": args.seed,
            "vmem_bytes": 1048576,
            "model_numerics": "rtl",
            "halted": bool(state.halted),
            "runtime_errors": str(stats.runtime_errors),
            "cycles": int(stats.cycles),
            "retired_instructions": int(stats.total_instructions),
            "model_exu_stats": {name: asdict(row) for name, row in stats.exu_stats.items()},
            "input_preserved": preserved,
            "full_physical_output_exact": correct,
            "output_physical_sha256": digest(actual),
            "source_valid_macs": 50 * 2048 * 720,
            "source_useful_nominal_mxu0_fraction": (50 * 2048 * 720) / (1024 * stats.cycles),
            "wall_seconds": round(time.monotonic() - t0, 3),
            "dram_timing_calibrated_to_firesim": False,
        }
        path = ROOT / ".tmp" / f"mxu0-gate-full-{args.policy}-model{args.seed}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "compiler_operand_reuse",
                        "seed",
                        "halted",
                        "runtime_errors",
                        "cycles",
                        "retired_instructions",
                        "input_preserved",
                        "full_physical_output_exact",
                        "source_useful_nominal_mxu0_fraction",
                        "wall_seconds",
                    )
                }
            ),
            flush=True,
        )
        if not (state.halted and stats.runtime_errors == 0 and preserved and correct):
            raise ValueError("full gate model did not satisfy exact output and memory gates")
    finally:
        state.close()


if __name__ == "__main__":
    main()
