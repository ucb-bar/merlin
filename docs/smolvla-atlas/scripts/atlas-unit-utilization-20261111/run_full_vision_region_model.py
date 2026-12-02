"""Replay the compiler-generated full vision contraction in pinned npu_model.

This stages the generated C dispatch's physical layout, not a device tile plan.
The activation quantizer is bypassed using the captured TorchAO FP8 bytes.
"""

import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.software.program import InstantiableProgram

ROOT = Path(__file__).resolve().parent.parent
ATLAS = ROOT / "atlas-mlir"
sys.path.insert(0, str(ATLAS))
sys.path.insert(0, str(ATLAS / "python"))
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    torch.set_num_threads(1)
    source = np.load(ROOT / ".tmp/vision-layer0-quantized-source-v1/vision_layer0.npz")
    a = source["q_proj_activation_fp8"]
    w = source["q_proj_weight_fp8"]
    assert a.shape == (1024, 768) and w.shape == (768, 768)
    compiled = ROOT / ".tmp/vision-full-native-application/segments/region_001"
    execution = json.loads((compiled / "execution_plan.json").read_text())
    assert execution["operation"] == "mxu1_cap448_looped_ordered"
    assert execution["input_buffer_bytes"] == [a.size, w.size]
    # Exact generated host C layout: A[mt,kt,row,k], W[nt,kt,row,k].
    packed_a = a.reshape(32, 32, 24, 32).transpose(0, 2, 1, 3).copy().tobytes()
    packed_w = w.reshape(24, 32, 24, 32).transpose(0, 2, 1, 3).copy().tobytes()
    assert np.array_equal(
        np.frombuffer(packed_a, dtype=np.uint8).reshape(32, 24, 32, 32).transpose(0, 2, 1, 3).reshape(1024, 768), a
    )
    assert np.array_equal(
        np.frombuffer(packed_w, dtype=np.uint8).reshape(24, 24, 32, 32).transpose(0, 2, 1, 3).reshape(768, 768), w
    )
    receipt = json.loads(
        (
            ROOT / "model2mlir/workloads/smolvla/fixtures/full_session_seed0/vision_layer0_quantized_receipt.json"
        ).read_text()
    )
    site = receipt["sites"]["q_proj"]
    assert (site["activation_e8m0_code"], site["weight_e8m0_code"]) == (122, 117)
    exp_a = (122 - 127).to_bytes(4, "little", signed=True)
    exp_w = (117 - 127).to_bytes(4, "little", signed=True)
    chunks = [packed_a, packed_w, exp_a + bytes(2044), exp_w + bytes(2044)]
    addrs = execution["input_addresses"] + execution["exponent_addresses"]
    output_addr = execution["output_addresses"][0]
    status_addr = execution["status_address"]
    base = min(addrs) - 64
    end = status_addr + execution["status_bytes"] + 64
    memory = np.full(end - base, 0xA5, dtype=np.uint8)
    for addr, chunk in zip(addrs, chunks, strict=True):
        memory[addr - base : addr - base + len(chunk)] = np.frombuffer(chunk, dtype=np.uint8)
    full_pass = os.environ.get("ATLAS_FULL_PASS") == "1"
    binary_path = (
        Path(os.environ["ATLAS_MODEL_BINARY"])
        if "ATLAS_MODEL_BINARY" in os.environ
        else ROOT / ".tmp/vision-full-atlas-compile-fixed-raw.bin"
        if full_pass
        else compiled / "program.bin"
    )
    binary = binary_path.read_bytes()
    inventory = json.loads((ATLAS / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    program = InstantiableProgram(instructions)
    program.dram_base = base
    program.memory_regions = [(0, torch.from_numpy(memory))]
    config = DefaultHardwareConfig()
    seed = int(os.environ.get("ATLAS_MODEL_SEED", "317"))
    vmem_bytes = int(os.environ.get("ATLAS_MODEL_VMEM_BYTES", str(1536 * 1024)))
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed, vmem_size=vmem_bytes
    )
    # This whole-shape run emits millions of trace events; stats are retained in
    # the receipt, while the optional per-cycle Perfetto stream is discarded.
    log = Path("/dev/null")
    t0 = time.monotonic()
    simulation = Simulation(config, LoggerConfig(filename=str(log)), program, verbose=False)
    state = simulation.core.arch_state
    try:
        state.vmem.fill_(0xCD)
        simulation.run(max_cycles=int(os.environ.get("ATLAS_MODEL_MAX_CYCLES", "50000000")))
        stats = simulation.get_stats()
        status = bytes(state.read_dram(status_addr, 4).tolist())
        output = bytes(state.read_dram(output_addr, execution["output_bytes"]).tolist())
        assert len(output) == 1024 * 768 * 2
        # Generated host C untile: [mt,nt,col_half,row,col_in_half].
        bits = np.frombuffer(output, dtype="<u2").reshape(32, 24, 2, 32, 16).transpose(0, 3, 1, 2, 4).reshape(1024, 768)
        # Check all preserved input windows as well as the status and output.
        preserved = all(
            bytes(state.read_dram(addr, len(chunk)).tolist()) == chunk
            for addr, chunk in zip(addrs, chunks, strict=True)
        )
        useful_macs = 1024 * 768 * 768
        completed = bool(state.halted) and stats.runtime_errors == 0 and status == bytes(4)
        oracle = None
        if completed:
            from atlas_mlir_native.already_quantized import restore_bf16
            from atlas_mlir_native.reference import mxu1_cap448_lane

            positions = [(0, col) for col in range(8)] + [(1023, col) for col in range(760, 768)]
            generator = np.random.default_rng(20261111)
            positions += [
                (int(row), int(col))
                for row, col in zip(generator.integers(0, 1024, 48), generator.integers(0, 768, 48), strict=True)
            ]
            mismatches = []
            for row, col in positions:
                partial = 0
                for offset in range(0, 768, 32):
                    partial = mxu1_cap448_lane(
                        tuple(int(v) for v in a[row, offset : offset + 32]),
                        tuple(int(v) for v in w[col, offset : offset + 32]),
                        partial,
                    )
                expected = int(
                    restore_bf16(np.array([partial], np.uint16), np.array([-5], np.int32), np.array([-10], np.int32))[0]
                )
                if expected != int(bits[row, col]):
                    mismatches.append([row, col, expected, int(bits[row, col])])
            oracle = dict(
                samples=len(positions), mismatches=mismatches, policy="mxu1_cap448_lane+signed_exponent_bf16_restore"
            )
        result = dict(
            schema="atlas.vision_full_region_model.v1",
            execution_tier="npu_model_dram_region_only",
            pipeline="atlas-compile" if full_pass else "atlas-compile-unscheduled",
            program_sha256=sha(binary),
            source_fixture_sha256=receipt["fixture_sha256"],
            source_activation_fp8_sha256=sha(a.tobytes()),
            source_weight_fp8_sha256=sha(w.tobytes()),
            source_quantization_id=receipt["quantization_id"],
            model_revision="74982e7c68bd28ba6505b4df37290f198102ccce",
            numerics="rtl",
            seed=seed,
            vmem_bytes=vmem_bytes,
            modeled_dram=True,
            full_shape=[1024, 768, 768],
            input_preserved=preserved,
            status_u32=int.from_bytes(status, "little"),
            halted=bool(state.halted),
            runtime_errors=str(stats.runtime_errors),
            cycles=int(stats.cycles),
            total_instructions=int(stats.total_instructions),
            model_exu_stats={name: dataclasses.asdict(row) for name, row in stats.exu_stats.items()},
            useful_source_macs=useful_macs,
            mxu1_structural_nominal_macs_per_cycle=1024,
            productive_mxu1_fraction=useful_macs / (1024 * stats.cycles) if completed else None,
            wall_seconds=round(time.monotonic() - t0, 3),
            output_tiled_sha256=sha(output) if completed else None,
            output_dense_sha256=sha(bits.tobytes()) if completed else None,
            output_nonzero=int(np.count_nonzero(bits)),
            output_first8=[int(x) for x in bits[0, :8]],
            output_last8=[int(x) for x in bits[-1, -8:]],
            sampled_independent_oracle=oracle,
            caveat="bias and activation quantizer excluded; no whole application or full exact oracle claim",
        )
        dest = (
            Path(os.environ["ATLAS_MODEL_RECEIPT"])
            if "ATLAS_MODEL_RECEIPT" in os.environ
            else ROOT / (".tmp/vision-full-fullpass-model317.json" if full_pass else ".tmp/vision-full-model317.json")
        )
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        if not completed or not preserved or oracle and oracle["mismatches"]:
            raise RuntimeError("full contraction model replay did not satisfy status/preservation gates")
    finally:
        state.close()


if __name__ == "__main__":
    main()
