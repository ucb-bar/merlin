#!/usr/bin/env python3
"""Verify four distinct-N K720 gate tiles on MXU0+MXU1 with exact separate oracles."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path

from generate_gate128_full_k_mixed import generate
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16
from profile_gate32_full_k_tile import independent_oracle, sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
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
        captured["schema"] != "smolvla.atlas_gate128_full_k_tile.v1"
        or captured["checkpoint"] != "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
        or captured["tile_mnk"] != [32, 128, 720]
        or captured["k_panels"] != 23
        or captured["bias_present"]
        or sha(args.fixture_npz.read_bytes()) != captured["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained N128/K720 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as tile:
        arrays = {name: tile[name].copy() for name in tile.files}
    for name, array in arrays.items():
        recorded = captured["arrays"][name]
        if (
            list(array.shape) != recorded["shape"]
            or str(array.dtype) != recorded["dtype"]
            or sha(array.tobytes()) != recorded["sha256"]
        ):
            raise ValueError(f"fixture array {name} differs")
    a_bf16 = arrays["source_activation_bf16_words"]
    a_fp8 = arrays["activation_fp8"]
    w_fp8 = arrays["weight_fp8"]
    if a_bf16.shape != (23, 32, 32) or a_fp8.shape != (23, 32, 32) or w_fp8.shape != (4, 23, 32, 32):
        raise ValueError("wrong N128 K-panel layout")
    if np.any(a_bf16[22, :, 16:]) or np.any(a_fp8[22, :, 16:]) or np.any(w_fp8[:, 22, :, 16:]):
        raise ValueError("K720 tail is not zero padded")
    if len({sha(w_fp8[tile].tobytes()) for tile in range(4)}) != 4:
        raise ValueError("output-channel weight tiles are not distinct")
    if len({sha(a_fp8[p].tobytes() + w_fp8[:, p].tobytes()) for p in range(23)}) != 23:
        raise ValueError("K panels are not distinct")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    model_identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    cases = {}
    for panels in (2, 23):
        source = args.out_dir / f"gate128-full-k-mixed-{panels}.mlir"
        source.write_text(generate(panels))
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
            check=True,
        )
        words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        program = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
        )
        ops = Counter(row["operation"] for row in program["instructions"])
        expected_ops = {
            "atlas.vload": 6 * panels,
            "atlas.mxu_push": 4 * panels,
            "atlas.vpu_pack": panels,
            "atlas.mxu_matmul": 4 * panels,
            "atlas.mxu_pop": 4,
            "atlas.vpu_binary": 4,
            "atlas.vstore": 8,
            "atlas.vli": 1,
        }
        if any(ops[op] != count for op, count in expected_ops.items()) or ops["atlas.dma"]:
            raise ValueError(f"missing or extra N128 tile operations: {ops}")
        if len(image) > 65536 or program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
            raise ValueError("image limit or selected RTL differs")
        instructions = [
            model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
        ]
        initial = bytearray((i * 13 + 71) % 256 for i in range(0x25804 - 0x0FFC))
        a_start = 0x1000 - 0x0FFC
        w0_start = 0xC800 - 0x0FFC
        w1_start = 0x12400 - 0x0FFC
        w2_start = 0x18000 - 0x0FFC
        w3_start = 0x1DC00 - 0x0FFC
        out_start = 0x23800 - 0x0FFC
        initial[a_start : a_start + a_bf16.nbytes] = a_bf16.astype("<u2").tobytes()
        initial[w0_start : w0_start + w_fp8[0].nbytes] = w_fp8[0].tobytes()
        initial[w1_start : w1_start + w_fp8[1].nbytes] = w_fp8[1].tobytes()
        initial[w2_start : w2_start + w_fp8[2].nbytes] = w_fp8[2].tobytes()
        initial[w3_start : w3_start + w_fp8[3].nbytes] = w_fp8[3].tobytes()
        initial[out_start : out_start + 8192] = b"\xa5" * 8192
        reference = bytearray(initial)
        for n_tile in range(4):
            expected = (
                independent_oracle(a_fp8, w_fp8[n_tile], panels)
                if n_tile < 2
                else scale_to_bf16(mxu1_accumulate(a_fp8, w_fp8[n_tile], panels))
            )
            output = expected.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
            reference[out_start + 2048 * n_tile : out_start + 2048 * (n_tile + 1)] = output
        source_float = arrays["source_output_float32"]
        expected_float = np.concatenate(
            [
                (
                    (
                        independent_oracle(a_fp8, w_fp8[n_tile], panels)
                        if n_tile < 2
                        else scale_to_bf16(mxu1_accumulate(a_fp8, w_fp8[n_tile], panels))
                    ).astype(np.uint32)
                    << 16
                ).view(np.float32)
                for n_tile in range(4)
            ],
            axis=1,
        )
        quality_delta = np.abs(expected_float - source_float)
        samples = []
        for _ in range(2):
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.vmem.fill_(0xCD)
            core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
            core.arch_state.halted = False
            mxu = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
            mxu1 = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitInner")
            vpu = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
            start = core.cycle_count
            overlap_mxu0_vpu = 0
            overlap_mxu1_vpu = 0
            overlap_mxus = 0
            while not core.is_finished() and core.cycle_count - start < 300000:
                m_before, m1_before, v_before = mxu.busy_cycles, mxu1.busy_cycles, vpu.busy_cycles
                core.tick()
                m_active = mxu.busy_cycles > m_before
                m1_active = mxu1.busy_cycles > m1_before
                v_active = vpu.busy_cycles > v_before
                overlap_mxu0_vpu += int(m_active and v_active)
                overlap_mxu1_vpu += int(m1_active and v_active)
                overlap_mxus += int(m_active and m1_active)
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("mixed N128 full-K stream did not halt and drain")
            core.stop()
            observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
            if observed != reference:
                first = next(i for i, (got, want) in enumerate(zip(observed, reference, strict=True)) if got != want)
                raise ValueError(f"mixed N128 full-K output/input/guard differs at VMEM {0x0FFC + first:#x}")
            if bytes(core.arch_state.read_mrf_u8(2).numpy().tobytes()) != a_fp8[panels - 1].tobytes():
                raise ValueError("last activation pack differs from TorchAO")
            if (
                mxu.total_instructions != 4 * panels + 2
                or mxu1.total_instructions != 4 * panels + 2
                or vpu.total_instructions != panels + 5
            ):
                raise ValueError("MXU/VPU command count differs")
            cycles = core.cycle_count - start
            busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            if busy["DmaExecutionUnit"]:
                raise ValueError("DMA was active")
            useful_macs = 4 * (panels * 32 * 32 * 32 - (16 * 32 * 32 if panels == 23 else 0))
            samples.append(
                {
                    "device_cycles": cycles,
                    "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                    "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                    "unit_busy_cycles": busy,
                    "mxu0_vpu_concurrent_busy_cycles": overlap_mxu0_vpu,
                    "mxu1_vpu_concurrent_busy_cycles": overlap_mxu1_vpu,
                    "mxu0_mxu1_concurrent_busy_cycles": overlap_mxus,
                    "mxu0_engine_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
                    "mxu1_engine_busy_fraction": busy["MatrixExecutionUnitInner"] / cycles,
                    "vpu_engine_busy_fraction": busy["VectorExecutionUnit"] / cycles,
                    "useful_mac_count": useful_macs,
                    "useful_mac_per_cycle": useful_macs / cycles,
                    "output_sha256": sha(observed[out_start : out_start + 8192]),
                    "dma_bytes": 0,
                }
            )
        if samples[0] != samples[1]:
            raise ValueError("model repetitions differ")
        cases[str(panels)] = {
            "source_sha256": sha(source.read_bytes()),
            "program_sha256": sha(image),
            "program_bytes": len(image),
            "vmem_window_bytes": len(initial),
            "operation_counts": dict(sorted(ops.items())),
            "expected_output_sha256": sha(reference[out_start : out_start + 8192]),
            "tile_drift_from_source_float32": {
                "mean_absolute": float(quality_delta.mean()),
                "max_absolute": float(quality_delta.max()),
            }
            if panels == 23
            else None,
            "samples": samples,
        }
    receipt = {
        "schema": "merlin.gate128_full_k_mixed_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "fixture_sha256": captured["fixture_sha256"],
        "checkpoint": captured["checkpoint"],
        "model_source": model_identity,
        "padded_k": 736,
        "requires_dram": False,
        "cases": cases,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v["samples"][0]["device_cycles"] for k, v in cases.items()}))


if __name__ == "__main__":
    main()
