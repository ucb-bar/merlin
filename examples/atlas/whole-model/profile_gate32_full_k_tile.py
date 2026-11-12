#!/usr/bin/env python3
"""Verify distinct pretrained K panels and one accumulated gate output in pinned npu_model."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path

from generate_gate32_full_k_tile import generate


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def independent_oracle(activation_fp8, weight_fp8, panels: int, bias_words=None):
    import numpy as np

    def fp8_decode(codes):
        codes = codes.astype(np.uint8)
        exponent = (codes >> 3) & 15
        mantissa = codes & 7
        if np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError("FP8 NaN in pretrained gate tile")
        magnitude = np.where(
            exponent == 0,
            mantissa.astype(np.float32) * np.float32(2.0**-9),
            np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
        )
        return np.where(codes & 128, -magnitude, magnitude).astype(np.float32)

    def bf16_round(values):
        bits = values.astype(np.float32).view(np.uint32)
        rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return rounded

    accumulator = np.zeros((32, 32), dtype=np.float32)
    for panel in range(panels):
        a = fp8_decode(activation_fp8[panel])
        w = fp8_decode(weight_fp8[panel])
        for inner in range(32):
            product = np.outer(a[:, inner], w[:, inner])
            accumulator = (bf16_round(accumulator + product).astype(np.uint32) << 16).view(np.float32)
    scaled = bf16_round(accumulator * np.float32(2.0**-16))
    if bias_words is not None:
        bias = (bias_words.astype(np.uint32) << 16).view(np.float32)
        scaled_f = (scaled.astype(np.uint32) << 16).view(np.float32)
        scaled = bf16_round(scaled_f + bias[None, :])
    return scaled.copy()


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

    fixture_receipt = json.loads(args.fixture_receipt.read_text())
    if (
        fixture_receipt["schema"] != "smolvla.atlas_gate32_full_k_tile.v1"
        or fixture_receipt["checkpoint"] != "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
        or fixture_receipt["tile_mnk"] != [32, 32, 720]
        or fixture_receipt["k_panels"] != 23
        or (fixture_receipt["activation_e8m0_code"], fixture_receipt["weight_e8m0_code"]) != (122, 116)
        or sha(args.fixture_npz.read_bytes()) != fixture_receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained full-K tile")
    with np.load(args.fixture_npz, allow_pickle=False) as tile:
        arrays = {name: tile[name].copy() for name in tile.files}
    for name, array in arrays.items():
        recorded = fixture_receipt["arrays"][name]
        if (
            list(array.shape) != recorded["shape"]
            or str(array.dtype) != recorded["dtype"]
            or sha(array.tobytes()) != recorded["sha256"]
        ):
            raise ValueError(f"source fixture array {name} differs")
    a_bf16 = arrays["source_activation_bf16_words"]
    a_fp8 = arrays["activation_fp8"]
    w_fp8 = arrays["weight_fp8"]
    if a_bf16.shape != (23, 32, 32) or a_fp8.shape != (23, 32, 32) or w_fp8.shape != (23, 32, 32):
        raise ValueError("wrong K panel geometry")
    if np.any(a_bf16[22, :, 16:]) or np.any(a_fp8[22, :, 16:]) or np.any(w_fp8[22, :, 16:]):
        raise ValueError("K720 tail must be zero padded")
    if len({sha(a_fp8[p].tobytes() + w_fp8[p].tobytes()) for p in range(23)}) != 23:
        raise ValueError("K panels are not distinct")
    bias = arrays.get("bias_float32")
    if fixture_receipt["bias_present"] != (bias is not None):
        raise ValueError("bias provenance differs")
    bias_words = None if bias is None else np.asarray(bias, dtype=np.dtype("float32")).astype("float32")
    if bias_words is not None:
        bits = bias_words.view(np.uint32)
        bias_words = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    model_identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    cases = {}
    for panels in (2, 23):
        source = args.out_dir / f"gate32-full-k-{panels}.mlir"
        source.write_text(generate(panels, bias is not None))
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
            check=True,
        )
        words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        program = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
        )
        operations = Counter(row["operation"] for row in program["instructions"])
        expected_ops = {
            "atlas.vload": 3 * panels + (2 if bias is not None else 0),
            "atlas.mxu_push": panels,
            "atlas.vpu_pack": panels,
            "atlas.mxu_matmul": panels,
            "atlas.mxu_pop": 1,
            "atlas.vpu_binary": 1 + (1 if bias is not None else 0),
            "atlas.vstore": 2,
            "atlas.vli": 1,
        }
        if any(operations[name] != count for name, count in expected_ops.items()) or operations["atlas.dma"]:
            raise ValueError(f"wrong full-K machine operations: {operations}")
        if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
            raise ValueError("selected RTL differs")
        end = 0x13804 if bias is not None else 0x12C04
        if len(image) > 65536 or end > 1024 * 1024:
            raise ValueError("IMEM or VMEM capacity exceeded")
        instructions = [
            model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
        ]
        initial = bytearray((i * 13 + 71) % 256 for i in range(end - 0x0FFC))
        a_start = 0x1000 - 0x0FFC
        w_start = 0xC800 - 0x0FFC
        out_start = 0x12400 - 0x0FFC
        initial[a_start : a_start + a_bf16.nbytes] = a_bf16.astype("<u2").tobytes()
        initial[w_start : w_start + w_fp8.nbytes] = w_fp8.tobytes()
        initial[out_start : out_start + 2048] = b"\xa5" * 2048
        if bias_words is not None:
            bias_tile = np.broadcast_to(bias_words[None, :], (32, 32)).copy()
            initial[0x13000 - 0x0FFC : 0x13800 - 0x0FFC] = bias_tile.astype("<u2").tobytes()
        expected_words = independent_oracle(a_fp8, w_fp8, panels, bias_words)
        expected_float = (expected_words.astype(np.uint32) << 16).view(np.float32)
        source_float = arrays["source_output_float32"]
        quality_delta = np.abs(expected_float - source_float)
        output = expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
        reference = bytearray(initial)
        reference[out_start : out_start + 2048] = output
        samples = []
        for _ in range(2):
            core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.vmem.fill_(0xCD)
            core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
            core.arch_state.halted = False
            matrix = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
            vector = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
            start = core.cycle_count
            overlap = 0
            while not core.is_finished() and core.cycle_count - start < 300000:
                m_before, v_before = matrix.busy_cycles, vector.busy_cycles
                core.tick()
                overlap += int(matrix.busy_cycles > m_before and vector.busy_cycles > v_before)
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("full-K program did not halt and drain")
            core.stop()
            observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
            if observed != reference:
                first = next(i for i, (got, want) in enumerate(zip(observed, reference, strict=True)) if got != want)
                raise ValueError(f"full-K output/input/guard differs at VMEM {0x0FFC + first:#x}")
            if bytes(core.arch_state.read_mrf_u8(2).numpy().tobytes()) != a_fp8[panels - 1].tobytes():
                raise ValueError("final device activation pack differs from TorchAO bytes")
            if bytes(core.arch_state.read_mrf_u8(4).numpy().tobytes()) != w_fp8[panels - 1].tobytes():
                raise ValueError("final staged weight differs")
            if matrix.total_instructions != 2 * panels + 1 or vector.total_instructions != panels + 2 + int(
                bias is not None
            ):
                raise ValueError("MXU/VPU did not execute every full-K tile command")
            cycles = core.cycle_count - start
            busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            if busy["DmaExecutionUnit"]:
                raise ValueError("DMA was active")
            samples.append(
                {
                    "device_cycles": cycles,
                    "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                    "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                    "unit_busy_cycles": busy,
                    "mxu0_vpu_concurrent_busy_cycles": overlap,
                    "mxu0_engine_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
                    "vpu_engine_busy_fraction": busy["VectorExecutionUnit"] / cycles,
                    "useful_mac_count": panels * 32 * 32 * 32 - (16 * 32 * 32 if panels == 23 else 0),
                    "useful_mac_per_cycle": (panels * 32 * 32 * 32 - (16 * 32 * 32 if panels == 23 else 0)) / cycles,
                    "output_sha256": sha(observed[out_start : out_start + 2048]),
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
            "operation_counts": dict(sorted(operations.items())),
            "expected_output_sha256": sha(output),
            "tile_drift_from_source_float32": {
                "mean_absolute": float(quality_delta.mean()),
                "max_absolute": float(quality_delta.max()),
            }
            if panels == 23
            else None,
            "samples": samples,
        }
    receipt = {
        "schema": "merlin.gate32_full_k_tile_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "fixture_sha256": fixture_receipt["fixture_sha256"],
        "model_source": model_identity,
        "checkpoint": fixture_receipt["checkpoint"],
        "bias_present": bias is not None,
        "padded_k": 736,
        "requires_dram": False,
        "cases": cases,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v["samples"][0]["device_cycles"] for k, v in cases.items()}))


if __name__ == "__main__":
    main()
