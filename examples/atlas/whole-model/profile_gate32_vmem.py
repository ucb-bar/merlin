#!/usr/bin/env python3
"""Verify hand-scheduled, VMEM-only gate32 MXU -> VPU images in npu_model.

This checks the exact pretrained BF16 output, full touched VMEM window,
no DMA, bounded image and modeled cycle/instruction counters. No JTAG use.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--runtime-pack", action="store_true", help="pack BF16 activation on Atlas before the MXU")
    parser.add_argument("--mxu1", action="store_true", help="use the independent MXU1 oracle with runtime pack")
    parser.add_argument("--machine-mlir", type=Path, help="specific checked VMEM program to verify")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")
    if args.mxu1 and not args.runtime_pack:
        parser.error("MXU1 diagnostic requires runtime pack")

    import numpy as np
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    receipt = json.loads(args.fixture_receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_gate_panel.v1"
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["output_exponent"] != -16
        or (receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]) != (122, 116)
    ):
        raise ValueError("wrong pinned gate32 fixture or exponent")
    if sha(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("fixture NPZ hash differs")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        arrays = {key: panel[key].copy() for key in ("activation_fp8", "weight_fp8", "expected_bf16_words")}
        if args.runtime_pack:
            arrays["source_activation_bf16_words"] = panel["source_activation_bf16_words"].copy()
    for key in ("activation_fp8", "weight_fp8", "expected_bf16_words"):
        array = arrays[key]
        if array.shape != (32, 32) or sha(array.tobytes()) != receipt["arrays"][key]["sha256"]:
            raise ValueError(f"{key} differs from fixture receipt")
    expected_words = arrays["expected_bf16_words"]
    if args.mxu1:
        from atlas_mlir_native.reference import mxu1_cap448_lane

        dot_words = np.array(
            [
                mxu1_cap448_lane(
                    tuple(map(int, arrays["activation_fp8"][row])),
                    tuple(map(int, arrays["weight_fp8"][col])),
                )
                for row in range(32)
                for col in range(32)
            ],
            dtype="<u2",
        ).reshape(32, 32)
        exponents = (dot_words >> 7) & 255
        if not np.all((exponents >= 17) & (exponents <= 254)):
            raise ValueError("MXU1 result outside exact BF16 power-of-two scale domain")
        expected_words = (dot_words.astype(np.int32) - 0x800).astype("<u2")
    expected = expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    if args.runtime_pack and (
        arrays["source_activation_bf16_words"].shape != (32, 32)
        or arrays["source_activation_bf16_words"].dtype != np.dtype("uint16")
    ):
        raise ValueError("runtime activation source must be 32x32 BF16 words")
    source = args.machine_mlir or Path(__file__).with_name(
        "gate32_runtime_pack_mxu1_vmem.mlir"
        if args.mxu1
        else "gate32_runtime_pack_vmem.mlir"
        if args.runtime_pack
        else "gate32_scaled_vmem.mlir"
    )
    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull], check=True
    )
    words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    if len(image) > 65536:
        raise ValueError("image exceeds practical 64 KiB cap")
    program = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    if any(row["operation"] == "atlas.dma" for row in program["instructions"]):
        raise ValueError("VMEM diagnostic contains DMA")
    if program["instructions"][-1]["operation"] != "atlas.trap":
        raise ValueError("VMEM diagnostic must end in trap")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("selected RTL revision differs")
    decoded = decode_binary(inventory, image)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    window = 0x1808 if args.runtime_pack else 0x1008
    weight_offset = 0x804 if args.runtime_pack else 0x404
    output_offset = 0xC04 if args.runtime_pack else 0x804
    packed_offset = 0x1404 if args.runtime_pack else None
    initial = bytearray((index * 13 + 71) % 256 for index in range(window))
    activation = (
        arrays["source_activation_bf16_words"].astype("<u2").tobytes()
        if args.runtime_pack
        else arrays["activation_fp8"].tobytes()
    )
    initial[4 : 4 + len(activation)] = activation
    initial[weight_offset : weight_offset + 1024] = arrays["weight_fp8"].tobytes()
    initial[output_offset : output_offset + 2048] = b"\xa5" * 2048
    reference = bytearray(initial)
    reference[output_offset : output_offset + 2048] = expected
    if packed_offset is not None:
        initial[packed_offset : packed_offset + 1024] = b"\xa5" * 1024
        reference[packed_offset : packed_offset + 1024] = arrays["activation_fp8"].tobytes()
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("VMEM program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
        if observed != reference:
            first = next(i for i, (left, right) in enumerate(zip(observed, reference, strict=True)) if left != right)
            raise ValueError(f"output, input or guard differs at VMEM {0x0FFC + first:#x}")
        cycles = core.cycle_count - start
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        if dma.busy_cycles != 0 or busy["DmaExecutionUnit"] != 0:
            raise ValueError("VMEM image unexpectedly used DMA")
        samples.append(
            {
                "device_cycles": cycles,
                "unit_busy_cycles": busy,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "output_sha256": sha(observed[output_offset : output_offset + 2048]),
                **(
                    {"packed_activation_sha256": sha(observed[packed_offset : packed_offset + 1024])}
                    if packed_offset is not None
                    else {}
                ),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    result = {
        "schema": (
            "merlin.gate32_runtime_pack_mxu1_vmem_model.v1"
            if args.mxu1
            else "merlin.gate32_runtime_pack_vmem_model.v1"
            if args.runtime_pack
            else "merlin.gate32_vmem_hand_scheduled_model.v1"
        ),
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "provenance": "hand_scheduled_machine_mlir_not_merlin_native_binding",
        "source_sha256": sha(source.read_bytes()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "fixture_sha256": receipt["fixture_sha256"],
        "expected_bf16_sha256": sha(expected_words.astype("<u2").tobytes()),
        **({"matrix_unit": "MXU1"} if args.mxu1 else {}),
        **(
            {
                "expected_packed_activation_sha256": receipt["arrays"]["activation_fp8"]["sha256"],
                "source_activation_bf16_sha256": sha(activation),
            }
            if args.runtime_pack
            else {}
        ),
        "model_source": identity,
        "vmem_window_bytes": 6144 if args.runtime_pack else 4096,
        "vmem_guard_bytes": 8,
        "requires_dram": False,
        "correctness": (
            "exact on-device activation FP8 codes, independent MXU1 BF16 output, inputs and guards; no DMA"
            if args.mxu1
            else "exact on-device activation FP8 codes, pretrained BF16 output, inputs and guards; no DMA"
            if args.runtime_pack
            else "exact pretrained BF16 output, inputs and guards; no DMA"
        ),
        "samples": samples,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"program_sha256": result["program_sha256"], "cycles": [s["device_cycles"] for s in samples]}))


if __name__ == "__main__":
    main()
