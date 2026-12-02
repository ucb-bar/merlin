#!/usr/bin/env python3
"""Check one simultaneous MXU0/MXU1 pretrained gate pair in pinned npu_model."""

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


def physical_bf16(logical) -> bytes:
    return logical.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")

    import numpy as np
    import torch
    from atlas_mlir_native.reference import mxu1_cap448_lane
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
        or sha(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("expected pinned 122/116 pretrained gate32 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        activation = panel["activation_fp8"].copy()
        weight = panel["weight_fp8"].copy()
        mxu0_words = panel["expected_bf16_words"].copy()
    for key, array in (
        ("activation_fp8", activation),
        ("weight_fp8", weight),
        ("expected_bf16_words", mxu0_words),
    ):
        if array.shape != (32, 32) or sha(array.tobytes()) != receipt["arrays"][key]["sha256"]:
            raise ValueError(f"fixture array differs: {key}")
    dot1 = np.array(
        [
            mxu1_cap448_lane(tuple(map(int, activation[row])), tuple(map(int, weight[col])))
            for row in range(32)
            for col in range(32)
        ],
        dtype="<u2",
    ).reshape(32, 32)
    exponents = (dot1 >> 7) & 255
    if not np.all((exponents >= 17) & (exponents <= 254)):
        raise ValueError("MXU1 dot outside exact BF16 scaling domain")
    mxu1_words = (dot1.astype(np.int32) - 0x800).astype("<u2")
    output0, output1 = physical_bf16(mxu0_words), physical_bf16(mxu1_words)
    if output0 == output1:
        raise ValueError("independent MXU outputs unexpectedly coincide")

    source = Path(__file__).with_name("gate32_mixed_mxu0_mxu1_vmem.mlir")
    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
        check=True,
    )
    words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    if len(image) > 65536:
        raise ValueError("image exceeds practical 64 KiB cap")
    program = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if (
        program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
        or any(row["operation"] == "atlas.dma" for row in program["instructions"])
        or program["instructions"][-1]["operation"] != "atlas.trap"
    ):
        raise ValueError("unexpected target, DMA, or program ending")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    model_identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    initial = bytearray((index * 13 + 71) % 256 for index in range(0x1808))
    initial[4:1028] = activation.tobytes()
    initial[0x404:0x804] = weight.tobytes()
    initial[0x804:0x1804] = b"\xa5" * 4096
    reference = bytearray(initial)
    reference[0x804:0x1004] = output0
    reference[0x1004:0x1804] = output1
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        mxu0 = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
        mxu1 = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitInner")
        vpu = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
        overlap01 = overlap0v = overlap1v = 0
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            before0, before1, beforev = mxu0.busy_cycles, mxu1.busy_cycles, vpu.busy_cycles
            core.tick()
            overlap01 += mxu0.busy_cycles > before0 and mxu1.busy_cycles > before1
            overlap0v += mxu0.busy_cycles > before0 and vpu.busy_cycles > beforev
            overlap1v += mxu1.busy_cycles > before1 and vpu.busy_cycles > beforev
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("mixed program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())
        if observed != reference:
            first = next(
                index for index, (got, want) in enumerate(zip(observed, reference, strict=True)) if got != want
            )
            raise ValueError(f"output, input, or guard differs at VMEM {0x0FFC + first:#x}")
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        if dma.busy_cycles or busy["DmaExecutionUnit"]:
            raise ValueError("mixed program used DMA")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "unit_busy_cycles": busy,
                "mxu0_mxu1_concurrent_busy_cycles": overlap01,
                "mxu0_vpu_concurrent_busy_cycles": overlap0v,
                "mxu1_vpu_concurrent_busy_cycles": overlap1v,
                "mxu0_output_sha256": sha(observed[0x804:0x1004]),
                "mxu1_output_sha256": sha(observed[0x1004:0x1804]),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1] or samples[0]["mxu0_mxu1_concurrent_busy_cycles"] <= 0:
        raise ValueError("mixed-unit model repetitions differ or have no MXU overlap")
    result = {
        "schema": "merlin.gate32_mixed_mxu0_mxu1_vmem_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "provenance": "hand_scheduled_machine_mlir_not_merlin_native_binding",
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": sha(source.read_bytes()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "mxu0_expected_logical_sha256": sha(mxu0_words.astype("<u2").tobytes()),
        "mxu1_expected_logical_sha256": sha(mxu1_words.astype("<u2").tobytes()),
        "model_source": model_identity,
        "vmem_window_bytes": 6144,
        "vmem_guard_bytes": 8,
        "requires_dram": False,
        "samples": samples,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"cycles": samples[0]["device_cycles"], "mxu_overlap": samples[0]["mxu0_mxu1_concurrent_busy_cycles"]}
        )
    )


if __name__ == "__main__":
    main()
