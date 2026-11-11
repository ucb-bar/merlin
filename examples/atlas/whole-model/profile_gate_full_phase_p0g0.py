#!/usr/bin/env python3
"""Prove one compiled full-VMEM gate subgroup with the complete N896 bank staged."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from atlas_bringup_gate import digest, mxu0_target_oracle
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.hardware import Core
from npu_model.logging import Logger, LoggerConfig
from npu_model.software.program import InstantiableProgram
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction
from tools.profile_looped_model import model_source_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("model receipt output must be fresh")
    compile_path = args.compiled_dir / "receipt.json"
    compiled = json.loads(compile_path.read_text())
    source_receipt = compiled["source_receipt"]
    if (
        compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or source_receipt["schema"] != "merlin.smolvla_gate_full_phase_n64_virtual_source.v1"
        or (source_receipt["phase"], source_receipt["group"], source_receipt["global_n_tile_start"]) != (0, 0, 0)
        or not source_receipt["resident_full_vmem"]
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
    ):
        raise ValueError("not the pinned full resident phase-0 group-0 gate image")
    source_text = (args.compiled_dir / "virtual.mlir").read_text()
    image = (args.compiled_dir / "program.bin").read_bytes()
    if (
        digest(source_text.encode()) != compiled["virtual_sha256"]
        or digest(image) != compiled["program_sha256"]
        or len(image) > 65536
    ):
        raise ValueError("source/image digest or practical program capacity differs")
    slots = {
        name: int(word)
        for name, word in re.findall(
            r'%(\w+)_slot = "atlas.virtual_slot"\(\) \{[^\n]*slot_word = (\d+) : i32', source_text
        )
    }
    if slots != source_receipt["slot_words"] or len(slots) != 96:
        raise ValueError("virtual source and source receipt slots differ")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        a_words = fixture["source_activation_bf16_words"].copy()
        a_fp8 = fixture["activation_fp8"].copy()
        w_fp8 = fixture["weight_fp8"][:28].copy()
        source_fp32 = fixture["source_output_float32"][:, :64].copy()
    if digest(args.fixture_npz.read_bytes()) != source_receipt["fixture_sha256"]:
        raise ValueError("pretrained source fixture differs")
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2")
    if digest(staged_a.tobytes()) != source_receipt["activation_staging_sha256"]:
        raise ValueError("BF16 activation staging differs")
    if [digest(w_fp8[n].tobytes()) for n in range(2)] != source_receipt["weight_staging_sha256"]:
        raise ValueError("active FP8 weights differ")

    initial = bytearray(b"\xcd" * 1048576)
    for m in range(2):
        for panel in range(23):
            at = slots[f"activation_{m}_{panel}"] * 4
            initial[at : at + 2048] = staged_a[m, panel].tobytes()
    for n in range(28):
        for panel in range(23):
            at = 0x18000 + (n * 23 + panel) * 1024
            initial[at : at + 1024] = w_fp8[n, panel].tobytes()
    initial[0xB9000:0xF9000] = b"\xa5" * 262144
    expected = bytearray(initial)
    outputs = []
    oracle_float = np.empty((64, 64), dtype=np.float32)
    for m in range(2):
        for n in range(2):
            at = slots[f"gate_output_{m}_{n}"] * 4
            oracle = mxu0_target_oracle(a_fp8[m], w_fp8[n])
            if m == 1 and np.any(oracle[18:]):
                raise ValueError("padded M rows are not zero")
            value = oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
            outputs.append(value)
            expected[at : at + 2048] = value
            oracle_float[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = (oracle.astype(np.uint32) << 16).view(
                np.float32
            )
    if [digest(value) for value in outputs] != source_receipt["target_oracle_vmem_bytes_sha256"]:
        raise ValueError("independent MXU0 oracle differs from source receipt")

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected RTL revision differs")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled full resident gate subgroup did not halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed[0x800:] != expected[0x800:]:
            at = next(index for index in range(0x800, 1048576) if observed[index] != expected[index])
            raise ValueError(f"output, N896 weight bank, or VMEM guard differs at {at:#x}")
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["DmaExecutionUnit"]:
            raise ValueError("DMA was active")
        samples.append(
            {
                "cycles": core.cycle_count - start,
                "cycle_csr": core.arch_state.read_csrf(0xC00),
                "instret_csr": core.arch_state.read_csrf(0xC01),
                "unit_busy_cycles": busy,
                "full_vmem_sha256": digest(observed),
                "pack_scratch_sha256": digest(observed[:0x800]),
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("two full resident gate model runs differ")
    delta = np.abs(oracle_float[:50] - source_fp32)
    receipt = {
        "schema": "merlin.smolvla_gate_full_phase_p0g0_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "model_source": model_source_identity(args),
        "compiler_receipt_sha256": digest(compile_path.read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "virtual_sha256": compiled["virtual_sha256"],
        "full_vmem_bytes": 1048576,
        "private_pack_scratch": [0, 2048],
        "verified_external_vmem": [2048, 1048576],
        "phase_upload_weight_bytes": 659456,
        "phase_upload_weight_sha256": digest(w_fp8.tobytes()),
        "persistent_output_bytes": 262144,
        "output_initial_fill_hex": "a5",
        "exact_target_oracle": True,
        "zero_dma": True,
        "samples": samples,
        "valid_macs": 50 * 64 * 720,
        "valid_mac_per_cycle": 50 * 64 * 720 / samples[0]["cycles"],
        "source_fp32_mean_absolute_error": float(delta.mean()),
        "source_fp32_max_absolute_error": float(delta.max()),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"cycles": samples[0]["cycles"], "valid_mac_per_cycle": receipt["valid_mac_per_cycle"]}))


if __name__ == "__main__":
    main()
