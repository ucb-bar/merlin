#!/usr/bin/env python3
"""Verify one compiler-generated M50-padded/N64/K720 gate against four oracles."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

from atlas_bringup_gate import digest, mxu0_target_oracle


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
        parser.error("receipt output must be fresh")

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

    compiled_path = args.compiled_dir / "receipt.json"
    compiled = json.loads(compiled_path.read_text())
    source = compiled.get("source_receipt")
    if (
        compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or not isinstance(source, dict)
        or source.get("schema") != "merlin.smolvla_gate_m64n64_virtual_source.v1"
        or (source["logical_m"], source["padded_m"], source["n"], source["k"]) != (50, 64, 64, 720)
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
    ):
        raise ValueError("not the pinned four-output resident gate compile receipt")
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("binary hash or IMEM capacity differs")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        a_words = fixture["source_activation_bf16_words"].copy()
        a_fp8 = fixture["activation_fp8"].copy()
        w_fp8 = fixture["weight_fp8"][:2].copy()
        source_fp32 = fixture["source_output_float32"][:, :64].copy()
    if a_words.shape != (2, 23, 32, 32) or w_fp8.shape != (2, 23, 32, 32):
        raise ValueError("wrong M64/N64 source geometry")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padded input rows differ")
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2").tobytes()
    staged_w = [w_fp8[n].tobytes() for n in range(2)]
    if (
        digest(staged_a) != source["input_staging_sha256"]
        or [digest(row) for row in staged_w] != source["weight_staging_sha256"]
    ):
        raise ValueError("source staging hashes differ")
    oracles = [[mxu0_target_oracle(a_fp8[m], w_fp8[n]) for n in range(2)] for m in range(2)]
    if any(np.any(oracles[1][n][18:]) for n in range(2)):
        raise ValueError("M50 padded output rows are not zero")
    outputs = [
        oracles[m][n].reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes() for m in range(2) for n in range(2)
    ]
    if [digest(row) for row in outputs] != source["target_oracle_vmem_bytes_sha256"]:
        raise ValueError("independent target oracle hash differs")
    slots = source["slots_word"]
    first = min(slots.values()) * 4 - 4
    last = (slots["gate_output_1_1"] + 512) * 4 + 4
    initial = bytearray((index * 13 + 71) % 256 for index in range(last - first))
    for m in range(2):
        for panel in range(23):
            at = slots[f"activation_{m}_{panel}"] * 4 - first
            source_at = (m * 23 + panel) * 2048
            initial[at : at + 2048] = staged_a[source_at : source_at + 2048]
    for n in range(2):
        for panel in range(23):
            at = slots[f"weight_{n}_{panel}"] * 4 - first
            initial[at : at + 1024] = staged_w[n][panel * 1024 : (panel + 1) * 1024]
    expected = bytearray(initial)
    for m in range(2):
        for n in range(2):
            at = slots[f"gate_output_{m}_{n}"] * 4 - first
            initial[at : at + 2048] = b"\xa5" * 2048
            expected[at : at + 2048] = outputs[m * 2 + n]
    full_expected = bytearray(b"\xcd" * 1048576)
    full_expected[first:last] = expected

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected RTL differs")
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
        core.arch_state.write_vmem(first, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 300000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled M64/N64 gate failed to halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed != full_expected:
            mismatch = next(i for i, (got, want) in enumerate(zip(observed, full_expected, strict=True)) if got != want)
            raise ValueError(f"compiled M64/N64 output, input or full-VMEM guard differs at {mismatch:#x}")
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["DmaExecutionUnit"]:
            raise ValueError("DMA was active")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr": core.arch_state.read_csrf(0xC00),
                "instruction_csr": core.arch_state.read_csrf(0xC01),
                "unit_busy_cycles": busy,
                "output_sha256": [
                    digest(observed[slots[f"gate_output_{m}_{n}"] * 4 : slots[f"gate_output_{m}_{n}"] * 4 + 2048])
                    for m in range(2)
                    for n in range(2)
                ],
                "full_vmem_sha256": digest(observed),
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("two compiled M64/N64 model runs differ")
    oracle_float = np.empty((64, 64), dtype=np.float32)
    for m in range(2):
        for n in range(2):
            oracle_float[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = (oracles[m][n].astype(np.uint32) << 16).view(
                np.float32
            )
    delta = np.abs(oracle_float[:50] - source_fp32)
    cycles = samples[0]["device_cycles"]
    useful_macs = 50 * 64 * 720
    receipt = {
        "schema": "merlin.smolvla_gate_m64n64_virtual_compiled_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "compiler_receipt_sha256": digest(compiled_path.read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "request_digest": source["request_digest"],
        "model_source": model_source_identity(args),
        "samples": samples,
        "exact_target_oracle": True,
        "valid_m_rows": [32, 18],
        "padded_m_rows": 14,
        "valid_useful_mac_count": useful_macs,
        "valid_useful_mac_per_cycle": useful_macs / cycles,
        "mxu0_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] / cycles,
        "mxu1_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitInner"] / cycles,
        "vpu_engine_busy_fraction": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / cycles,
        "source_fp32_mean_absolute_error": float(delta.mean()),
        "source_fp32_max_absolute_error": float(delta.max()),
        "checked_vmem_start": 0,
        "checked_vmem_end": 1048576,
        "requires_dram": False,
        "dma_bytes": 0,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"cycles": cycles, "valid_mac_per_cycle": useful_macs / cycles}))


if __name__ == "__main__":
    main()
