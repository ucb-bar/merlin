#!/usr/bin/env python3
"""Replay the compiled pretrained patch K768 tile on pinned RTL-numerics npu_model."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

from emit_patch768_virtual import digest, format_only_oracle, physical_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--raw-strip", action="store_true", help="stage the checked source image strip directly")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt output must be fresh")

    import numpy as np
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.configs.rtl_math import fma_bits
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    compiled = json.loads((args.compiled_dir / "receipt.json").read_text())
    source = compiled.get("source_receipt")
    if (
        compiled.get("schema") != "merlin.atlas_resident_virtual_compile.v1"
        or not isinstance(source, dict)
        or source.get("schema")
        != (
            "merlin.smolvla_patch768_raw_strip_source.v1"
            if args.raw_strip
            else "merlin.smolvla_patch768_virtual_source.v1"
        )
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
    ):
        raise ValueError("not the checked resident patch compiler result")
    profile_contract = compiled.get("kernel_cycle_profile")
    profiled = profile_contract is not None
    if profiled and (
        profile_contract.get("schema") != "atlas.dbg1_c00_delta32.v1"
        or "profile-kernel-cycles=true" not in compiled["compiler_pass"]
    ):
        raise ValueError("unknown kernel cycle profile contract")
    image = (args.compiled_dir / "program.bin").read_bytes()
    if digest(image) != compiled["program_sha256"] or len(image) > 65536:
        raise ValueError("compiled patch image differs or exceeds IMEM")
    if digest(args.fixture_npz.read_bytes()) != source["fixture_sha256"]:
        raise ValueError("pretrained patch source fixture hash differs")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        activation_bf16 = fixture["full_activation_bf16_words"].copy()
        raw_strip = fixture["full_image_strip_bf16_words"].copy()
        activation_fp8 = fixture["full_activation_fp8"].copy()
        weight_fp8 = fixture["full_weight_fp8"].copy()
        bias = fixture["bias_broadcast_bf16_words"].copy()
        expected_captured = fixture["expected_biased_bf16_words"].copy()
    if activation_bf16.shape != (24, 32, 32) or weight_fp8.shape != (24, 32, 32):
        raise ValueError("patch source tile shape differs")
    format_only_raw, format_only_biased = format_only_oracle(activation_fp8, weight_fp8, bias)
    if not np.array_equal(format_only_biased, expected_captured):
        raise ValueError("independent format-only oracle differs from source capture")
    acc_words = np.zeros((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(24):
                for k in range(32):
                    value = fma_bits(int(activation_fp8[panel, row, k]), int(weight_fp8[panel, col, k]), value)
            acc_words[row, col] = value
    acc_bf16 = torch.from_numpy(acc_words.view(np.int16).copy()).view(torch.bfloat16)
    factor = torch.tensor(2.0**-18, dtype=torch.bfloat16)
    restored = RtlNumerics.mul(acc_bf16, factor.expand_as(acc_bf16))
    bias_bf16 = torch.from_numpy(bias.view(np.int16).copy()).view(torch.bfloat16)
    target_words = RtlNumerics.add(restored, bias_bf16).view(torch.int16).numpy().view(np.uint16).copy()
    physical_panels = activation_bf16.reshape(24, 32, 2, 16).transpose(0, 2, 1, 3).astype("<u2").tobytes()
    if args.raw_strip:
        if raw_strip.shape != (3, 16, 512) or raw_strip.astype("<u2").tobytes() != physical_panels:
            raise ValueError("raw source strip is not all 24 physical activation panels")
        staged_a = raw_strip.astype("<u2").tobytes()
        if source["panel_alias_count"] != 24 or source["raw_strip_bytes"] != len(staged_a):
            raise ValueError("raw strip alias count or byte length differs")
        if [digest(staged_a[i * 2048 : (i + 1) * 2048]) for i in range(24)] != source["panel_alias_bytes_sha256"]:
            raise ValueError("source raw-strip panel alias hashes differ")
    else:
        staged_a = physical_panels
    staged_w = weight_fp8.tobytes()
    staged_bias = physical_bf16(bias)
    expected_output = physical_bf16(target_words)
    if (
        digest(staged_a) != source["raw_strip_staging_sha256" if args.raw_strip else "activation_staging_sha256"]
        or digest(staged_w) != source["weight_staging_sha256"]
        or digest(staged_bias) != source["bias_staging_sha256"]
        or digest(physical_bf16(format_only_raw)) != source["format_only_raw_sha256"]
        or digest(physical_bf16(format_only_biased)) != source["format_only_biased_sha256"]
    ):
        raise ValueError("patch staging or oracle bytes differ from semantic receipt")
    slots = source["slots_word"]
    first = min(slots.values()) * 4 - 4
    last = (slots["output"] + 512) * 4 + 4
    initial = bytearray((index * 13 + 71) % 256 for index in range(last - first))
    if args.raw_strip:
        raw_at = slots["activation_0"] * 4 - first
        if any(slots[f"activation_{panel}"] * 4 != slots["activation_0"] * 4 + panel * 2048 for panel in range(24)):
            raise ValueError("raw strip panel slots are not contiguous")
        initial[raw_at : raw_at + len(staged_a)] = staged_a
    for panel in range(24):
        w_at = slots[f"weight_{panel}"] * 4 - first
        if not args.raw_strip:
            a_at = slots[f"activation_{panel}"] * 4 - first
            initial[a_at : a_at + 2048] = staged_a[panel * 2048 : (panel + 1) * 2048]
        initial[w_at : w_at + 1024] = staged_w[panel * 1024 : (panel + 1) * 1024]
    bias_at = slots["bias"] * 4 - first
    out_at = slots["output"] * 4 - first
    initial[bias_at : bias_at + 2048] = staged_bias
    initial[out_at : out_at + 2048] = b"\xa5" * 2048
    expected = bytearray(b"\xcd" * 1048576)
    expected[first:last] = initial
    expected[slots["output"] * 4 : slots["output"] * 4 + 2048] = expected_output

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != compiled["selected_rtl_revision"]:
        raise ValueError("selected RTL differs from pinned model inventory")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    config = DefaultHardwareConfig()
    torch.set_num_threads(1)
    samples = []
    for seed in (317, 719):
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(first, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled patch image failed to halt and drain")
        core.stop()
        observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        if observed != expected:
            mismatch = next(i for i, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
            raise ValueError(
                f"compiled patch output or VMEM guard differs at {mismatch:#x}; "
                f"observed={observed[mismatch : mismatch + 16].hex()} "
                f"expected={expected[mismatch : mismatch + 16].hex()}"
            )
        busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        if busy["DmaExecutionUnit"]:
            raise ValueError("DMA was active")
        sample = {
            "cycles": core.cycle_count - start,
            "cycle_csr_delta": core.arch_state.read_csrf(0xC00),
            "instruction_csr_delta": core.arch_state.read_csrf(0xC01),
            "unit_busy_cycles": busy,
            "output_sha256": digest(observed[slots["output"] * 4 : slots["output"] * 4 + 2048]),
            "full_vmem_sha256": digest(observed),
        }
        if profiled:
            sample["kernel_cycle_delta32_dbg1"] = core.arch_state.read_csrf(0xC11)
            sample["completion_dbg0"] = core.arch_state.read_csrf(0xC10)
            if (
                sample["completion_dbg0"] != 1
                or sample["kernel_cycle_delta32_dbg1"] < 1
                or sample["kernel_cycle_delta32_dbg1"] > sample["cycles"]
            ):
                raise ValueError("profiled patch counters are inconsistent")
        samples.append(sample)
    if samples[0] != samples[1]:
        raise ValueError("two pinned patch runs differ")
    cycles = samples[0]["cycles"]
    receipt = {
        "schema": (
            "merlin.smolvla_patch768_raw_strip_compiled_model.v1"
            if args.raw_strip
            else "merlin.smolvla_patch768_resident_compiled_model.v1"
        ),
        "execution_tier": "registered_atlas_compile_and_pinned_npu_model",
        "board_runs": 0,
        "compiler_receipt_sha256": digest((args.compiled_dir / "receipt.json").read_bytes()),
        "program_sha256": compiled["program_sha256"],
        "request_digest": source["request_digest"],
        "model_source": model_source_identity(args),
        "model_init_seeds": [317, 719],
        "samples": samples,
        "useful_mac_count": 32 * 32 * 768,
        "useful_mac_per_cycle": 32 * 32 * 768 / cycles,
        "ordinary_rne_reference_difference_words": int(np.count_nonzero(target_words != format_only_biased)),
        "target_oracle": "separate scalar MXU0 fma_bits, then RTL BF16 VPU mul/add",
        "mxu0_engine_busy_fraction": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] / cycles,
        "vpu_engine_busy_fraction": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / cycles,
        "im2col_input": (
            "24 source-proven zero-copy BF16 raw-strip aliases; initial host strip selection/BF16 cast"
            if args.raw_strip
            else "source-captured BF16 panels; device gather not yet lowered"
        ),
        "requires_dram": False,
        "dma_bytes": 0,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
    }
    if profiled:
        receipt["kernel_cycle_profile"] = {
            "schema": "atlas.dbg1_c00_delta32.v1",
            "cycle_counter": "in-program C00 snapshot delta in DBG1/C11",
            "instret_counter": "C01 after ECALL (model excludes JTAG overhead)",
            "cycle_width_bits": 32,
            "board_measured": False,
        }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"cycles": cycles, "program_sha256": compiled["program_sha256"]}))


if __name__ == "__main__":
    main()
