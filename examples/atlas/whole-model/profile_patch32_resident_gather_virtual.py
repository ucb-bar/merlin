#!/usr/bin/env python3
"""Qualify source-derived Conv2d strip gather and K32 MXU0 via atlas-compile."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from emit_patch32_resident_gather_virtual import emit
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words
from profile_attention32_vmem import digest, model_instruction
from profile_attention_k32_masked_virtual import physical_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", required=True, type=Path)
    parser.add_argument("--fixture-receipt", required=True, type=Path)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    source = Path(__file__).with_name("patch32_resident_gather_virtual.mlir")
    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    receipt = json.loads(args.fixture_receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_patch_panel.v1"
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["activation_e8m0_code"] != 120
        or receipt["weight_e8m0_code"] != 116
        or receipt["restoration_exponent"] != -18
        or digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pinned patch32 fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        strip = f["image_strip_bf16_words"].copy()
        panel = f["source_activation_bf16_words"].copy()
        activation = f["activation_fp8"].copy()
        weight = f["weight_fp8"].copy()
        expected_words = f["expected_bf16_words"].copy()
    if (
        strip.shape != (2, 512)
        or panel.shape != (32, 32)
        or activation.shape != (32, 32)
        or weight.shape != (32, 32)
        or expected_words.shape != (32, 32)
    ):
        raise ValueError("source patch panel shape differs")
    if strip.astype("<u2").tobytes() != physical_bf16(panel):
        raise ValueError("source strip does not reconstruct physical BF16 panel")
    if not np.array_equal(bf16_to_e4m3_words(panel, 120), activation):
        raise ValueError("independent BF16 to E4M3 oracle differs from TorchAO")
    for name, array in (
        ("activation_fp8", activation),
        ("weight_fp8", weight),
        ("source_activation_bf16_words", panel),
        ("image_strip_bf16_words", strip),
        ("expected_bf16_words", expected_words),
    ):
        if digest(array.tobytes()) != receipt["arrays"][name]["sha256"]:
            raise ValueError(f"captured {name} hash differs")

    virtual_text = source.read_text()
    if virtual_text != emit(receipt, 135168):
        raise ValueError("virtual IR differs from the source-derived Merlin emitter")
    if "atlas.resident_vmem" not in virtual_text or 'kind = "raw"' not in virtual_text or "virtual_dma" in virtual_text:
        raise ValueError("wrong resident raw strip ABI")
    pipeline = subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", "--dump-pass-pipeline", str(source), "-o", os.devnull],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("not the registered Atlas virtual compiler")
    with TemporaryDirectory(dir=source.parents[4] / ".tmp") as temporary:
        machine = Path(temporary) / "patch32-gather-machine.mlir"
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", str(source), "-o", str(machine)],
            check=True,
        )
        machine_text = machine.read_text()
        if (
            "atlas.resident_vmem" not in machine_text
            or "external_inputs" not in machine_text
            or "slot_index_load" not in machine_text
            or "slot_index_store" not in machine_text
            or "atlas.input_dram_base" in machine_text
        ):
            raise ValueError("compiler lost resident source/index provenance")
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                str(machine),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        emitted = subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), str(machine)],
            text=True,
        )
        program = json.loads(
            subprocess.check_output(
                [str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)],
                text=True,
            )
        )
    image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
    operations = [row["operation"] for row in program["instructions"]]
    if len(image) >= 65536 or operations.count("atlas.mxu_matmul") != 1 or any("dma" in op for op in operations):
        raise ValueError("oversized program, wrong MXU count or DMA")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("selected RTL mismatch")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    model_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if (
        model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output(["git", "-C", str(args.model_root), "status", "--porcelain"])
        or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())
    ):
        raise ValueError("unpinned or dirty npu_model")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(atlas_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if subprocess.check_output(["git", "-C", str(atlas_root), "status", "--porcelain"]):
        raise ValueError("dirty Atlas compiler source")

    slots = {
        "strip": (135168 * 4, 2048),
        "panel": (135680 * 4, 2048),
        "weight": (136192 * 4, 1024),
        "packed": (136448 * 4, 1024),
        "output": (136704 * 4, 2048),
    }
    initial = bytearray(b"\xcd" * 1048576)
    strip_bytes = strip.astype("<u2").tobytes()
    panel_expected = physical_bf16(panel)
    output_expected = physical_bf16(expected_words)
    initial[slots["strip"][0] : slots["strip"][0] + 2048] = strip_bytes
    initial[slots["panel"][0] : slots["panel"][0] + 2048] = b"\xa5" * 2048
    initial[slots["weight"][0] : slots["weight"][0] + 1024] = weight.tobytes()
    initial[slots["packed"][0] : slots["packed"][0] + 1024] = b"\xa5" * 1024
    initial[slots["output"][0] : slots["output"][0] + 2048] = b"\xa5" * 2048
    expected_vmem = initial.copy()
    expected_vmem[slots["panel"][0] : slots["panel"][0] + 2048] = panel_expected
    expected_vmem[slots["packed"][0] : slots["packed"][0] + 1024] = activation.tobytes()
    expected_vmem[slots["output"][0] : slots["output"][0] + 2048] = output_expected

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config,
        numerics="rtl",
        randomize_init=True,
        init_seed=317,
    )
    samples, frozen, frozen_target = [], None, None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        busy_before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        csr_before = core.arch_state.read_csrf(0xC00), core.arch_state.read_csrf(0xC01)
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled gather did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        for name, expected in (
            ("strip", strip_bytes),
            ("panel", panel_expected),
            ("weight", weight.tobytes()),
            ("packed", activation.tobytes()),
            ("output", output_expected),
        ):
            address, size = slots[name]
            if observed[address : address + size] != expected:
                raise ValueError(f"compiled {name} differs from independent target")
        if observed != expected_vmem:
            raise ValueError("full 1 MiB VMEM differs from the exact target image")
        pack_scratch_changed = sum(a != b for a, b in zip(observed[0x20000:0x20800], initial[0x20000:0x20800]))
        busy = {
            type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if busy["DmaExecutionUnit"] or busy["MatrixExecutionUnitSystolic"] == 0 or busy["VectorExecutionUnit"] == 0:
            raise ValueError("DMA used or MXU0/VPU idle")
        sample = {
            "cycles": core.cycle_count - start,
            "cycle_csr_delta": core.arch_state.read_csrf(0xC00) - csr_before[0],
            "instruction_csr_delta": core.arch_state.read_csrf(0xC01) - csr_before[1],
            "busy_cycles": busy,
            "full_vmem_sha256": digest(observed),
            "gathered_bf16_sha256": digest(panel_expected),
            "packed_fp8_sha256": digest(activation.tobytes()),
            "partial_output_sha256": digest(output_expected),
            "pack_scratch_changed_bytes": pack_scratch_changed,
        }
        samples.append(sample)
        target = panel_expected + activation.tobytes() + output_expected
        if frozen is None:
            frozen, frozen_target = observed, target
        elif observed != frozen or target != frozen_target:
            raise ValueError("full VMEM or target differs across model runs")
    if samples[0] != samples[1]:
        raise ValueError("pinned model counters differ")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen exact target differs")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.patch32_resident_gather_virtual_model.v1",
        "execution_tier": "registered_atlas_compile_and_pinned_npu_model",
        "scope": "first source image-strip K32 patch panel, no bias or other K panels",
        "board_runs": 0,
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": digest(source.read_bytes()),
        "merlin_emitter_sha256": digest(Path(emit.__code__.co_filename).read_bytes()),
        "atlas_source_revision": atlas_revision,
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "target_sha256": digest(frozen_target),
        "target_layout": "gathered BF16[2048] || packed FP8[1024] || partial output BF16[2048]",
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_revision": model_revision,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "compiler_word_policy_limit": 2048,
        "resident_slots_bytes": slots,
        "pack_scratch_allowed_bytes": [0x20000, 0x20800],
        "requires_dram": False,
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "samples": samples,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"bytes": len(image), "cycles": samples[0]["cycles"], "output_sha256": digest(output_expected)}))


if __name__ == "__main__":
    main()
