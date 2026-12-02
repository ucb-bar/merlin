#!/usr/bin/env python3
"""Verify a hand-scheduled, VMEM-only partial SmolVLA patch Conv2d MXU0 -> VPU image in npu_model.

This checks the exact partial K-panel BF16 output, full touched VMEM window,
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


def make_strip_gather_source(base: str, *, second_panel: bool = False) -> str:
    """Prepend 512 VMEM word copies: [2, 512] strip -> [32, 32] panel.

    Each 32-byte image chunk holds 16 BF16 pixels. Destination interleaves
    one chunk from each scanline for every horizontal patch. Addresses fit
    signed 12-bit scalar load/store offsets from 0x3000 and 0x1000.
    """
    rows = [line.strip() for line in base.splitlines() if line.strip().startswith("%s")]
    if len(rows) != 43 or '"atlas.start"' not in rows[0] or '"atlas.trap"' not in rows[-1]:
        raise ValueError("base patch machine stream changed")
    lines = [
        "// Device-resident BF16 strip gather followed by partial K32 patch MXU0 tile.",
        "module {",
        '  %s0 = "atlas.start"() : () -> !atlas.state',
    ]
    serial = 0

    def op(name: str, attrs: str) -> None:
        nonlocal serial
        serial += 1
        lines.append(f'  %s{serial} = "atlas.{name}"(%s{serial - 1}) {{{attrs}}} : (!atlas.state) -> !atlas.state')

    for index, row in enumerate(rows[1:], start=1):
        name = row.split('"')[1].removeprefix("atlas.")
        attrs = row.split(" {", 1)[1].split("} : ", 1)[0]
        op(name, attrs)
        if index == 2:
            op("upper", 'kind = "lui", dst = 10 : i32, immediate = 3 : i32')
            op("upper", 'kind = "lui", dst = 11 : i32, immediate = 1 : i32')
            for patch in range(32):
                for scanline in range(2):
                    for word in range(8):
                        src = scanline * 1024 + patch * 32 + word * 4
                        dst = patch * 64 + scanline * 32 + word * 4
                        op("scalar_load", f'kind = "lw", dst = 16 : i32, base = 10 : i32, offset = {src} : i32')
                        op("delay", "cycles = 4 : i32")
                        op("scalar_store", f'kind = "sw", src = 16 : i32, base = 11 : i32, offset = {dst} : i32')
        if index != 22 or not second_panel:
            continue
        # The first matmul has completed but has not been popped. Continue the
        # same MXU0 accumulator slot with the source K32:64 operands.
        op("upper", 'kind = "lui", dst = 10 : i32, immediate = 5 : i32')
        op("upper", 'kind = "lui", dst = 11 : i32, immediate = 4 : i32')
        for patch in range(32):
            for scanline in range(2):
                for word in range(8):
                    src = scanline * 1024 + patch * 32 + word * 4
                    dst = patch * 64 + scanline * 32 + word * 4
                    op("scalar_load", f'kind = "lw", dst = 16 : i32, base = 10 : i32, offset = {src} : i32')
                    op("delay", "cycles = 4 : i32")
                    op("scalar_store", f'kind = "sw", src = 16 : i32, base = 11 : i32, offset = {dst} : i32')
        # VLOAD/VSTORE bases are word addresses; VMEM 0x4000 is GPR 0x1000.
        op("upper", 'kind = "lui", dst = 6 : i32, immediate = 1 : i32')
        op("vload", 'dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        op("delay", "cycles = 64 : i32")
        op("alu_imm", 'kind = "addi", dst = 7 : i32, src = 6 : i32, immediate = 256 : i32')
        op("vload", 'dst = 1 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        op("delay", "cycles = 64 : i32")
        op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 120 : i32')
        op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        op("delay", "cycles = 128 : i32")
        op("upper", 'kind = "lui", dst = 8 : i32, immediate = 1 : i32')
        op("alu_imm", 'kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 768 : i32')
        op("vstore", 'src = 2 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"')
        op("delay", "cycles = 64 : i32")
        op("alu_imm", 'kind = "addi", dst = 7 : i32, src = 6 : i32, immediate = 512 : i32')
        op("vload", 'dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        op("delay", "cycles = 64 : i32")
        op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 1 : i32')
        op("delay", "cycles = 64 : i32")
        op("mxu_matmul", "unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 0 : i32, accumulate = true")
        op("delay", "cycles = 160 : i32")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--runtime-pack", action="store_true", help="pack BF16 activation on Atlas before MXU0")
    parser.add_argument("--with-gather", action="store_true", help="gather the 2x512 BF16 image strip on Atlas")
    parser.add_argument(
        "--with-second-panel", action="store_true", help="continue the MXU0 accumulator with source K32:64"
    )
    parser.add_argument("--generated-mlir", type=Path, help="task-local path for the generated gather machine stream")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.runtime_pack:
        parser.error("the patch panel requires --runtime-pack")
    if args.with_gather and args.generated_mlir is None:
        parser.error("--with-gather requires a task-local --generated-mlir path")
    if args.with_second_panel and not args.with_gather:
        parser.error("--with-second-panel requires --with-gather")
    if args.out.exists():
        parser.error("output receipt must be fresh")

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
        receipt["schema"] != "smolvla.atlas_patch_panel.v1"
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["restoration_exponent"] != -18
        or (receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]) != (120, 116)
    ):
        raise ValueError("wrong pinned partial patch fixture or exponent")
    if sha(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("fixture NPZ hash differs")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        arrays = {key: panel[key].copy() for key in ("activation_fp8", "weight_fp8", "expected_bf16_words")}
        if args.runtime_pack:
            arrays["source_activation_bf16_words"] = panel["source_activation_bf16_words"].copy()
        if args.with_gather:
            arrays["image_strip_bf16_words"] = panel["image_strip_bf16_words"].copy()
        if args.with_second_panel:
            for key in (
                "second_activation_fp8",
                "second_weight_fp8",
                "second_source_activation_bf16_words",
                "second_image_strip_bf16_words",
                "expected_k64_bf16_words",
            ):
                arrays[key] = panel[key].copy()
    for key in ("activation_fp8", "weight_fp8", "expected_bf16_words"):
        array = arrays[key]
        if array.shape != (32, 32) or sha(array.tobytes()) != receipt["arrays"][key]["sha256"]:
            raise ValueError(f"{key} differs from fixture receipt")
    expected_key = "expected_k64_bf16_words" if args.with_second_panel else "expected_bf16_words"
    expected = arrays[expected_key].reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    if args.runtime_pack and (
        arrays["source_activation_bf16_words"].shape != (32, 32)
        or arrays["source_activation_bf16_words"].dtype != np.dtype("uint16")
    ):
        raise ValueError("runtime activation source must be 32x32 BF16 words")
    source = Path(__file__).with_name(
        "patch32_runtime_pack_vmem.mlir" if args.runtime_pack else "gate32_scaled_vmem.mlir"
    )
    if args.with_gather:
        if arrays["image_strip_bf16_words"].shape != (2, 512):
            raise ValueError("source strip must be two complete BF16 image scanlines")
        strip = arrays["image_strip_bf16_words"]
        gathered = strip.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
        if not np.array_equal(gathered, arrays["source_activation_bf16_words"]):
            raise ValueError("strip does not reconstruct the pretrained patch panel")
        source = args.generated_mlir
        if source.exists():
            parser.error("generated MLIR path must be fresh")
        source.write_text(
            make_strip_gather_source(
                Path(__file__).with_name("patch32_runtime_pack_vmem.mlir").read_text(),
                second_panel=args.with_second_panel,
            )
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
    if any(row["operation"].startswith("atlas.dma") for row in program["instructions"]):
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
    window = (
        (0x4808 if args.with_second_panel else 0x2808)
        if args.with_gather
        else (0x1808 if args.runtime_pack else 0x1008)
    )
    weight_offset = 0x804 if args.runtime_pack else 0x404
    output_offset = 0xC04 if args.runtime_pack else 0x804
    packed_offset = 0x1404 if args.runtime_pack else None
    initial = bytearray((index * 13 + 71) % 256 for index in range(window))
    activation = (
        arrays["source_activation_bf16_words"].astype("<u2").tobytes()
        if args.runtime_pack
        else arrays["activation_fp8"].tobytes()
    )
    if args.with_gather:
        initial[4 : 4 + len(activation)] = b"\xa5" * len(activation)
        initial[0x2004 : 0x2004 + 2048] = strip.astype("<u2").tobytes()
    else:
        initial[4 : 4 + len(activation)] = activation
    initial[weight_offset : weight_offset + 1024] = arrays["weight_fp8"].tobytes()
    initial[output_offset : output_offset + 2048] = b"\xa5" * 2048
    reference = bytearray(initial)
    if args.with_gather:
        reference[4 : 4 + len(activation)] = activation
    reference[output_offset : output_offset + 2048] = expected
    if packed_offset is not None:
        initial[packed_offset : packed_offset + 1024] = b"\xa5" * 1024
        reference[packed_offset : packed_offset + 1024] = arrays["activation_fp8"].tobytes()
    if args.with_second_panel:
        second_strip = arrays["second_image_strip_bf16_words"]
        second_panel = arrays["second_source_activation_bf16_words"]
        second_weight = arrays["second_weight_fp8"]
        second_packed = arrays["second_activation_fp8"]
        if any(
            value.shape != (32, 32) for value in (second_panel, second_weight, second_packed)
        ) or second_strip.shape != (2, 512):
            raise ValueError("second source panel geometry differs")
        if not np.array_equal(second_strip.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32), second_panel):
            raise ValueError("second strip does not reconstruct source K32:64 panel")
        for key, value in (
            ("second_image_strip_bf16_words", second_strip),
            ("second_source_activation_bf16_words", second_panel),
            ("second_weight_fp8", second_weight),
            ("second_activation_fp8", second_packed),
            ("expected_k64_bf16_words", arrays["expected_k64_bf16_words"]),
        ):
            if sha(value.tobytes()) != receipt["arrays"][key]["sha256"]:
                raise ValueError(f"{key} differs from fixture receipt")
        initial[0x3004 : 0x3004 + 2048] = b"\xa5" * 2048
        initial[0x3804 : 0x3804 + 1024] = second_weight.tobytes()
        initial[0x3C04 : 0x3C04 + 1024] = b"\xa5" * 1024
        initial[0x4004 : 0x4004 + 2048] = second_strip.astype("<u2").tobytes()
        reference[0x3004 : 0x3004 + 2048] = second_panel.astype("<u2").tobytes()
        reference[0x3804 : 0x3804 + 1024] = second_weight.tobytes()
        reference[0x3C04 : 0x3C04 + 1024] = second_packed.tobytes()
        reference[0x4004 : 0x4004 + 2048] = second_strip.astype("<u2").tobytes()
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
            second_details = ""
            if args.with_second_panel:
                second_details = (
                    f" second_panel_exact={observed[0x3004:0x3804] == reference[0x3004:0x3804]}"
                    f" second_weight_exact={observed[0x3804:0x3C04] == reference[0x3804:0x3C04]}"
                    f" second_pack_exact={observed[0x3C04:0x4004] == reference[0x3C04:0x4004]}"
                    f" second_pack_head={observed[0x3C04:0x3C14].hex()}"
                    f" expected_pack_head={reference[0x3C04:0x3C14].hex()}"
                )
            raise ValueError(
                f"output, input or guard differs at VMEM {0x0FFC + first:#x}: "
                f"actual={observed[first : first + 16].hex()} expected={reference[first : first + 16].hex()}"
                + second_details
            )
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
                **({"gathered_panel_sha256": sha(observed[4 : 4 + 2048])} if args.with_gather else {}),
                **(
                    {
                        "second_gathered_panel_sha256": sha(observed[0x3004:0x3804]),
                        "second_packed_activation_sha256": sha(observed[0x3C04:0x4004]),
                    }
                    if args.with_second_panel
                    else {}
                ),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    result = {
        "schema": (
            "merlin.patch32_two_panel_gather_vmem_model.v1"
            if args.with_second_panel
            else "merlin.patch32_gather_vmem_model.v1"
            if args.with_gather
            else "merlin.patch32_runtime_pack_vmem_model.v1"
        ),
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "provenance": "hand_scheduled_machine_mlir_not_merlin_native_binding",
        "source_sha256": sha(source.read_bytes()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "fixture_sha256": receipt["fixture_sha256"],
        "expected_bf16_sha256": receipt["arrays"][expected_key]["sha256"],
        **(
            {
                "expected_packed_activation_sha256": receipt["arrays"]["activation_fp8"]["sha256"],
                "source_activation_bf16_sha256": sha(activation),
            }
            if args.runtime_pack
            else {}
        ),
        "model_source": identity,
        "vmem_window_bytes": (18432 if args.with_second_panel else 10240)
        if args.with_gather
        else (6144 if args.runtime_pack else 4096),
        "vmem_allocated_bytes": (14336 if args.with_second_panel else 8192) if args.with_gather else 6144,
        "vmem_guard_bytes": 8,
        "vmem_base_address": 4096,
        "vmem_end_exclusive": (22528 if args.with_second_panel else 14336) if args.with_gather else 10240,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "patch_gather_compiled": args.with_gather,
        "patch_gather_strategy": "512 scalar LW/SW VMEM word copies per K32 panel" if args.with_gather else None,
        "second_k_panel_accumulated": args.with_second_panel,
        "bias_compiled": False,
        "reduction_k_covered": [0, 64] if args.with_second_panel else [0, 32],
        "reduction_k_total": 768,
        "requires_dram": False,
        "correctness": (
            "exact on-device activation FP8 codes, partial K-panel BF16 output, inputs and guards; no DMA"
            if args.runtime_pack
            else "exact partial K-panel BF16 output, inputs and guards; no DMA"
        ),
        "samples": samples,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"program_sha256": result["program_sha256"], "cycles": [s["device_cycles"] for s in samples]}))


if __name__ == "__main__":
    main()
