#!/usr/bin/env python3
"""Generate and model-check one complete pretrained SmolVLA patch Conv2d output tile.

The source image strip, immutable TorchAO FP8 weights, and BF16 bias arrive
in VMEM. All 24 32x32 K-panel gathers and MXU0 updates, output scaling,
and bias addition execute on the modeled Atlas. No DMA or board connection.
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


class Program:
    def __init__(self) -> None:
        self.ops: list[tuple[str, str]] = [("start", "")]
        self.labels: dict[str, int] = {}

    def mark(self, label: str) -> None:
        if label in self.labels:
            raise ValueError(f"duplicate loop label {label}")
        self.labels[label] = len(self.ops)

    def op(self, name: str, attrs: str) -> None:
        self.ops.append((name, attrs))

    def addi(self, dst: int, src: int, imm: int) -> None:
        self.op("alu_imm", f'kind = "addi", dst = {dst} : i32, src = {src} : i32, immediate = {imm} : i32')

    def lui(self, dst: int, imm: int) -> None:
        self.op("upper", f'kind = "lui", dst = {dst} : i32, immediate = {imm} : i32')

    def delay(self, cycles: int) -> None:
        self.op("delay", f"cycles = {cycles} : i32")

    def branch(self, lhs: int, rhs: int, label: str) -> None:
        self.op("branch", f'kind = "blt", lhs = {lhs} : i32, rhs = {rhs} : i32, target = {label}')
        self.addi(0, 0, 0)  # selected RTL has one branch delay slot

    def render(self) -> str:
        lines = ["// Complete one 32x32x768 SmolVLA patch Conv2d tile; VMEM only, no DMA.", "module {"]
        for index, (name, attrs) in enumerate(self.ops):
            if index == 0:
                lines.append('  %s0 = "atlas.start"() : () -> !atlas.state')
                continue
            if name == "branch":
                label = attrs.split("target = ", 1)[1]
                if label not in self.labels:
                    raise ValueError(f"missing loop label {label}")
                attrs = attrs.split(", target = ", 1)[0] + f", offset_bytes = {2 * (self.labels[label] - index)} : i32"
            lines.append(f'  %s{index} = "atlas.{name}"(%s{index - 1}) {{{attrs}}} : (!atlas.state) -> !atlas.state')
        return "\n".join([*lines, "}", ""])


def emit_gather_and_dot(program: Program, *, label: str, accumulate: bool, gather_schedule: str) -> None:
    p = program
    p.addi(10, 26, 0)  # strip scanline 0, byte address
    p.addi(11, 10, 1024)  # strip scanline 1
    p.lui(12, 1)  # BF16 panel at VMEM 0x1000, byte address
    p.addi(13, 0, 0)  # patch index
    p.addi(14, 0, 32)
    p.mark(label)
    for word in range(8):
        offset = 4 * word
        if gather_schedule == "serial":
            p.op("scalar_load", f'kind = "lw", dst = 16 : i32, base = 10 : i32, offset = {offset} : i32')
            p.delay(4)
            p.op("scalar_store", f'kind = "sw", src = 16 : i32, base = 12 : i32, offset = {offset} : i32')
            p.op("scalar_load", f'kind = "lw", dst = 17 : i32, base = 11 : i32, offset = {offset} : i32')
            p.delay(4)
            p.op("scalar_store", f'kind = "sw", src = 17 : i32, base = 12 : i32, offset = {32 + offset} : i32')
        elif gather_schedule == "pipelined":
            # LW response writes back after three cycles. The independent
            # scanline load issues at that boundary; each store sees a value
            # that completed on the previous cycle.
            p.op("scalar_load", f'kind = "lw", dst = 16 : i32, base = 10 : i32, offset = {offset} : i32')
            p.delay(1)
            p.op("scalar_load", f'kind = "lw", dst = 17 : i32, base = 11 : i32, offset = {offset} : i32')
            p.op("scalar_store", f'kind = "sw", src = 16 : i32, base = 12 : i32, offset = {offset} : i32')
            p.delay(1)
            p.op("scalar_store", f'kind = "sw", src = 17 : i32, base = 12 : i32, offset = {32 + offset} : i32')
        else:
            raise ValueError(f"unknown gather schedule {gather_schedule}")
    p.addi(10, 10, 32)
    p.addi(11, 11, 32)
    p.addi(12, 12, 64)
    p.addi(13, 13, 1)
    p.branch(13, 14, label)
    p.addi(26, 11, 0)  # next two-scanline segment, 2048 B ahead
    p.op("vload", 'dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("vload", 'dst = 1 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
    p.delay(128)
    p.op("vload", 'dst = 4 : i32, base = 27 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
    p.delay(64)
    p.op(
        "mxu_matmul",
        f"unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = {str(accumulate).lower()}",
    )
    p.delay(160)
    p.addi(27, 27, 256)  # next 1024-byte immutable FP8 weight panel, word address


def generate(gather_schedule: str = "serial") -> str:
    p = Program()
    p.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    p.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    p.lui(26, 3)  # BF16 image strip at VMEM 0x3000, byte address
    p.lui(27, 4)  # FP8 weights at VMEM 0x10000, word address
    p.addi(6, 0, 1024)  # panel first 1 KiB, word address
    p.addi(7, 0, 1280)  # panel second 1 KiB, word address
    p.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 120 : i32')
    p.op("vli", 'mode = "all", dst = 8 : i32, immediate = 13952 : i32')  # BF16 2^-18
    p.delay(128)
    emit_gather_and_dot(p, label="first_patch", accumulate=False, gather_schedule=gather_schedule)
    p.addi(18, 0, 1)
    p.addi(19, 0, 24)
    p.mark("remaining_k")
    emit_gather_and_dot(p, label="next_patch", accumulate=True, gather_schedule=gather_schedule)
    p.addi(18, 18, 1)
    p.branch(18, 19, "remaining_k")
    p.op("mxu_pop", 'format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32')
    p.delay(64)
    p.op("vpu_binary", 'kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32')
    p.delay(128)
    p.lui(9, 6)  # BF16 bias broadcast at VMEM 0x18000, word address
    p.op("vload", 'dst = 12 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.addi(9, 9, 256)
    p.op("vload", 'dst = 13 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("vpu_binary", 'kind = "add", dst = 14 : i32, lhs = 10 : i32, rhs = 12 : i32')
    p.delay(128)
    p.addi(8, 0, 1792)  # BF16 output at VMEM 0x1C00, word address
    p.op("vstore", 'src = 14 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.addi(8, 8, 256)
    p.op("vstore", 'src = 15 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("csr", 'kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32')
    p.op("csr", 'kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32')
    p.op("alu_reg", 'kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32')
    p.op("alu_reg", 'kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32')
    p.op("csr", 'kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32')
    p.op("csr", 'kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32')
    p.op("trap", 'kind = "ecall"')
    return p.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixture",
        "receipt",
        "atlas-source",
        "atlas-bin",
        "model-root",
        "model-git-dir",
        "generated-mlir",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--gather-schedule", choices=("serial", "pipelined"), default="serial")
    args = parser.parse_args()
    if args.generated_mlir.exists() or args.out.exists():
        parser.error("output files must be fresh")

    import numpy as np
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.configs.rtl_math import fma_bits
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    receipt = json.loads(args.receipt.read_text())
    if (
        receipt.get("schema") != "smolvla.atlas_patch_panel.v1"
        or receipt.get("all_panel_flat_kernel_indices") != [0, 768]
        or receipt.get("target_domain") != "mxu0_capped"
        or (receipt.get("activation_e8m0_code"), receipt.get("weight_e8m0_code")) != (120, 116)
        or sha(args.fixture.read_bytes()) != receipt.get("fixture_sha256")
    ):
        raise ValueError("wrong pinned pretrained full patch tile fixture")
    with np.load(args.fixture, allow_pickle=False) as z:
        arrays = {key: z[key].copy() for key in z.files}
    for key in (
        "full_image_strip_bf16_words",
        "full_activation_bf16_words",
        "full_activation_fp8",
        "full_weight_fp8",
        "bias_broadcast_bf16_words",
        "expected_k768_bf16_words",
        "expected_biased_bf16_words",
    ):
        if sha(arrays[key].tobytes()) != receipt["arrays"][key]["sha256"]:
            raise ValueError(f"{key} differs from source fixture")
    if (
        arrays["full_image_strip_bf16_words"].shape != (3, 16, 512)
        or arrays["full_weight_fp8"].shape != (24, 32, 32)
        or arrays["expected_biased_bf16_words"].shape != (32, 32)
    ):
        raise ValueError("wrong full tile source geometry")
    source = generate(args.gather_schedule)
    args.generated_mlir.write_text(source)
    subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            str(args.generated_mlir),
            "-o",
            os.devnull,
        ],
        check=True,
    )
    words = subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), str(args.generated_mlir)], text=True
    ).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    program = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(args.generated_mlir)], text=True
        )
    )
    if len(image) > 65536 or len(image) != 4 * len(program["instructions"]):
        raise ValueError("program exceeds 64 KiB IMEM or word count differs")
    if any(row["operation"].startswith("atlas.dma") for row in program["instructions"]):
        raise ValueError("full tile program contains DMA")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    identity = model_source_identity(args)

    base, end = 0x0FFC, 0x18804
    initial = bytearray((i * 13 + 71) % 256 for i in range(end - base))
    strip = arrays["full_image_strip_bf16_words"].astype("<u2").tobytes()
    weights = arrays["full_weight_fp8"].tobytes()
    bias_logical = arrays["bias_broadcast_bf16_words"].astype("<u2").tobytes()
    bias_physical = pack_bf16_pair_halves(bias_logical)
    # Separate scalar RTL oracle: the systolic array's custom FMA and VPU's
    # truncating add differ slightly from an ordinary RNE BF16 dot plus bias.
    a = arrays["full_activation_fp8"]
    w = arrays["full_weight_fp8"]
    acc_words = np.zeros((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(24):
                for k in range(32):
                    value = fma_bits(int(a[panel, row, k]), int(w[panel, col, k]), value)
            acc_words[row, col] = value
    acc_bf16 = torch.from_numpy(acc_words.view(np.int16).copy()).view(torch.bfloat16)
    factor = torch.tensor(2.0 ** receipt["restoration_exponent"], dtype=torch.bfloat16)
    scaled = RtlNumerics.mul(acc_bf16, factor.expand_as(acc_bf16))
    bias_bf16 = torch.from_numpy(arrays["bias_broadcast_bf16_words"].view(np.int16).copy()).view(torch.bfloat16)
    expected_model = RtlNumerics.add(scaled, bias_bf16)
    model_words = expected_model.view(torch.int16).numpy().view(np.uint16).copy()
    output_logical = model_words.astype("<u2").tobytes()
    output_physical = pack_bf16_pair_halves(output_logical)
    fixture_rne_difference_words = int(np.count_nonzero(model_words != arrays["expected_biased_bf16_words"]))
    source_output = arrays["source_conv_f32"]
    rtl_delta = np.abs(expected_model.float().numpy() - source_output)
    rtl_drift = {
        "mean_absolute": float(rtl_delta.mean()),
        "max_absolute": float(rtl_delta.max()),
        "source_max_absolute": float(np.abs(source_output).max()),
    }
    initial[0x3000 - base : 0xF000 - base] = strip
    initial[0x10000 - base : 0x16000 - base] = weights
    initial[0x18000 - base : 0x18800 - base] = bias_physical
    initial[0x1000 - base : 0x1800 - base] = b"\xa5" * 2048
    initial[0x1C00 - base : 0x2400 - base] = b"\xa5" * 2048
    reference = bytearray(initial)
    last_panel = arrays["full_activation_bf16_words"][23].astype("<u2").tobytes()
    reference[0x1000 - base : 0x1800 - base] = last_panel
    reference[0x1C00 - base : 0x2400 - base] = output_physical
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
        core.arch_state.write_vmem(base, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 300000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("full tile model did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(base, 0, len(initial)).numpy().tobytes())
        if observed != reference:
            first = next(i for i, (x, y) in enumerate(zip(observed, reference, strict=True)) if x != y)
            raise ValueError(
                f"full tile differs at VMEM {base + first:#x}: "
                f"actual={observed[first : first + 16].hex()} expected={reference[first : first + 16].hex()}"
            )
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        if dma.busy_cycles or busy["DmaExecutionUnit"]:
            raise ValueError("full tile used DMA")
        cycles = core.cycle_count - start
        samples.append(
            {
                "cycles": cycles,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "unit_busy_cycles": busy,
                "mxu0_busy_duty": busy["MatrixExecutionUnitSystolic"] / cycles,
                "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                "useful_macs": 32 * 32 * 768,
                "useful_macs_per_cycle": (32 * 32 * 768) / cycles,
                "output_sha256": sha(output_physical),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("full tile model repetitions differ")
    result = {
        "schema": "merlin.smolvla_patch768_vmem_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "checkpoint": receipt["checkpoint"],
        "source_module": receipt["source_module"],
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": sha(source.encode()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "imem_capacity_bytes": 65536,
        "vmem_address_end_exclusive": end - 4,
        "vmem_capacity_bytes": 1048576,
        "vmem_staged_bytes": 49152 + 24576 + 2048 + 2048 + 2048,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "full_tile_mnk": [32, 32, 768],
        "source_full_conv_mnk": receipt["full_mnk"],
        "bias_policy": "BF16 source bias broadcast; VPU add after K768 MXU0 pop and E8M0 restoration",
        "gather_schedule": args.gather_schedule,
        "numerical_oracle": "separate scalar RTL fma_bits over all 768 K updates, then RTL BF16 VPU mul/add",
        "ordinary_rne_reference_difference_words": fixture_rne_difference_words,
        "full_tile_drift_from_source": receipt["full_tile_drift_from_source"],
        "rtl_full_tile_drift_from_source": rtl_drift,
        "model_source": identity,
        "samples": samples,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"program_bytes": len(image), "cycles": samples[0]["cycles"], "output_sha256": samples[0]["output_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
