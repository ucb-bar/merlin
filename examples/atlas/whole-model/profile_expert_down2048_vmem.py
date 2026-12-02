#!/usr/bin/env python3
"""Model-check a complete K2048 pretrained SmolVLA down M32/N32 tile.

The source-observed down activation and TorchAO FP8 weights are staged in
VMEM. BF16-to-FP8 pack, all 64 MXU0 panels, and final E8M0 restoration run
on modeled Atlas. This does not connect the upstream gate/SiLU/up path.
"""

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

from profile_patch768_vmem import Program


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class UntimedProgram(Program):
    """Same dataflow without manual stalls; preserve the RTL branch slot."""

    def delay(self, cycles: int) -> None:
        del cycles


def generate(activation_code: int, factor_bits: int, *, timed: bool = True) -> str:
    p = Program() if timed else UntimedProgram()
    p.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    p.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    p.op("scalar_load", f'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = {activation_code} : i32')
    p.op("vli", f'mode = "all", dst = 8 : i32, immediate = {factor_bits} : i32')
    p.addi(6, 0, 1024)  # BF16 activation panels, byte address 0x1000
    p.lui(7, 9)
    p.addi(7, 7, -2048)  # FP8 weight panels, byte address 0x22000
    p.lui(9, 13)
    p.addi(9, 9, -1024)  # BF16 result, byte address 0x33000

    def panel(accumulate: bool) -> None:
        p.op("vload", 'dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        p.delay(64)
        p.addi(6, 6, 256)
        p.op("vload", 'dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        p.delay(64)
        p.addi(6, 6, 256)
        p.op("vload", 'dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        p.delay(64)
        p.addi(7, 7, 256)
        p.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
        p.delay(64)
        p.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        p.delay(128)
        p.op(
            "mxu_matmul",
            f"unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = {str(accumulate).lower()}",
        )
        p.delay(160)

    panel(False)
    p.addi(18, 0, 1)
    p.addi(19, 0, 64)
    p.mark("remaining_k")
    panel(True)
    p.addi(18, 18, 1)
    p.branch(18, 19, "remaining_k")
    p.op("mxu_pop", 'format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32')
    p.delay(64)
    p.op("vpu_binary", 'kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32')
    p.delay(128)
    p.op("vstore", 'src = 10 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.addi(9, 9, 256)
    p.op("vstore", 'src = 11 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
    p.delay(64)
    p.op("csr", 'kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32')
    p.op("csr", 'kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32')
    p.op("alu_reg", 'kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32')
    p.op("alu_reg", 'kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32')
    p.op("csr", 'kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32')
    p.op("csr", 'kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32')
    p.op("trap", 'kind = "ecall"')
    return p.render().replace(
        "Complete one 32x32x768 SmolVLA patch Conv2d tile", "Complete one 32x32x2048 SmolVLA down projection tile"
    )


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
    parser.add_argument(
        "--machine-source",
        type=Path,
        help="already scheduled machine stream to model-check instead of the conservative generator",
    )
    parser.add_argument(
        "--resident-virtual-abi",
        type=Path,
        help="stage the compiled pinned-slot virtual program's BF16/FP8 source inputs",
    )
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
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
        receipt["schema"] != "smolvla.atlas_expert_projection_tile.v1"
        or not receipt["module"].endswith(".down_proj")
        or receipt["tile_mnk"] != [32, 32, 2048]
        or receipt["k_panels"] != 64
        or receipt["bias_present"]
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pretrained down fixture")
    with np.load(args.fixture, allow_pickle=False) as z:
        arrays = {name: z[name].copy() for name in z.files}
    for name, array in arrays.items():
        recorded = receipt["arrays"][name]
        if list(array.shape) != recorded["shape"] or sha(array.tobytes()) != recorded["sha256"]:
            raise ValueError(f"source fixture {name} differs")
    a_bf16 = arrays["source_activation_bf16_words"]
    a_fp8 = arrays["activation_fp8"]
    w_fp8 = arrays["weight_fp8"]
    if a_bf16.shape != (64, 32, 32) or a_fp8.shape != (64, 32, 32) or w_fp8.shape != (64, 32, 32):
        raise ValueError("wrong source-derived panel dimensions")
    exponent = receipt["activation_e8m0_code"] + receipt["weight_e8m0_code"] - 254
    factor = torch.tensor(2.0**exponent, dtype=torch.bfloat16)
    factor_bits = int(factor.view(torch.int16).item()) & 0xFFFF
    source = (
        args.machine_source.read_text()
        if args.machine_source
        else generate(receipt["activation_e8m0_code"], factor_bits)
    )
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
    operation_counts = Counter(row["operation"] for row in program["instructions"])
    if len(image) > 65536 or len(image) != 4 * len(program["instructions"]):
        raise ValueError("IMEM size or instruction count failed")
    if any(row["operation"].startswith("atlas.dma") for row in program["instructions"]):
        raise ValueError("down tile contains DMA")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Atlas compiler source must be a clean pinned revision")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    identity = model_source_identity(args)

    # Independent selected RTL ordered FMA oracle, not the TorchAO float sum.
    acc = np.zeros((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(64):
                for k in range(32):
                    value = fma_bits(int(a_fp8[panel, row, k]), int(w_fp8[panel, col, k]), value)
            acc[row, col] = value
    acc_tensor = torch.from_numpy(acc.view(np.int16).copy()).view(torch.bfloat16)
    scaled = RtlNumerics.mul(acc_tensor, factor.expand_as(acc_tensor))
    result_words = scaled.view(torch.int16).numpy().view(np.uint16).copy()
    physical_output = pack_bf16_pair_halves(result_words.astype("<u2").tobytes())
    source_delta = np.abs(scaled.float().numpy() - arrays["source_output_float32"])
    gate = torch.from_numpy(arrays["source_gate_output_float32"]).to(torch.bfloat16)
    up = torch.from_numpy(arrays["source_up_output_float32"]).to(torch.bfloat16)
    half = torch.full_like(gate, 0.5)
    one = torch.ones_like(gate)
    gate_half = RtlNumerics.mul(gate, half)
    tanh_half = RtlNumerics.unary("tanh", gate_half)
    silu = RtlNumerics.mul(gate_half, RtlNumerics.add(one, tanh_half))
    connected_candidate = RtlNumerics.mul(silu, up)
    source_down_bf16 = torch.from_numpy(a_bf16.transpose(1, 0, 2).reshape(32, 2048).view(np.int16).copy()).view(
        torch.bfloat16
    )
    silu_delta = (connected_candidate.float() - source_down_bf16.float()).abs()

    abi = json.loads(args.resident_virtual_abi.read_text()) if args.resident_virtual_abi else None
    if abi:
        if (
            abi["schema"] != "merlin.smolvla_expert_down_virtual_abi.v1"
            or abi["mode"] != "resident"
            or abi["panel_count"] != 64
            or abi["fixture_sha256"] != receipt["fixture_sha256"]
            or abi["vmem_staged_bytes"] != 198656
        ):
            raise ValueError("wrong complete-K resident virtual ABI")
        base, end = 0x83FFC, abi["vmem_address_end_exclusive"] + 4
        output_byte = abi["output_byte"]
    else:
        base, end = 0x0FFC, 0x33804
        output_byte = 0x33000
    initial = bytearray((i * 13 + 71) % 256 for i in range(end - base))
    if abi:
        for panel, placement in enumerate(abi["input_panels"]):
            if panel != placement["panel"]:
                raise ValueError("resident ABI panel order differs")
            activation_physical = pack_bf16_pair_halves(a_bf16[panel].astype("<u2").tobytes())
            weight_raw = w_fp8[panel].tobytes()
            if (
                sha(activation_physical) != placement["activation_physical_sha256"]
                or sha(weight_raw) != placement["weight_sha256"]
            ):
                raise ValueError("resident source panel hash differs")
            a_byte, w_byte = placement["activation_byte"], placement["weight_byte"]
            initial[a_byte - base : a_byte - base + 2048] = activation_physical
            initial[w_byte - base : w_byte - base + 1024] = weight_raw
    else:
        initial[0x1000 - base : 0x21000 - base] = a_bf16.astype("<u2").tobytes()
        initial[0x22000 - base : 0x32000 - base] = w_fp8.tobytes()
    initial[output_byte - base : output_byte - base + 2048] = b"\xa5" * 2048
    reference = bytearray(initial)
    reference[output_byte - base : output_byte - base + 2048] = physical_output
    expected_full_vmem = bytearray(b"\xcd" * 1048576)
    expected_full_vmem[base:end] = reference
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
        csr_cycle_start = core.arch_state.read_csrf(0xC00)
        csr_instruction_start = core.arch_state.read_csrf(0xC01)
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 300000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("down tile did not halt and drain")
        csr_cycle_delta = (core.arch_state.read_csrf(0xC00) - csr_cycle_start) & 0xFFFFFFFF
        csr_instruction_delta = (core.arch_state.read_csrf(0xC01) - csr_instruction_start) & 0xFFFFFFFF
        core.stop()
        observed_full_vmem = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        if observed_full_vmem != expected_full_vmem:
            first = next(
                i
                for i, (got, want) in enumerate(zip(observed_full_vmem, expected_full_vmem, strict=True))
                if got != want
            )
            raise ValueError(
                f"down tile differs at VMEM {first:#x}: got {observed_full_vmem[first : first + 16].hex()} wanted {expected_full_vmem[first : first + 16].hex()}"
            )
        if not abi and bytes(core.arch_state.read_mrf_u8(2).numpy().tobytes()) != a_fp8[-1].tobytes():
            raise ValueError("last on-device BF16-to-FP8 pack differs from TorchAO")
        mxu = next(unit for unit in core.exus if type(unit).__name__ == "MatrixExecutionUnitSystolic")
        vpu = next(unit for unit in core.exus if type(unit).__name__ == "VectorExecutionUnit")
        if not abi and (mxu.total_instructions != 129 or vpu.total_instructions != 66):
            raise ValueError(f"MXU/VPU command counts differ: {mxu.total_instructions}, {vpu.total_instructions}")
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        if busy["DmaExecutionUnit"] or dma.busy_cycles:
            raise ValueError("DMA was active")
        cycles = core.cycle_count - start
        if not 0 <= cycles - csr_cycle_delta <= 2 or csr_instruction_delta <= 0:
            raise ValueError(
                f"model cycle/instruction CSRs do not match complete interval: cycles={cycles}, cycle_csr={csr_cycle_delta}, instruction_csr={csr_instruction_delta}"
            )
        samples.append(
            {
                "cycles": cycles,
                "cycle_csr_delta": csr_cycle_delta,
                "instruction_csr_delta": csr_instruction_delta,
                "cycle_counter_tail_gap": cycles - csr_cycle_delta,
                "published_cycle_csr_delta": core.arch_state.read_csrf(0xC10) if not abi else None,
                "published_instruction_csr_delta": core.arch_state.read_csrf(0xC11) if not abi else None,
                "unit_busy_cycles": busy,
                "mxu0_busy_duty": busy["MatrixExecutionUnitSystolic"] / cycles,
                "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                "useful_macs": 32 * 32 * 2048,
                "useful_macs_per_cycle": 32 * 32 * 2048 / cycles,
                "useful_macs_per_mxu0_busy_cycle": 32 * 32 * 2048 / busy["MatrixExecutionUnitSystolic"],
                "output_sha256": sha(physical_output),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    result = {
        "schema": "merlin.smolvla_expert_down2048_vmem_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "checkpoint": receipt["checkpoint"],
        "source_module": receipt["module"],
        "atlas_compiler_revision": atlas_revision,
        "selected_variant_inventory_sha256": sha(
            (args.atlas_source / "docs/selected-variant-inventory.json").read_bytes()
        ),
        "fixture_sha256": receipt["fixture_sha256"],
        "program_sha256": sha(image),
        "source_sha256": sha(source.encode()),
        "program_bytes": len(image),
        "imem_capacity_bytes": 65536,
        "vmem_address_end_exclusive": end - 4,
        "vmem_capacity_bytes": 1048576,
        "vmem_staged_bytes": 131072 + 65536 + 2048,
        "memory_check": "every byte of the conservative 1 MiB VMEM budget, including all unstaged bytes and guards",
        "program_origin": ("registered Atlas virtual compiler resident VMEM" if abi else "hand machine source"),
        "resident_virtual_abi_sha256": sha(args.resident_virtual_abi.read_bytes()) if abi else None,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "tile_mnk": [32, 32, 2048],
        "operation_counts": dict(sorted(operation_counts.items())),
        "engine_busy_note": "MXU0 busy includes FP8 pack relayout and weight/accumulator commands; only mxu_matmul contributes useful MACs",
        "restoration_exponent": exponent,
        "numerical_oracle": "independent selected RTL fma_bits 2048 ordered updates plus RTL VPU BF16 mul",
        "activation_origin": "offline source-observed down input staged in VMEM; device-resident upstream path unconnected",
        "silu_gate_up_candidate": {
            "status": "selected RTL LUT numerical policy only; no connected Atlas execution",
            "formula": "mul(mul(gate_BF16,0.5),add(1,tanh(mul(gate_BF16,0.5)))) then mul(up_BF16)",
            "selected_rtl_tanh_table": "npu_model/configs/data/tanh.bin.gz; exhaustive BF16 table",
            "difference_from_source_down_bf16": {
                "mean_absolute": float(silu_delta.mean()),
                "max_absolute": float(silu_delta.max()),
                "different_bf16_words": int(
                    torch.count_nonzero(connected_candidate.view(torch.int16) != source_down_bf16.view(torch.int16))
                ),
            },
        },
        "rtl_tile_drift_from_source": {
            "mean_absolute": float(source_delta.mean()),
            "max_absolute": float(source_delta.max()),
            "source_max_absolute": float(np.abs(arrays["source_output_float32"]).max()),
        },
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
