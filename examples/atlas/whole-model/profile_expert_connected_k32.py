#!/usr/bin/env python3
"""Model-check connected pretrained gate/up K720 -> SiLU -> down K32 Atlas IR."""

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

import numpy as np
from generate_expert_connected_k32 import G_OUT_BASE, S_OUT_BASE, U_OUT_BASE, checked, sha


def model_weighted_dot(a: np.ndarray, w: np.ndarray, panels: int) -> np.ndarray:
    from npu_model.configs.rtl_math import fma_bits

    if a.shape != (panels, 32, 32) or w.shape != (panels, 32, 32):
        raise ValueError("wrong ordered MXU0 dot geometry")
    result = np.zeros((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(panels):
                for k in range(32):
                    value = fma_bits(int(a[panel, row, k]), int(w[panel, col, k]), value)
            result[row, col] = value
    return result


def bf16_from_words(words: np.ndarray):
    import torch

    return torch.from_numpy(words.view(np.int16).copy()).view(torch.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "gate-fixture",
        "gate-receipt",
        "up-fixture",
        "up-receipt",
        "down-fixture",
        "down-receipt",
        "abi",
        "virtual-source",
        "machine-source",
        "atlas-source",
        "atlas-bin",
        "model-root",
        "model-git-dir",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    gr, g = checked(args.gate_fixture, args.gate_receipt, ".gate_proj")
    ur, u = checked(args.up_fixture, args.up_receipt, ".up_proj")
    dr, d = checked(args.down_fixture, args.down_receipt, ".down_proj")
    abi = json.loads(args.abi.read_text())
    if (
        abi["schema"] != "merlin.smolvla_expert_connected_k32_virtual_abi.v1"
        or abi["virtual_sha256"] != sha(args.virtual_source.read_bytes())
        or abi["source_fixtures"]
        != {"gate": gr["fixture_sha256"], "up": ur["fixture_sha256"], "down": dr["fixture_sha256"]}
        or abi["vmem_staged_bytes"] != 103424
        or abi["output_scope"] != "M32/N32 partial down projection with only first K32 of K2048"
    ):
        raise ValueError("wrong connected K32 virtual source or ABI")
    if not np.array_equal(g["source_activation_bf16_words"], u["source_activation_bf16_words"]):
        raise ValueError("gate and up must share the exact source activation")
    if (
        np.any(g["activation_fp8"][22, :, 16:])
        or np.any(g["weight_fp8"][22, :, 16:])
        or np.any(u["weight_fp8"][22, :, 16:])
    ):
        raise ValueError("K720 tail must be zero padded")
    factor = torch.tensor(2.0**-16, dtype=torch.bfloat16)
    gate_words = model_weighted_dot(g["activation_fp8"], g["weight_fp8"], 23)
    up_words = model_weighted_dot(u["activation_fp8"], u["weight_fp8"], 23)
    gate = RtlNumerics.mul(bf16_from_words(gate_words), factor.expand(32, 32))
    up = RtlNumerics.mul(bf16_from_words(up_words), factor.expand(32, 32))
    half, one = torch.full_like(gate, 0.5), torch.ones_like(gate)
    gate_half = RtlNumerics.mul(gate, half)
    tanh_half = RtlNumerics.unary("tanh", gate_half)
    silu = RtlNumerics.mul(gate_half, RtlNumerics.add(one, tanh_half))
    down_input = RtlNumerics.mul(silu, up)
    packed = RtlNumerics.to_fp8(down_input, 122).contiguous().view(torch.uint8).numpy().copy()
    down_input_words = down_input.contiguous().view(torch.int16).numpy().view(np.uint16).copy()
    independently_packed = np.fromiter(
        (pack_bf16_lane(int(word), 122) for word in down_input_words.flat), dtype=np.uint8, count=1024
    ).reshape(32, 32)
    if not np.array_equal(packed, independently_packed):
        raise ValueError("connected down activation pack differs from independent selected lane pack")
    down_words = model_weighted_dot(packed.reshape(1, 32, 32), d["weight_fp8"][:1], 1)
    down = RtlNumerics.mul(bf16_from_words(down_words), factor.expand(32, 32))
    expected_output = pack_bf16_pair_halves(
        down.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
    )

    def physical_bf16(tensor: torch.Tensor) -> bytes:
        return pack_bf16_pair_halves(
            tensor.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
        )

    intermediate_outputs = {
        "gate": physical_bf16(gate),
        "up": physical_bf16(up),
        "silu_times_up": physical_bf16(down_input),
    }
    source_down_input = bf16_from_words(d["source_activation_bf16_words"][0])
    source_partial_words = model_weighted_dot(d["activation_fp8"][:1], d["weight_fp8"][:1], 1)
    source_partial = RtlNumerics.mul(bf16_from_words(source_partial_words), factor.expand(32, 32))
    drift = lambda x, y: {
        "mean_absolute": float((x.float() - y.float()).abs().mean()),
        "max_absolute": float((x.float() - y.float()).abs().max()),
    }
    quality = {
        "gate_vs_source": drift(gate, torch.from_numpy(g["source_output_float32"])),
        "up_vs_source": drift(up, torch.from_numpy(u["source_output_float32"])),
        "down_input_vs_source_down_bf16": drift(down_input, source_down_input),
        "connected_partial_vs_source_input_quantized_partial": drift(down, source_partial),
    }

    subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            "--verify-atlas-timing",
            "--verify-atlas-generated-schedule",
            str(args.machine_source),
            "-o",
            os.devnull,
        ],
        check=True,
    )
    image = b"".join(
        struct.pack("<I", int(word, 16))
        for word in subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), str(args.machine_source)], text=True
        ).splitlines()
    )
    program = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(args.machine_source)], text=True
        )
    )
    ops = Counter(row["operation"] for row in program["instructions"])
    if (
        len(image) > 65536
        or len(image) != 4 * len(program["instructions"])
        or ops["atlas.dma"]
        or ops["atlas.dma_wait"]
        or ops["atlas.mxu_matmul"] != 47
        or ops["atlas.vpu_unary"] != 1
    ):
        raise ValueError("connected machine stream violates size, zero-DMA, or graph operation gate")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Atlas compiler source must be a clean pinned revision")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    identity = model_source_identity(args)

    vmem = bytearray(b"\xcd" * 1048576)
    input_bytes = {}
    for p in range(23):
        input_bytes[f"activation_{p}"] = pack_bf16_pair_halves(
            g["source_activation_bf16_words"][p].astype("<u2").tobytes()
        )
        input_bytes[f"gate_weight_{p}"] = g["weight_fp8"][p].tobytes()
        input_bytes[f"up_weight_{p}"] = u["weight_fp8"][p].tobytes()
    input_bytes["down_weight_0"] = d["weight_fp8"][0].tobytes()
    for entry in abi["inputs"]:
        raw = input_bytes[entry["name"]]
        if len(raw) != entry["bytes"] or sha(raw) != entry["sha256"]:
            raise ValueError(f"source stage {entry['name']} differs from ABI")
        vmem[entry["byte"] : entry["byte"] + entry["bytes"]] = raw
    output_byte = abi["output_byte"]
    vmem[output_byte : output_byte + 2048] = b"\xa5" * 2048
    if abi["intermediate_outputs"] != [
        {"name": "gate", "byte": G_OUT_BASE * 4, "bytes": 2048},
        {"name": "up", "byte": U_OUT_BASE * 4, "bytes": 2048},
        {"name": "silu_times_up", "byte": S_OUT_BASE * 4, "bytes": 2048},
    ]:
        raise ValueError("connected intermediate VMEM ABI differs")
    for entry in abi["intermediate_outputs"]:
        vmem[entry["byte"] : entry["byte"] + 2048] = b"\xa5" * 2048
    expected_vmem = bytearray(vmem)
    expected_vmem[output_byte : output_byte + 2048] = expected_output
    for entry in abi["intermediate_outputs"]:
        expected_vmem[entry["byte"] : entry["byte"] + 2048] = intermediate_outputs[entry["name"]]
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
        core.arch_state.write_vmem(0, 0, torch.frombuffer(vmem, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        c0 = core.arch_state.read_csrf(0xC00)
        i0 = core.arch_state.read_csrf(0xC01)
        while not core.is_finished() and core.cycle_count - start < 300000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("connected K32 model did not halt and drain")
        cdelta = (core.arch_state.read_csrf(0xC00) - c0) & 0xFFFFFFFF
        idelta = (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        if observed != expected_vmem:
            first = next(i for i, (x, y) in enumerate(zip(observed, expected_vmem, strict=True)) if x != y)
            raise ValueError(
                f"connected K32 differs at VMEM {first:#x}: actual {observed[first : first + 16].hex()} expected {expected_vmem[first : first + 16].hex()}"
            )
        cycles = core.cycle_count - start
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if cdelta != cycles or idelta <= 0 or busy["DmaExecutionUnit"]:
            raise ValueError("connected K32 counters or zero-DMA failed")
        samples.append(
            {
                "cycles": cycles,
                "cycle_csr_delta": cdelta,
                "instruction_csr_delta": idelta,
                "unit_busy_cycles": busy,
                "mxu0_busy_duty": busy["MatrixExecutionUnitSystolic"] / cycles,
                "vpu_busy_duty": busy["VectorExecutionUnit"] / cycles,
                "useful_macs": 2 * 32 * 32 * 720 + 32 * 32 * 32,
                "useful_macs_per_cycle": (2 * 32 * 32 * 720 + 32 * 32 * 32) / cycles,
                "output_sha256": sha(expected_output),
                "dma_bytes": 0,
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("connected K32 model repetitions differ")
    result = {
        "schema": "merlin.smolvla_expert_connected_k32_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "checkpoint": dr["checkpoint"],
        "source_fixtures": abi["source_fixtures"],
        "virtual_sha256": abi["virtual_sha256"],
        "abi_sha256": sha(args.abi.read_bytes()),
        "machine_source_sha256": sha(args.machine_source.read_bytes()),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "imem_capacity_bytes": 65536,
        "vmem_capacity_bytes": 1048576,
        "vmem_staged_bytes": abi["vmem_staged_bytes"],
        "vmem_address_end_exclusive": abi["vmem_address_end_exclusive"],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "host_numerical_intermediate_bytes": 0,
        "memory_check": "every byte of conservative 1 MiB VMEM, including all three intermediate outputs, final partial output, unstaged bytes and guards",
        "engine_busy_note": "MXU0 busy includes FP8 PACK relayout and weight/readout commands; only mxu_matmul contributes useful MACs",
        "weight_staging_policy": "immutable gate/up/down K32 source weights pre-staged in VMEM; no runtime upload in this milestone",
        "output_scope": abi["output_scope"],
        "full_down_k": 2048,
        "executed_down_k": 32,
        "numerical_oracle": "independent selected RTL 720+720+32 ordered MXU0 fma_bits per output element, RTL BF16 scaling and tanh LUT SiLU/mul, independent BF16-to-FP8 lane pack",
        "intermediate_output_sha256": {name: sha(raw) for name, raw in intermediate_outputs.items()},
        "quality": quality,
        "operation_counts": dict(sorted(ops.items())),
        "atlas_compiler_revision": atlas_revision,
        "selected_variant_inventory_sha256": sha(
            (args.atlas_source / "docs/selected-variant-inventory.json").read_bytes()
        ),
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
