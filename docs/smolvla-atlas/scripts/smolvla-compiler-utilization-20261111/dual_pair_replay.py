"""Bounded RTL-model check of a compiled dual-MXU two-hidden-tile probe."""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import torch
from atlas_mlir_native.layout import unpack_bf16_pair_halves
from generate_expert_connected_k32 import G_BASE, S_OUT_BASE, U_BASE, sha
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.hardware import Core
from npu_model.logging import Logger, LoggerConfig
from npu_model.software.program import InstantiableProgram
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction


def main():
    parser = argparse.ArgumentParser()
    for name in ("fixture", "program", "atlas-source", "comparison-state", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    with np.load(args.fixture, allow_pickle=False) as z:
        arrays = {name: z[name].copy() for name in z.files}
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    binary = args.program.read_bytes()
    decoded = decode_binary(inventory, binary)["instructions"]
    counts = {
        unit: sum(row["operation"] == "atlas.mxu_matmul" and row["fields"]["unit"] == unit for row in decoded)
        for unit in (0, 1)
    }
    print("matmuls", counts, flush=True)
    program = InstantiableProgram([model_instruction(row, inventory, isa) for row in decoded])
    activation = np.pad(arrays["activation_fp8"][:32], ((0, 0), (0, 16))).reshape(32, 23, 32).transpose(1, 0, 2).copy()
    gate = np.pad(arrays["gate_weight_fp8"][:64], ((0, 0), (0, 16))).reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    up = np.pad(arrays["up_weight_fp8"][:64], ((0, 0), (0, 16))).reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    cache = 0xC0800
    g1 = 0xC6400
    u1 = g1 + 23 * 1024
    initial = bytearray(1048576)
    initial[cache : cache + 23 * 1024] = activation.tobytes()
    for tile, gbase, ubase in ((0, G_BASE * 4, U_BASE * 4), (1, g1, u1)):
        initial[gbase : gbase + 23 * 1024] = gate[tile].tobytes()
        initial[ubase : ubase + 23 * 1024] = up[tile].tobytes()
    output_base = S_OUT_BASE * 4
    initial[output_base : output_base + 4096] = b"\xa5" * 4096
    comparison = args.comparison_state.read_bytes()
    want0 = comparison[output_base : output_base + 2048]
    want1 = comparison[output_base + 2048 : output_base + 4096]
    runs = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.load_program(program)
        core.ifu.reset()
        core._reset_s1()
        core.arch_state.pc = 0
        core.arch_state.halted = False
        core.arch_state.in_delay_slot = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 300000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise ValueError("probe did not halt/drain")
        post = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        out0 = post[output_base : output_base + 2048]
        out1 = post[output_base + 2048 : output_base + 4096]
        if out0 != want0:
            raise ValueError("MXU0 tile0 differs from independent single-unit baseline")
        val1 = (
            torch.frombuffer(bytearray(unpack_bf16_pair_halves(out1)), dtype=torch.bfloat16)
            .reshape(32, 32)
            .float()
            .numpy()
        )
        ref = arrays["product_fp32"][:32, 32:64]
        row = {
            "seed": seed,
            "program_cycles": core.cycle_count - start,
            "dbg1": core.arch_state.read_csrf(0xC11),
            "instret": core.arch_state.read_csrf(0xC01),
            "pre_sha256": sha(initial),
            "post_sha256": sha(post),
            "out0_sha256": sha(out0),
            "out1_sha256": sha(out1),
            "out1_diff_bytes_from_mxu0_baseline": sum(a != b for a, b in zip(out1, want1, strict=True)),
            "out1_torchao_mae": float(np.mean(np.abs(val1 - ref))),
            "out1_torchao_max_abs_error": float(np.max(np.abs(val1 - ref))),
            "unit_busy_cycles": {
                type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")
            },
        }
        runs.append(row)
        core.stop()
        print(seed, row["dbg1"], row["out1_torchao_mae"], flush=True)
    if runs[0] != {**runs[1], "seed": 317}:
        raise ValueError("two-seed dual-pair result differs")
    result = {
        "schema": "merlin.smolvla_dual_mxu_pair_probe.v1",
        "program_sha256": sha(binary),
        "fixture_sha256": sha(args.fixture.read_bytes()),
        "matmuls_by_unit": counts,
        "runs": runs,
        "reference_mxu0_tile1_sha256": sha(want1),
        "board_runs": 0,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
