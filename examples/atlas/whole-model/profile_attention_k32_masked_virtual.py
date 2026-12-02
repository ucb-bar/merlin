#!/usr/bin/env python3
"""Qualify a source-derived resident virtual masked attention K32 slice."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from profile_attention32_pretrained_vmem import (
    bf16_to_e4m3_words,
    bf16_to_float,
    fp8_to_float,
    fp32_to_bf16_words,
)
from profile_attention32_vmem import digest, model_instruction


def physical_bf16(tile: np.ndarray) -> bytes:
    return tile.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def logical_bf16(data: bytes) -> np.ndarray:
    halves = np.frombuffer(data, dtype="<u2").reshape(2, 32, 16)
    return np.concatenate((halves[0], halves[1]), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", required=True, type=Path)
    parser.add_argument("--fixture-receipt", required=True, type=Path)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument(
        "--model-git-dir", type=Path, help="Git directory when the pinned model source is stored separately"
    )
    parser.add_argument(
        "--target", required=True, type=Path, help="frozen P FP8 (1024 B), PV BF16 (2048 B), P BF16 (2048 B)"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    source = Path(__file__).with_name("attention_k32_masked_virtual.mlir")
    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    receipt = json.loads(args.fixture_receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1"
        or digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        q_bf16 = fixture["q_source_bf16_words"][:32, :32].copy()
        q_fp8 = fixture["q_fp8"][:32, :32].copy()
        k = fixture["kt_fp8"][:32, 96:128].copy()
        v = fixture["v_fp8"][96:128, :32].copy()
        mask = fixture["mask"][:32, 96:128].copy()
    if not np.array_equal(mask, np.arange(96, 128)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("unexpected source mask")
    if not np.array_equal(bf16_to_e4m3_words(q_bf16, 121), q_fp8):
        raise ValueError("Q source FP8 differs from independent BF16 pack oracle")
    virtual_text = source.read_text()
    if virtual_text.count("atlas.resident_vmem") != 1 or "virtual_dma" in virtual_text:
        raise ValueError("wrong virtual ABI")

    pipeline = subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", "--dump-pass-pipeline", str(source), "-o", os.devnull],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("unregistered compiler pipeline")
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=source.parents[4] / ".tmp") as temp:
        machine = Path(temp) / "machine.mlir"
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", str(source), "-o", str(machine)],
            check=True,
        )
        machine_text = machine.read_text()
        if "atlas.resident_vmem" not in machine_text or "atlas.input_dram_base" in machine_text:
            raise ValueError("compiled source lost resident provenance")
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
                [
                    str(args.atlas_bin / "atlas-emit"),
                    "--program-json",
                    str(machine),
                ],
                text=True,
            )
        )
    image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
    pv_pop = next(line for line in machine_text.splitlines() if '"atlas.mxu_pop"' in line and "unit = 1 : i32" in line)
    pv_raw_register = int(re.search(r"dst = (\d+) : i32", pv_pop).group(1))
    operations = [row["operation"] for row in program["instructions"]]
    if len(image) >= 65536 or operations.count("atlas.mxu_matmul") != 2 or any("dma" in op for op in operations):
        raise ValueError("unexpected image size, MXU schedule or DMA")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("selected RTL mismatch")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    model_git = (
        ["git", "--git-dir", str(args.model_git_dir), "--work-tree", str(args.model_root)]
        if args.model_git_dir is not None
        else ["git", "-C", str(args.model_root)]
    )
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    if (
        model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output([*model_git, "status", "--porcelain"])
        or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())
    ):
        raise ValueError("unpinned or dirty model source")

    slots = {
        "q": 135168 * 4,
        "k": 135680 * 4,
        "mask": 135936 * 4,
        "v": 136448 * 4,
        "p": 136704 * 4,
        "out": 136960 * 4,
        "p_bf16": 137472 * 4,
    }
    initial = bytearray(b"\xcd" * 1048576)
    initial[slots["q"] : slots["q"] + 2048] = physical_bf16(q_bf16)
    initial[slots["k"] : slots["k"] + 1024] = k.T.tobytes()
    mask_words = np.where(mask, 0, 0xFF80).astype("<u2")
    initial[slots["mask"] : slots["mask"] + 2048] = physical_bf16(mask_words)
    initial[slots["v"] : slots["v"] + 1024] = v.T.tobytes()
    initial[slots["p"] : slots["p"] + 1024] = b"\xa5" * 1024
    initial[slots["out"] : slots["out"] + 2048] = b"\xa5" * 2048
    initial[slots["p_bf16"] : slots["p_bf16"] + 2048] = b"\xa5" * 2048

    q_float, k_float, v_float = fp8_to_float(q_fp8), fp8_to_float(k), fp8_to_float(v)
    logits = (q_float @ k_float) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exponent = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_oracle = exponent / exponent.sum(axis=1, keepdims=True)
    out_oracle = (p_oracle @ v_float) * 2.0**-6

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
            raise RuntimeError("compiled attention did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        p_codes = np.frombuffer(
            observed[slots["p"] : slots["p"] + 1024],
            dtype=np.uint8,
        ).reshape(32, 32)
        p_words = logical_bf16(observed[slots["p_bf16"] : slots["p_bf16"] + 2048])
        if not np.array_equal(p_codes, bf16_to_e4m3_words(p_words, 117)):
            raise ValueError("P pack differs from independent BF16/E4M3 target oracle")
        p = fp8_to_float(p_codes) * 2.0**-10
        out_words = logical_bf16(observed[slots["out"] : slots["out"] + 2048])
        pv_raw_words = core.arch_state.read_mrf_bf16_tile(pv_raw_register).view(torch.int16).numpy().view("<u2")
        pv_expected = fp32_to_bf16_words(bf16_to_float(pv_raw_words) * np.float32(2.0**-16))
        if not np.array_equal(out_words, pv_expected):
            raise ValueError("PV output differs from independent BF16 target scale oracle")
        out = bf16_to_float(out_words)
        diagnostics = {
            "p_max_abs_vs_fp32_partial": float(np.max(np.abs(p - p_oracle))),
            "out_max_abs_vs_fp32_partial": float(np.max(np.abs(out - out_oracle))),
            "masked_p_nonzero": int(np.count_nonzero(p[~mask])),
            "p_row_sum_min": float(np.min(p.sum(axis=1))),
            "p_row_sum_max": float(np.max(p.sum(axis=1))),
        }
        if diagnostics["masked_p_nonzero"] or not np.all(np.isfinite(out)) or not np.all(np.isfinite(p)):
            raise ValueError(f"compiled masked attention invalid: {diagnostics}")
        if diagnostics["p_max_abs_vs_fp32_partial"] > 0.1 or diagnostics["out_max_abs_vs_fp32_partial"] > 0.04:
            raise ValueError(f"compiled attention differs from independent FP32 oracle: {diagnostics}")
        busy = {
            type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if busy["DmaExecutionUnit"] or any(
            busy[x] == 0 for x in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        ):
            raise ValueError("DMA used or compute unit idle")
        if observed[:0x20000] != initial[:0x20000] or observed[0x20800 : slots["q"]] != initial[0x20800 : slots["q"]]:
            raise ValueError("protected low VMEM or non-scratch area changed")
        for name, length in (("q", 2048), ("k", 1024), ("mask", 2048), ("v", 1024)):
            address = slots[name]
            if observed[address : address + length] != initial[address : address + length]:
                raise ValueError(f"resident input {name} changed")
        if observed[slots["p_bf16"] + 2048 :] != initial[slots["p_bf16"] + 2048 :]:
            raise ValueError("VMEM after outputs changed")
        sample = {
            "cycles": core.cycle_count - start,
            "cycle_csr_delta": core.arch_state.read_csrf(0xC00) - csr_before[0],
            "instruction_csr_delta": core.arch_state.read_csrf(0xC01) - csr_before[1],
            "busy_cycles": busy,
            "diagnostics": diagnostics,
            "p_sha256": digest(observed[slots["p"] : slots["p"] + 1024]),
            "out_sha256": digest(observed[slots["out"] : slots["out"] + 2048]),
            "p_bf16_sha256": digest(observed[slots["p_bf16"] : slots["p_bf16"] + 2048]),
            "independent_p_pack_exact": True,
            "independent_pv_bf16_scale_exact": True,
            "full_vmem_sha256": digest(observed),
        }
        samples.append(sample)
        target = (
            observed[slots["p"] : slots["p"] + 1024]
            + observed[slots["out"] : slots["out"] + 2048]
            + observed[slots["p_bf16"] : slots["p_bf16"] + 2048]
        )
        if frozen is None:
            frozen = observed
            frozen_target = target
        elif observed != frozen:
            raise ValueError("full VMEM snapshot differs across model runs")
    if samples[0] != samples[1]:
        raise ValueError("model counters differ")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen exact target differs")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.attention_k32_masked_virtual_model.v1",
        "execution_tier": "registered_atlas_compile_and_pinned_npu_model",
        "scope": "first 32 queries, K32 partial reduction, keys96:128, first32 value columns",
        "board_runs": 0,
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": digest(source.read_bytes()),
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "target_sha256": digest(frozen_target),
        "target_layout": "p_fp8[1024] || pv_bf16[2048] || p_bf16[2048]",
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_revision": model_revision,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "resident_slots_bytes": slots,
        "requires_dram": False,
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "samples": samples,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"bytes": len(image), "cycles": samples[0]["cycles"], "diagnostics": samples[0]["diagnostics"]}))


if __name__ == "__main__":
    main()
