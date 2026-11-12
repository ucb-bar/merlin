#!/usr/bin/env python3
"""Model-qualify all 163 masked keys for the first 32 expert-head queries."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words, bf16_to_float, fp8_to_float
from profile_attention32_vmem import digest, model_instruction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="alternate already verified machine stream")
    args = parser.parse_args()
    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    source = args.source or Path(__file__).with_name("attention_fullkeys_32q.mlir")
    receipt = json.loads(args.fixture_receipt.read_text())
    if receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1":
        raise ValueError("wrong full-head fixture")
    if digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("fixture hash mismatch")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        q = f["q_fp8"][:32, :]
        q_bf16 = f["q_source_bf16_words"][:32, :]
        kt = f["kt_fp8"][:, :]
        v = f["v_fp8"][:, :32]
        mask = f["mask"][:32, :]
        source_p = f["p_source_fp32"][:32, :]
        source_output = f["output_source_fp32"][:32, :32]
    if not np.array_equal(mask, np.arange(163)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("source mask not expected prefix")
    if not np.array_equal(bf16_to_e4m3_words(q_bf16, 121), q):
        raise ValueError("Q independent BF16->E4M3 pack differs from capture")
    kt_padded = np.pad(kt, ((0, 0), (0, 29)))
    v_padded = np.pad(v, ((0, 29), (0, 0)))
    mask_padded = np.pad(mask, ((0, 0), (0, 29)))
    initial = bytearray(b"\xa5" * (0x13804 - 0x0FFC))

    def stage(address: int, data: bytes) -> None:
        initial[address - 0x0FFC : address - 0x0FFC + len(data)] = data

    for part in range(2):
        stage(0x12800 + part * 0x800, np.ascontiguousarray(q_bf16[:, part * 32 : (part + 1) * 32]).tobytes())
    for tile in range(6):
        for part in range(2):
            physical_kt = np.ascontiguousarray(kt_padded[part * 32 : (part + 1) * 32, tile * 32 : (tile + 1) * 32].T)
            stage(0x1800 + (tile * 2 + part) * 0x400, physical_kt.tobytes())
        stage(0x4800 + tile * 0x400, np.ascontiguousarray(v_padded[tile * 32 : (tile + 1) * 32, :].T).tobytes())
        mask_tile = mask_padded[:, tile * 32 : (tile + 1) * 32]
        additive = np.where(mask_tile, 0, 0xFF80).astype("<u2")
        stage(0x6000 + tile * 0x800, np.stack((additive[:, :16], additive[:, 16:])).tobytes())

    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
        check=True,
    )
    image = b"".join(
        struct.pack("<I", int(line, 16))
        for line in subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    )
    program = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    operations = [row["operation"] for row in program["instructions"]]
    if len(image) >= 65536 or operations.count("atlas.mxu_matmul") != 18 or any("dma" in op for op in operations):
        raise ValueError("program image, MXU count or DMA invalid")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("RTL inventory mismatch")
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    model_git = (
        ["git", "--git-dir", str(args.model_git_dir), "--work-tree", str(args.model_root)]
        if args.model_git_dir
        else ["git", "-C", str(args.model_root)]
    )
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    if model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce":
        raise ValueError("wrong npu_model revision")
    if subprocess.check_output([*model_git, "status", "--porcelain"]):
        raise ValueError("dirty npu_model checkout")
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("wrong npu_model module")

    q_float, kt_float, v_float = (fp8_to_float(q), fp8_to_float(kt), fp8_to_float(v))
    logits = (q_float @ kt_float) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    p_fp32 = exp / exp.sum(axis=1, keepdims=True)
    out_fp32 = (p_fp32 @ v_float) * 2.0**-6

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    samples = []
    frozen = None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0x0FFC, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(u).__name__: u.busy_cycles for u in core.exus if hasattr(u, "busy_cycles")}
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0x0FFC, 0, len(initial)).numpy().tobytes())

        def span(low: int, high: int) -> bytes:
            return observed[low - 0x0FFC : high - 0x0FFC]

        if (
            span(0x0FFC, 0x1000) != initial[:4]
            or span(0x1800, 0x9000) != initial[0x1800 - 0x0FFC : 0x9000 - 0x0FFC]
            or span(0x12800, 0x13804) != initial[0x12800 - 0x0FFC :]
        ):
            raise ValueError("input or guard changed")
        for part in range(2):
            if span(0x1000 + part * 0x400, 0x1400 + part * 0x400) != q[:, part * 32 : (part + 1) * 32].tobytes():
                raise ValueError(f"device Q pack differs at part {part}")
        output_halves = np.frombuffer(span(0x12000, 0x12800), dtype="<u2").reshape(2, 32, 16)
        output_words = np.concatenate((output_halves[0], output_halves[1]), axis=1)
        out = bf16_to_float(output_words)
        p_tiles = []
        for tile in range(6):
            packed = np.frombuffer(span(0xF000 + tile * 0x400, 0xF400 + tile * 0x400), dtype=np.uint8).reshape(
                2, 32, 16
            )
            logical = np.concatenate((packed[0], packed[1]), axis=1)
            if span(0x10800 + tile * 0x400, 0x10C00 + tile * 0x400) != logical.tobytes():
                raise ValueError(f"P relayout mismatch at key tile {tile}")
            p_tiles.append(logical)
        codes = np.concatenate(p_tiles, axis=1)
        if np.any(codes[:, 163:] != 0):
            raise ValueError("padded tail probabilities nonzero")
        p = fp8_to_float(codes[:, :163]) * 2.0**-10
        diagnostics = {
            "p_max_abs_vs_quantized_fp32": float(np.max(np.abs(p - p_fp32))),
            "output_max_abs_vs_quantized_fp32": float(np.max(np.abs(out - out_fp32))),
            "output_max_abs_vs_observed_p_fp32": float(np.max(np.abs(out - (p @ v_float) * 2.0**-6))),
            "p_max_abs_vs_source_fp32": float(np.max(np.abs(p - source_p))),
            "output_max_abs_vs_source_fp32": float(np.max(np.abs(out - source_output))),
            "p_row_sum_min": float(p.sum(axis=1).min()),
            "p_row_sum_max": float(p.sum(axis=1).max()),
            "masked_p_nonzero": int(np.count_nonzero(p[~mask])),
            "padded_p_nonzero": int(np.count_nonzero(codes[:, 163:])),
        }
        if not np.all(np.isfinite(out)) or diagnostics["masked_p_nonzero"] or diagnostics["padded_p_nonzero"]:
            raise ValueError(f"nonfinite or unmasked tail: {diagnostics}")
        if diagnostics["p_max_abs_vs_quantized_fp32"] > 0.10 or diagnostics["output_max_abs_vs_quantized_fp32"] > 0.04:
            raise ValueError(f"quantized FP32 oracle mismatch: {diagnostics}")
        raw_pv_words = core.arch_state.read_mrf_bf16_tile(60).view(torch.int16).numpy().view("<u2")
        from profile_attention32_pretrained_vmem import fp32_to_bf16_words

        if not np.array_equal(output_words, fp32_to_bf16_words(bf16_to_float(raw_pv_words) * 2.0**-16)):
            raise ValueError("independent BF16 PV output scale mismatch")
        busy = {
            type(u).__name__: u.busy_cycles - before[type(u).__name__] for u in core.exus if hasattr(u, "busy_cycles")
        }
        if busy["DmaExecutionUnit"] or any(
            busy[key] == 0 for key in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        ):
            raise ValueError("DMA used or required unit idle")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "busy_cycles": busy,
                "diagnostics": diagnostics,
                "probability_sha256": digest(span(0xF000, 0x10800)),
                "output_sha256": digest(span(0x12000, 0x12800)),
            }
        )
        if frozen is None:
            frozen = observed
        elif frozen != observed:
            raise ValueError("two pinned model runs differ")
    if args.snapshot.exists() and args.snapshot.read_bytes() != frozen:
        raise ValueError("exact target snapshot differs")
    if samples[0] != samples[1]:
        raise ValueError("model samples differ")
    cycles = samples[0]["device_cycles"]
    report = {
        "schema": "merlin.attention_fullkeys_32q_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "scope": "first 32 queries, full 64 reduction, all 163 masked keys, first 32 value columns",
        "source_equivalence": "partial: 32/50 queries and 32/64 value columns, quantized target arithmetic",
        "source_sha256": digest(source.read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "fixture_sha256": receipt["fixture_sha256"],
        "fixture_receipt_sha256": digest(args.fixture_receipt.read_bytes()),
        "model_revision": model_revision,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "snapshot_sha256": digest(frozen),
        "snapshot_bytes": len(frozen),
        "vmem_touched_bytes": 0x12800,
        "requires_dram": False,
        "source_mask_valid_pairs": int(mask.sum()),
        "issued_macs": 18 * 32**3,
        "mask_useful_macs": int(mask.sum()) * (64 + 32),
        "issued_macs_per_cycle": 18 * 32**3 / cycles,
        "mask_useful_macs_per_cycle": int(mask.sum()) * (64 + 32) / cycles,
        "samples": samples,
        "modeled_busy_fraction": {
            "mxu0": busy["MatrixExecutionUnitSystolic"] / cycles,
            "mxu1": busy["MatrixExecutionUnitInner"] / cycles,
            "vpu": busy["VectorExecutionUnit"] / cycles,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if not args.snapshot.exists():
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_bytes(frozen)
    print(json.dumps({"program_bytes": len(image), "cycles": cycles, **diagnostics}))


if __name__ == "__main__":
    main()
