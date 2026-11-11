#!/usr/bin/env python3
"""Qualify a connected 64-wide, two-key-tile pretrained attention slice offline."""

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
from profile_attention32_pretrained_vmem import (
    bf16_to_e4m3_words,
    bf16_to_float,
    fp8_to_float,
    fp32_to_bf16_words,
)
from profile_attention32_vmem import digest, model_instruction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, help="separate Git metadata for a clean model source checkout")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime-q", action="store_true")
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

    source = Path(__file__).with_name(
        "attention64_masked_two_key_tiles_runtime_q.mlir" if args.runtime_q else "attention64_masked_two_key_tiles.mlir"
    )
    receipt = json.loads(args.fixture_receipt.read_text())
    if receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1":
        raise ValueError("wrong full-head fixture")
    if digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("fixture hash mismatch")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        q = f["q_fp8"][:32, :]
        q_bf16 = f["q_source_bf16_words"][:32, :]
        kt = f["kt_fp8"][:, 96:160]
        v = f["v_fp8"][96:160, :32]
        mask = f["mask"][:32, 96:160]
    if not np.array_equal(mask, np.arange(96, 160)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("source mask is not expected prefix pattern")
    if (q.shape, kt.shape, v.shape, mask.shape) != ((32, 64), (64, 64), (64, 32), (32, 64)):
        raise ValueError("fixture slice shape mismatch")
    initial = bytearray(b"\xa5" * ((0x6804 if args.runtime_q else 0x5804) - 0x0FFC))
    baseline_snapshot = (
        Path(__file__).with_name("attention64_masked_two_key_tiles_target.bin").read_bytes() if args.runtime_q else None
    )
    if baseline_snapshot is not None and digest(baseline_snapshot) != (
        "06c63f0dace63df9b426703f630a24b101866b5443d807aaeb0b18c354800886"
    ):
        raise ValueError("wrong pinned prepacked-Q target snapshot")

    def stage(address: int, data: bytes) -> None:
        initial[address - 0x0FFC : address - 0x0FFC + len(data)] = data

    if args.runtime_q:
        if not np.array_equal(bf16_to_e4m3_words(q_bf16, 121), q):
            raise ValueError("independent BF16->FP8 Q pack oracle differs from source")
        for part in range(2):
            matrix = q_bf16[:, part * 32 : (part + 1) * 32]
            stage(0x5800 + part * 0x800, np.ascontiguousarray(matrix).tobytes())
    else:
        for part in range(2):
            stage(0x1000 + part * 0x400, np.ascontiguousarray(q[:, part * 32 : (part + 1) * 32]).tobytes())
    for tile in range(2):
        for part in range(2):
            stage(
                0x1800 + (tile * 2 + part) * 0x400,
                np.ascontiguousarray(kt[part * 32 : (part + 1) * 32, tile * 32 : (tile + 1) * 32].T).tobytes(),
            )
        stage(0x2800 + tile * 0x400, np.ascontiguousarray(v[tile * 32 : (tile + 1) * 32, :].T).tobytes())
        additive_mask = np.where(mask[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
        physical_mask = np.stack((additive_mask[:, :16], additive_mask[:, 16:]))
        stage(0x3000 + tile * 0x800, physical_mask.tobytes())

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
    if len(image) >= 65536 or operations.count("atlas.mxu_matmul") != 6 or any("dma" in op for op in operations):
        raise ValueError("program size, MXU count or DMA invalid")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("RTL inventory mismatch")
    decoded = decode_binary(inventory, image)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    model_git = (
        ["git", "--git-dir", str(args.model_git_dir), "--work-tree", str(args.model_root)]
        if args.model_git_dir
        else ["git", "-C", str(args.model_root)]
    )
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    if model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce":
        raise ValueError("unpinned npu_model")
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("wrong npu_model import")
    if subprocess.check_output([*model_git, "status", "--porcelain"]):
        raise ValueError("dirty npu_model")

    q_float, kt_float, v_float = (fp8_to_float(q), fp8_to_float(kt), fp8_to_float(v))
    logits = (q_float @ kt_float) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_fp32 = exp / exp.sum(axis=1, keepdims=True)
    out_fp32 = (p_fp32 @ v_float) * 2.0**-6
    samples = []
    frozen = None
    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    for run in range(2):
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
        input_start = 0x1800 if args.runtime_q else 0x0FFC
        if (
            observed[:4] != initial[:4]
            or observed[input_start - 0x0FFC : 0x4000 - 0x0FFC] != initial[input_start - 0x0FFC : 0x4000 - 0x0FFC]
            or observed[0x5800 - 0x0FFC :] != initial[0x5800 - 0x0FFC :]
        ):
            raise ValueError("input or guard changed")
        if args.runtime_q:
            for part in range(2):
                offset = 0x1000 + part * 0x400 - 0x0FFC
                if observed[offset : offset + 0x400] != q[:, part * 32 : (part + 1) * 32].tobytes():
                    raise ValueError(f"device Q producer differs at part {part}")
            if observed[0x4000 - 0x0FFC : 0x5800 - 0x0FFC] != baseline_snapshot[0x4000 - 0x0FFC : 0x5800 - 0x0FFC]:
                raise ValueError("Q producer changed connected target output or P")
        out_halves = np.frombuffer(observed[0x4000 - 0x0FFC : 0x4800 - 0x0FFC], dtype="<u2").reshape(2, 32, 16)
        out = bf16_to_float(np.concatenate((out_halves[0], out_halves[1]), axis=1))
        probabilities = []
        for tile in range(2):
            offset = 0x4800 + tile * 0x400 - 0x0FFC
            packed = np.frombuffer(observed[offset : offset + 0x400], dtype=np.uint8).reshape(2, 32, 16)
            probabilities.append(np.concatenate((packed[0], packed[1]), axis=1))
        p_codes = np.concatenate(probabilities, axis=1)
        for tile in range(2):
            normalised_words = core.arch_state.read_mrf_bf16_tile(52 + tile * 2).view(torch.int16).numpy().view("<u2")
            expected_codes = bf16_to_e4m3_words(normalised_words, 117)
            if not np.array_equal(probabilities[tile], expected_codes):
                raise ValueError(f"tile {tile} P pack differs from independent target arithmetic")
        for tile in range(2):
            offset = 0x5000 + tile * 0x400 - 0x0FFC
            if observed[offset : offset + 0x400] != probabilities[tile].tobytes():
                raise ValueError(f"tile {tile} FP8 relayout differs")
        p = fp8_to_float(p_codes) * 2.0**-10
        raw_pv_words = core.arch_state.read_mrf_bf16_tile(60).view(torch.int16).numpy().view("<u2")
        target_pv_words = fp32_to_bf16_words(bf16_to_float(raw_pv_words) * (2.0**-16))
        output_words = np.concatenate((out_halves[0], out_halves[1]), axis=1)
        if not np.array_equal(output_words, target_pv_words):
            raise ValueError("PV output differs from independent BF16 scale arithmetic")
        p_masked_nonzero = int(np.count_nonzero(p[~mask]))
        diagnostics = {
            "p_max_abs_vs_fp32_64key": float(np.max(np.abs(p - p_fp32))),
            "out_max_abs_vs_fp32_64key": float(np.max(np.abs(out - out_fp32))),
            "out_max_abs_vs_observed_p_fp32": float(np.max(np.abs(out - (p @ v_float) * 2.0**-6))),
            "p_row_sum_min": float(p.sum(axis=1).min()),
            "p_row_sum_max": float(p.sum(axis=1).max()),
            "masked_p_nonzero": p_masked_nonzero,
            "independent_p_pack_exact": True,
            "independent_pv_bf16_scale_exact": True,
        }
        if not np.all(np.isfinite(out)) or not np.all(np.isfinite(p)) or p_masked_nonzero:
            raise ValueError(f"invalid masked attention: {diagnostics}")
        if diagnostics["p_max_abs_vs_fp32_64key"] > 0.10 or diagnostics["out_max_abs_vs_fp32_64key"] > 0.04:
            raise ValueError(f"reference mismatch: {diagnostics}")
        busy = {
            type(u).__name__: u.busy_cycles - before[type(u).__name__] for u in core.exus if hasattr(u, "busy_cycles")
        }
        if busy["DmaExecutionUnit"] or any(
            busy[key] == 0 for key in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        ):
            raise ValueError("DMA ran or required unit idle")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "busy_cycles": busy,
                "diagnostics": diagnostics,
                "output_sha256": digest(observed[0x4000 - 0x0FFC : 0x4800 - 0x0FFC]),
                "probability_sha256": digest(observed[0x4800 - 0x0FFC : 0x5000 - 0x0FFC]),
            }
        )
        if frozen is None:
            frozen = observed
        elif frozen != observed:
            raise ValueError("pinned model runs differ byte for byte")
    if args.snapshot.exists() and args.snapshot.read_bytes() != frozen:
        raise ValueError("frozen exact target snapshot differs")
    if samples[0] != samples[1]:
        raise ValueError("model samples differ")
    report = {
        "schema": "merlin.attention64_masked_two_key_tiles_runtime_q_model.v1"
        if args.runtime_q
        else "merlin.attention64_masked_two_key_tiles_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "scope": "query0:32, reduction0:64, keys96:160, value_columns0:32; 64-key partial head",
        "source_equivalence": "none: 64/163 keys, 32/50 queries, 32/64 value columns",
        "source_sha256": digest(source.read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "fixture_sha256": receipt["fixture_sha256"],
        "fixture_receipt_sha256": digest(args.fixture_receipt.read_bytes()),
        "model_revision": model_revision,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "snapshot_sha256": digest(frozen),
        "snapshot_bytes": len(frozen),
        "vmem_base": 0x0FFC,
        "vmem_touched_bytes": 0x5800 if args.runtime_q else 0x4800,
        "runtime_q_bf16_source": args.runtime_q,
        "prepacked_q_target_output_and_probability_exact": bool(args.runtime_q),
        "mask_true": int(mask.sum()),
        "mask_false": int((~mask).sum()),
        "mxu0_matmuls": 4,
        "mxu1_matmuls": 2,
        "requires_dram": False,
        "samples": samples,
        "modeled_busy_fraction": {
            "mxu0": busy["MatrixExecutionUnitSystolic"] / samples[0]["device_cycles"],
            "mxu1": busy["MatrixExecutionUnitInner"] / samples[0]["device_cycles"],
            "vpu": busy["VectorExecutionUnit"] / samples[0]["device_cycles"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if not args.snapshot.exists():
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_bytes(frozen)
    print(json.dumps({"program_bytes": len(image), "cycles": samples[0]["device_cycles"], **diagnostics}))


if __name__ == "__main__":
    main()
