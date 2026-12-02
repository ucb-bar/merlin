#!/usr/bin/env python3
"""Qualify first full-key attention block with both PV output-column tiles."""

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
from tempfile import TemporaryDirectory

import numpy as np

from profile_attention32_pretrained_vmem import (
    bf16_to_e4m3_words,
    bf16_to_float,
    fp8_to_float,
    fp32_to_bf16_words,
)
from profile_attention32_vmem import digest, model_instruction
from profile_attention_k32_masked_virtual import logical_bf16, physical_bf16
from independent_mxu1_attention_oracle import mxu1_accumulate, scale_to_bf16


def slots_from_source(source: str) -> dict[str, tuple[int, int]]:
    slots = {}
    pattern = re.compile(
        r'%([A-Za-z0-9_]+)_slot = "atlas.virtual_slot"\(\) '
        r'\{kind = "(?:bf16|fp8)", words = (\d+) : i32, '
        r'slot_word = (\d+) : i32, purpose = "(?:input|output)"'
    )
    for name, words, word in pattern.findall(source):
        slots[name] = int(word) * 4, int(words) * 4
    if len(slots) != 46:
        raise ValueError(f"expected 46 pinned resident slots, got {len(slots)}")
    spans = sorted((address, address + size) for address, size in slots.values())
    if spans[0][0] < 0x84000 or spans[-1][1] > 0xC0000:
        raise ValueError("resident slot exceeds compiler frame")
    if any(end > following for (_, end), (following, _) in zip(spans, spans[1:])):
        raise ValueError("resident slots overlap")
    return slots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", required=True, type=Path)
    parser.add_argument("--fixture-receipt", required=True, type=Path)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--model-git-dir", type=Path,
                        help="Git directory when the pinned model source is stored separately")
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

    source = Path(__file__).with_name("attention_fullkeys_q0_n64_virtual.mlir")
    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    receipt = json.loads(args.fixture_receipt.read_text())
    if (receipt["schema"] != "smolvla.atlas_attention_full_head_source.v1"
            or digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]):
        raise ValueError("wrong source-derived attention fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        q_bf16 = f["q_source_bf16_words"][:32, :].copy()
        q_fp8 = f["q_fp8"][:32, :].copy()
        kt = f["kt_fp8"][:, :].copy()
        v = f["v_fp8"][:, :64].copy()
        mask = f["mask"][:32, :].copy()
        p_source = f["p_source_fp32"][:32, :].copy()
        out_source = f["output_source_fp32"][:32, :64].copy()
    if not np.array_equal(mask, np.arange(163)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("wrong pretrained prefix mask")
    if not np.array_equal(bf16_to_e4m3_words(q_bf16, 121), q_fp8):
        raise ValueError("Q BF16 pack differs from captured TorchAO FP8")
    virtual = source.read_text()
    if "atlas.resident_vmem" not in virtual or "virtual_dma" in virtual:
        raise ValueError("wrong virtual source ABI")
    slots = slots_from_source(virtual)
    pipeline = subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--atlas-compile",
         "--dump-pass-pipeline", str(source), "-o", os.devnull],
        text=True, capture_output=True, check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("unregistered compiler pipeline")
    with TemporaryDirectory(dir=source.parents[4] / ".tmp") as temporary:
        machine = Path(temporary) / "fullkeys-machine.mlir"
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--atlas-compile",
             str(source), "-o", str(machine)], check=True,
        )
        machine_text = machine.read_text()
        if "atlas.resident_vmem" not in machine_text or "atlas.input_dram_base" in machine_text:
            raise ValueError("compiled program lost resident boundary")
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream",
             "--verify-atlas-timing", str(machine), "-o", os.devnull],
            check=True,
        )
        emitted = subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), str(machine)], text=True,
        )
        program = json.loads(subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)],
            text=True,
        ))
    image = b"".join(struct.pack("<I", int(x, 16)) for x in emitted.splitlines())
    operations = [row["operation"] for row in program["instructions"]]
    if (len(image) >= 65536 or operations.count("atlas.mxu_matmul") != 24
            or any("dma" in op for op in operations)):
        raise ValueError("compiled image size, MXU count or DMA invalid")
    pv_pop = [
        line for line in machine_text.splitlines()
        if '"atlas.mxu_pop"' in line and 'unit = 1 : i32' in line
    ]
    if len(pv_pop) != 2:
        raise ValueError("expected two MXU1 PV readouts")
    pv_raw_reg = int(re.search(r"dst = (\d+) : i32", pv_pop[-1]).group(1))
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("selected RTL revision mismatch")
    instructions = [
        model_instruction(row, inventory, isa)
        for row in decode_binary(inventory, image)["instructions"]
    ]
    model_git = (["git", "--git-dir", str(args.model_git_dir), "--work-tree", str(args.model_root)]
                 if args.model_git_dir is not None else ["git", "-C", str(args.model_root)])
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    if (model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or subprocess.check_output([*model_git, "status", "--porcelain"])
            or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())):
        raise ValueError("unpinned or dirty model source")

    kt_pad = np.pad(kt, ((0, 0), (0, 29)))
    v_pad = np.pad(v, ((0, 29), (0, 0)))
    mask_pad = np.pad(mask, ((0, 0), (0, 29)))
    initial = bytearray(b"\xcd" * 1048576)
    staged_inputs = {}

    def stage(name: str, data: bytes, input_slot: bool = True) -> None:
        address, size = slots[name]
        if len(data) != size:
            raise ValueError(f"{name} size mismatch")
        initial[address:address + size] = data
        if input_slot:
            staged_inputs[name] = data

    for half in range(2):
        stage(f"q{half}", physical_bf16(q_bf16[:, half * 32:(half + 1) * 32]))
    for tile in range(6):
        for half in range(2):
            panel = kt_pad[half * 32:(half + 1) * 32, tile * 32:(tile + 1) * 32]
            stage(f"k{tile}_{half}", panel.T.tobytes())
        additive_mask = np.where(mask_pad[:, tile * 32:(tile + 1) * 32],
                                 0, 0xFF80).astype("<u2")
        stage(f"mask{tile}", physical_bf16(additive_mask))
        for output in range(2):
            panel = v_pad[tile * 32:(tile + 1) * 32,
                          output * 32:(output + 1) * 32]
            stage(f"v{output}_{tile}", panel.T.tobytes())
        stage(f"p{tile}", b"\xa5" * 1024, False)
        stage(f"p_bf16_{tile}", b"\xa5" * 2048, False)
    for output in range(2):
        stage(f"out{output}", b"\xa5" * 2048, False)

    q_float = fp8_to_float(q_fp8)
    kt_float = fp8_to_float(kt)
    v_float = fp8_to_float(v)
    logits = (q_float @ kt_float) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_oracle = exp / exp.sum(axis=1, keepdims=True)
    out_oracle = (p_oracle @ v_float) * 2.0**-6
    hand_reference = source.with_name("attention_fullkeys_32q_target.bin").read_bytes()
    hand_hash = "52a12c67f2c2a181a6f962733db3fe053dc92bf969428ff57be7d9a26147ee71"
    if digest(hand_reference) != hand_hash:
        raise ValueError("wrong independently generated hand reference")

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True,
        init_seed=317,
    )
    samples, frozen, frozen_target = [], None, None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        busy_before = {
            type(unit).__name__: unit.busy_cycles
            for unit in core.exus if hasattr(unit, "busy_cycles")
        }
        start = core.cycle_count
        csr_before = core.arch_state.read_csrf(0xC00), core.arch_state.read_csrf(0xC01)
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled full-key query block did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        p_tiles = []
        target_parts = []
        for tile in range(6):
            p_address, _ = slots[f"p{tile}"]
            bf16_address, _ = slots[f"p_bf16_{tile}"]
            codes = np.frombuffer(observed[p_address:p_address + 1024],
                                  dtype=np.uint8).reshape(32, 32)
            words = logical_bf16(observed[bf16_address:bf16_address + 2048])
            if not np.array_equal(codes, bf16_to_e4m3_words(words, 117)):
                raise ValueError(f"P pack differs from independent oracle at key tile {tile}")
            hand_offset = 0xF000 + tile * 0x400 - 0x0FFC
            hand_halves = np.frombuffer(
                hand_reference[hand_offset:hand_offset + 1024], dtype=np.uint8,
            ).reshape(2, 32, 16)
            hand_codes = np.concatenate((hand_halves[0], hand_halves[1]), axis=1)
            if not np.array_equal(codes, hand_codes):
                raise ValueError(f"compiled P differs from independent hand stream at tile {tile}")
            p_tiles.append(codes)
            target_parts.extend((codes.tobytes(), observed[bf16_address:bf16_address + 2048]))
        codes = np.concatenate(p_tiles, axis=1)
        p = fp8_to_float(codes) * 2.0**-10
        out_tiles = []
        for output in range(2):
            out_address, _ = slots[f"out{output}"]
            out_bytes = observed[out_address:out_address + 2048]
            target_parts.append(out_bytes)
            out_tiles.append(logical_bf16(out_bytes))
        out_words = np.concatenate(out_tiles, axis=1)
        for output in range(2):
            weights = np.stack([
                v_pad[tile * 32:(tile + 1) * 32,
                      output * 32:(output + 1) * 32].T
                for tile in range(6)
            ])
            expected = scale_to_bf16(
                mxu1_accumulate(np.stack(p_tiles), weights, panels=6)
            )
            if not np.array_equal(out_tiles[output], expected):
                raise ValueError(
                    f"PV{output} differs from independent integer MXU1 target oracle"
                )
        hand_out_offset = 0x12000 - 0x0FFC
        hand_out_words = logical_bf16(
            hand_reference[hand_out_offset:hand_out_offset + 2048]
        )
        if not np.array_equal(out_tiles[0], hand_out_words):
            raise ValueError("first compiled PV tile differs from independent hand stream")
        raw_words = (
            core.arch_state.read_mrf_bf16_tile(pv_raw_reg)
            .view(torch.int16).numpy().view("<u2")
        )
        scaled_words = fp32_to_bf16_words(
            bf16_to_float(raw_words) * np.float32(2.0**-16)
        )
        if not np.array_equal(out_tiles[1], scaled_words):
            raise ValueError("second PV BF16 scaling differs from independent target oracle")
        out = bf16_to_float(out_words)
        diagnostics = {
            "masked_p_nonzero": int(np.count_nonzero(p[:, :163][~mask])),
            "padded_p_nonzero": int(np.count_nonzero(p[:, 163:])),
            "p_max_abs_vs_quantized_fp32": float(np.max(np.abs(p[:, :163] - p_oracle))),
            "out_max_abs_vs_quantized_fp32": float(np.max(np.abs(out - out_oracle))),
            "p_max_abs_vs_source_fp32": float(np.max(np.abs(p[:, :163] - p_source))),
            "out_max_abs_vs_source_fp32": float(np.max(np.abs(out - out_source))),
            "p_row_sum_min": float(np.min(p.sum(axis=1))),
            "p_row_sum_max": float(np.max(p.sum(axis=1))),
        }
        if (diagnostics["masked_p_nonzero"] or diagnostics["padded_p_nonzero"]
                or not np.all(np.isfinite(out)) or not np.all(np.isfinite(p))):
            raise ValueError(f"invalid masked/padded attention: {diagnostics}")
        if (diagnostics["p_max_abs_vs_quantized_fp32"] > 0.1
                or diagnostics["out_max_abs_vs_quantized_fp32"] > 0.04):
            raise ValueError(f"FP32 reference mismatch: {diagnostics}")
        for name, expected in staged_inputs.items():
            address, size = slots[name]
            if observed[address:address + size] != expected:
                raise ValueError(f"resident input {name} changed")
        if observed[:0x20000] != initial[:0x20000]:
            raise ValueError("protected low VMEM changed")
        resident_start = slots["q0"][0]
        if observed[0x20800:resident_start] != initial[0x20800:resident_start]:
            raise ValueError("VMEM outside PACK scratch and resident slots changed")
        last = max(address + size for address, size in slots.values())
        if observed[last:] != initial[last:]:
            raise ValueError("VMEM beyond resident slots changed")
        busy = {
            type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
            for unit in core.exus if hasattr(unit, "busy_cycles")
        }
        if busy["DmaExecutionUnit"] or any(busy[name] == 0 for name in
                ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner",
                 "VectorExecutionUnit")):
            raise ValueError("DMA used or compute unit idle")
        sample = {
            "cycles": core.cycle_count - start,
            "cycle_csr_delta": core.arch_state.read_csrf(0xC00) - csr_before[0],
            "instruction_csr_delta": core.arch_state.read_csrf(0xC01) - csr_before[1],
            "busy_cycles": busy,
            "diagnostics": diagnostics,
            "probability_sha256": digest(codes.tobytes()),
            "output_sha256": digest(b"".join(target_parts[-2:])),
            "full_vmem_sha256": digest(observed),
            "independent_p_pack_exact": True,
            "independent_pv_scale_exact": True,
            "independent_mxu1_pv_both_tiles_exact": True,
            "independent_hand_stream_p_pv_first_tile_exact": True,
        }
        samples.append(sample)
        target = b"".join(target_parts)
        if frozen is None:
            frozen, frozen_target = observed, target
        elif observed != frozen or target != frozen_target:
            raise ValueError("full VMEM or target differs across pinned model runs")
    if samples[0] != samples[1]:
        raise ValueError("model counters differ")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen target differs")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.attention_fullkeys_q0_n64_virtual_model.v1",
        "execution_tier": "registered_atlas_compile_and_pinned_npu_model",
        "scope": "first 32 queries, full K64, all 163 masked keys, all 64 value columns",
        "board_runs": 0,
        "fixture_sha256": receipt["fixture_sha256"],
        "source_sha256": digest(source.read_bytes()),
        "generator_sha256": digest(Path(__file__).with_name(
            "build_attention_fullkeys_n64_virtual.py").read_bytes()),
        "independent_mxu1_oracle_sha256": digest(Path(__file__).with_name(
            "independent_mxu1_attention_oracle.py").read_bytes()),
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "target_sha256": digest(frozen_target),
        "target_layout": "6 x (P FP8[1024] || P BF16[2048]) || PV0 BF16[2048] || PV1 BF16[2048]",
        "independent_hand_snapshot_sha256": hand_hash,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_revision": model_revision,
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "compiler_word_policy_limit": 2048,
        "resident_slots_bytes": slots,
        "requires_dram": False,
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "samples": samples,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"bytes": len(image), "cycles": samples[0]["cycles"],
                      "diagnostics": samples[0]["diagnostics"]}))


if __name__ == "__main__":
    main()
