#!/usr/bin/env python3
"""Qualify source Q rows32:49 feeding the second resident head-0 attention call."""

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
from build_attention_fullkeys_n64_virtual import build as build_attention
from build_q_projection_rope_tail18_virtual import (
    A_BASE,
    COS_BASE,
    PANELS,
    PRE0_BASE,
    PRE1_BASE,
    Q0_TARGET,
    Q1_TARGET,
    SIN_BASE,
    W0_BASE,
    W1_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    build as build_q,
)
from independent_mxu1_attention_oracle import mxu1_accumulate, scale_to_bf16
from profile_attention32_pretrained_vmem import (
    bf16_to_e4m3_words,
    bf16_to_float,
    fp8_to_float,
)
from profile_attention32_vmem import digest, model_instruction
from profile_attention_fullkeys_q0_n64_virtual import slots_from_source
from profile_attention_k32_masked_virtual import logical_bf16, physical_bf16
from profile_qv_projection_attention_connected import (
    bf16_round,
    bf16_trunc,
    bf16_words,
    ordered_mxu0,
)


def compile_image(source: Path, atlas_bin: Path, atlas_root: Path, model_instruction_fn, isa):
    from tools.check_program_decode import decode_binary

    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / ".tmp") as tmp:
        machine = Path(tmp) / "machine.mlir"
        subprocess.run(
            [
                str(atlas_bin / "atlas-opt"),
                "--atlas-compile=program-size-limit-bytes=65536",
                str(source),
                "-o",
                str(machine),
            ],
            check=True,
        )
        machine_text = machine.read_text()
        if "atlas.resident_vmem" not in machine_text or "atlas.input_dram_base" in machine_text:
            raise ValueError("resident compiler boundary lost")
        subprocess.run(
            [
                str(atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                str(machine),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        emitted = subprocess.check_output([str(atlas_bin / "atlas-emit"), str(machine)], text=True)
        info = json.loads(
            subprocess.check_output([str(atlas_bin / "atlas-emit"), "--program-json", str(machine)], text=True)
        )
    image = b"".join(struct.pack("<I", int(x, 16)) for x in emitted.splitlines())
    operations = [row["operation"] for row in info["instructions"]]
    if (
        len(image) >= 65536
        or any("dma" in x for x in operations)
        or info["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
    ):
        raise ValueError("image size, DMA, or selected RTL mismatch")
    instructions = [
        model_instruction_fn(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]
    ]
    return image, operations, instructions, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-fixture", type=Path, required=True)
    parser.add_argument("--q-receipt", type=Path, required=True)
    parser.add_argument("--head-fixture", type=Path, required=True)
    parser.add_argument("--head-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    sys.path.insert(0, str(args.atlas_root))
    directory = Path(__file__).parent
    qr, hr = (json.loads(x.read_text()) for x in (args.q_receipt, args.head_receipt))
    if (
        qr["schema"] != "merlin.smolvla_expert_q_projection_k720_tail_source.v1"
        or hr["schema"] != "smolvla.atlas_attention_full_head_source.v1"
        or qr["full_head_fixture_sha256"] != hr["fixture_sha256"]
        or qr["fixture_sha256"] != digest(args.q_fixture.read_bytes())
        or hr["fixture_sha256"] != digest(args.head_fixture.read_bytes())
    ):
        raise ValueError("source capture mismatch")
    if qr["generator_sha256"] != digest((directory / "capture_q_projection_tail18.py").read_bytes()):
        raise ValueError("source capture generator drift")
    with np.load(args.q_fixture, allow_pickle=False) as f:
        a_words = f["activation_bf16_words"].copy()
        a_fp8 = f["activation_fp8"].copy()
        w_fp8 = f["weight_fp8"].copy()
        cos_words = f["cos_bf16_words"].copy()
        sin_words = f["sin_bf16_words"].copy()
        source_q = f["source_q_fp32"].copy()
    with np.load(args.head_fixture, allow_pickle=False) as f:
        kt = f["kt_fp8"].copy()
        v = f["v_fp8"][:, :64].copy()
        real_mask = f["mask"][32:50].copy()
        source_out = f["output_source_fp32"][32:50, :64].copy()
    if (
        a_words.shape != (23, 32, 32)
        or a_fp8.shape != a_words.shape
        or w_fp8.shape != (23, 64, 32)
        or source_q.shape != (32, 64)
        or not np.array_equal(bf16_to_e4m3_words(a_words, 122), a_fp8)
        or not np.array_equal(real_mask, np.arange(163)[None, :] < 114 + np.arange(32, 50)[:, None])
    ):
        raise ValueError("Q fixture geometry, TorchAO pack or causal mask differs")
    q_source = directory / "q_projection_rope_tail18_virtual.mlir"
    attention_source = directory / "attention_fullkeys_q0_n64_virtual.mlir"
    if q_source.read_text() != build_q(qr) or attention_source.read_text() != build_attention():
        raise ValueError("virtual source differs from Merlin builder")
    slots = slots_from_source(attention_source.read_text())
    if slots["q0"][0] != Q0_TARGET * 4 or slots["q1"][0] != Q1_TARGET * 4:
        raise ValueError("Q producer and attention input ABI differ")
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("wrong model import")
    model_git = ["git", "--git-dir", str(args.model_git_dir), "--work-tree", str(args.model_root)]
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    if model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce" or subprocess.check_output(
        [*model_git, "status", "--porcelain"]
    ):
        raise ValueError("unpinned or dirty model")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_root), "status", "--porcelain"]):
        raise ValueError("dirty Atlas compiler source")
    pipeline = subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--atlas-compile=program-size-limit-bytes=65536",
            "--dump-pass-pipeline",
            str(q_source),
            "-o",
            os.devnull,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("unregistered Atlas pipeline")
    images, operations, programs = [], [], []
    for source, matmuls in ((q_source, 46), (attention_source, 24)):
        image, ops, instructions, info = compile_image(source, args.atlas_bin, args.atlas_root, model_instruction, isa)
        if ops.count("atlas.mxu_matmul") != matmuls:
            raise ValueError("unexpected MXU instruction count")
        images.append(image)
        operations.append({op: ops.count(op) for op in sorted(set(ops))})
        programs.append(InstantiableProgram(instructions))

    pre = [ordered_mxu0(a_fp8, w_fp8[:, half * 32 : (half + 1) * 32], -16, torch) for half in range(2)]
    x0, x1 = (bf16_to_float(words) for words in pre)
    cos, sin = bf16_to_float(cos_words), bf16_to_float(sin_words)
    q0 = bf16_words(bf16_trunc(bf16_round(x0 * cos, torch) - bf16_round(x1 * sin, torch)), torch)
    q1 = bf16_words(bf16_trunc(bf16_round(x1 * cos, torch) + bf16_round(x0 * sin, torch)), torch)
    q_words = np.concatenate((q0, q1), axis=1)
    q_packed = bf16_to_e4m3_words(q_words, 121)
    q_drift = float(np.max(np.abs(bf16_to_float(q_words[:18]) - source_q[:18])))
    if q_drift > 0.5 or np.count_nonzero(q_words[18:]):
        raise ValueError("Q drift or padded rows invalid")
    mask = np.ones((32, 163), dtype=bool)
    mask[:18] = real_mask
    kt_pad = np.pad(kt, ((0, 0), (0, 29)))
    v_pad = np.pad(v, ((0, 29), (0, 0)))
    mask_pad = np.pad(mask, ((0, 0), (0, 29)))
    initial = bytearray(b"\xcd" * 1048576)

    def stage(name: str, data: bytes) -> None:
        address, size = slots[name]
        if len(data) != size:
            raise ValueError(f"slot {name} size mismatch")
        initial[address : address + size] = data

    for half in range(2):
        stage(f"q{half}", b"\xa5" * 2048)
    for tile in range(6):
        for half in range(2):
            panel = kt_pad[half * 32 : (half + 1) * 32, tile * 32 : (tile + 1) * 32]
            stage(f"k{tile}_{half}", panel.T.tobytes())
        additive = np.where(mask_pad[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
        stage(f"mask{tile}", physical_bf16(additive))
        for output in range(2):
            panel = v_pad[tile * 32 : (tile + 1) * 32, output * 32 : (output + 1) * 32]
            stage(f"v{output}_{tile}", panel.T.tobytes())
        stage(f"p{tile}", b"\xa5" * 1024)
        stage(f"p_bf16_{tile}", b"\xa5" * 2048)
    for output in range(2):
        stage(f"out{output}", b"\xa5" * 2048)
    for panel in range(PANELS):
        address = (A_BASE + panel * 512) * 4
        initial[address : address + 2048] = physical_bf16(a_words[panel])
        for half, base in enumerate((W0_BASE, W1_BASE)):
            address = (base + panel * 256) * 4
            initial[address : address + 1024] = w_fp8[panel, half * 32 : (half + 1) * 32].tobytes()
    for address, words in ((COS_BASE, cos_words), (SIN_BASE, sin_words)):
        initial[address * 4 : address * 4 + 2048] = physical_bf16(words)
    for address in (PRE0_BASE, PRE1_BASE):
        initial[address * 4 : address * 4 + 2048] = b"\xa5" * 2048
    after_q = initial.copy()
    for address, words in ((PRE0_BASE, pre[0]), (PRE1_BASE, pre[1]), (Q0_TARGET, q0), (Q1_TARGET, q1)):
        after_q[address * 4 : address * 4 + 2048] = physical_bf16(words)
    qf, kf, vf = fp8_to_float(q_packed), fp8_to_float(kt), fp8_to_float(v)
    logits = (qf @ kf) * np.float32(2.0**-12 / np.sqrt(64))
    logits = np.where(mask, logits, -np.inf)
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_ref = e / e.sum(axis=1, keepdims=True)
    out_ref = (p_ref @ vf) * np.float32(2.0**-6)

    torch.set_num_threads(1)
    runs, frozen_target, frozen_vmem = [], None, None
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        phases = []
        for phase, program in enumerate(programs):
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            start = core.cycle_count
            c0, i0 = core.arch_state.read_csrf(0xC00), core.arch_state.read_csrf(0xC01)
            busy0 = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            while not core.is_finished() and core.cycle_count - start < 100000:
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {phase} failed to halt and drain")
            observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            expected = after_q.copy()
            diagnostics = {}
            target_parts = []
            if phase == 1:
                p_tiles = []
                for tile in range(6):
                    p_address, _ = slots[f"p{tile}"]
                    b_address, _ = slots[f"p_bf16_{tile}"]
                    p_bytes = observed[p_address : p_address + 1024]
                    b_bytes = observed[b_address : b_address + 2048]
                    codes = np.frombuffer(p_bytes, dtype=np.uint8).reshape(32, 32)
                    words = logical_bf16(b_bytes)
                    if not np.array_equal(codes, bf16_to_e4m3_words(words, 117)):
                        raise ValueError(f"P tile {tile} differs from independent FP8 pack oracle")
                    expected[p_address : p_address + 1024] = p_bytes
                    expected[b_address : b_address + 2048] = b_bytes
                    p_tiles.append(codes)
                    target_parts.extend((p_bytes, b_bytes))
                p_codes = np.concatenate(p_tiles, axis=1)
                if np.count_nonzero(p_codes[:18, :163][~real_mask]) or np.count_nonzero(p_codes[:, 163:]):
                    raise ValueError("masked or padded key has nonzero P")
                p_float = fp8_to_float(p_codes) * np.float32(2.0**-10)
                diagnostics["p_max_abs_vs_quantized_fp32"] = float(np.max(np.abs(p_float[:18, :163] - p_ref[:18])))
                output_words = []
                for output in range(2):
                    weights = np.stack(
                        [v_pad[t * 32 : (t + 1) * 32, output * 32 : (output + 1) * 32].T for t in range(6)]
                    )
                    oracle = scale_to_bf16(mxu1_accumulate(np.stack(p_tiles), weights, panels=6))
                    output_words.append(oracle)
                    address, _ = slots[f"out{output}"]
                    data = physical_bf16(oracle)
                    expected[address : address + 2048] = data
                    target_parts.append(data)
                output = bf16_to_float(np.concatenate(output_words, axis=1))
                diagnostics["out_max_abs_vs_quantized_fp32"] = float(np.max(np.abs(output[:18] - out_ref[:18])))
                diagnostics["out_max_abs_vs_source_fp32"] = float(np.max(np.abs(output[:18] - source_out)))
                if (
                    diagnostics["p_max_abs_vs_quantized_fp32"] > 0.1
                    or diagnostics["out_max_abs_vs_quantized_fp32"] > 0.04
                ):
                    raise ValueError(f"attention FP32 drift exceeds bound: {diagnostics}")
            if observed != expected:
                first = next(i for i, (a, b) in enumerate(zip(observed, expected)) if a != b)
                raise ValueError(f"phase {phase} full 1 MiB VMEM mismatch at {first:#x}")
            cycles = core.cycle_count - start
            instructions = core.arch_state.read_csrf(0xC01) - i0
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if core.arch_state.read_csrf(0xC00) - c0 != cycles or instructions <= 0 or busy["DmaExecutionUnit"]:
                raise ValueError("cycle/instret/DMA gate failed")
            phases.append(
                {
                    "phase": ("complete_k720_q_rope_tail18", "full163_key_attention_tail18")[phase],
                    "cycles": cycles,
                    "instructions": instructions,
                    "busy_cycles": busy,
                    "full_vmem_sha256": digest(observed),
                    "diagnostics": diagnostics,
                }
            )
            if phase == 1:
                target = (
                    physical_bf16(pre[0])
                    + physical_bf16(pre[1])
                    + physical_bf16(q0)
                    + physical_bf16(q1)
                    + b"".join(target_parts)
                )
                if frozen_target is None:
                    frozen_target, frozen_vmem = target, observed
                elif target != frozen_target or observed != frozen_vmem:
                    raise ValueError("target or full VMEM differs between randomized runs")
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("two seeded phase counters differ")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen target changed")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.smolvla_q_tail18_attention_connected.v1",
        "execution_tier": "two_registered_compiler_images_sequential_pinned_model",
        "board_runs": 0,
        "source_fixture_sha256": {"q": qr["fixture_sha256"], "attention": hr["fixture_sha256"]},
        "source_capture_generator_sha256": qr["generator_sha256"],
        "virtual_source_sha256": [digest(x.read_bytes()) for x in (q_source, attention_source)],
        "builder_sha256": [
            digest((directory / x).read_bytes())
            for x in ("build_q_projection_rope_tail18_virtual.py", "build_attention_fullkeys_n64_virtual.py")
        ],
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "model_revision": model_revision,
        "atlas_source_revision": atlas_revision,
        "selected_rtl_revision": json.loads((args.atlas_root / "docs/selected-variant-inventory.json").read_text())[
            "selected_sources"
        ]["rtl_revision"],
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "program_sha256": [digest(x) for x in images],
        "program_bytes": [len(x) for x in images],
        "operation_counts": operations,
        "target_sha256": digest(frozen_target),
        "target_layout": "Qpre0/1 BF16 || Q0/1 BF16 || 6 x (P FP8 || P BF16) || PV0/1 BF16",
        "vmem_capacity_bytes": 1048576,
        "imem_practical_limit_bytes": 65536,
        "requires_dram": False,
        "host_numerical_intermediate": False,
        "q_real_rows": 18,
        "q_padded_rows": 14,
        "q_position_ids": [145, 162],
        "q_max_abs_vs_source_fp32": q_drift,
        "softmax_oracle_scope": "FP8 pack exact and FP32 masked drift bound; no independent bit-exact RTL softmax oracle",
        "full_vmem_oracle_scope": "independent Q and PV bytes; softmax BF16 P accepted from model after pack/mask/FP32 checks",
        "resident_slots_bytes": slots,
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_bytes": report["program_bytes"],
                "cycles": [x["cycles"] for x in runs[0]],
                "q_drift": q_drift,
                "diagnostics": runs[0][1]["diagnostics"],
            }
        )
    )


if __name__ == "__main__":
    main()
