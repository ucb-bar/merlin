#!/usr/bin/env python3
"""Qualify complete-K prefix V projection feeding full-key attention in VMEM."""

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
from build_v_projection_prefix32_virtual import (
    A_BASE,
    ATTENTION_V0_0,
    PANELS,
    ROW_PACKED,
    TRANSPOSED,
    W_BASE,
    Y_BASE,
)
from build_v_projection_prefix32_virtual import (
    build as build_v,
)
from independent_mxu1_attention_oracle import mxu1_accumulate, scale_to_bf16
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words, bf16_to_float
from profile_attention32_vmem import digest, model_instruction
from profile_attention_fullkeys_q0_n64_virtual import slots_from_source
from profile_attention_k32_masked_virtual import logical_bf16, physical_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v-fixture", type=Path, required=True)
    parser.add_argument("--v-receipt", type=Path, required=True)
    parser.add_argument("--head-fixture", type=Path, required=True)
    parser.add_argument("--head-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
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

    directory = Path(__file__).parent
    task = directory.parents[3]
    atlas_root = task / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    v_receipt = json.loads(args.v_receipt.read_text())
    h_receipt = json.loads(args.head_receipt.read_text())
    if (
        digest(args.v_fixture.read_bytes()) != v_receipt["fixture_sha256"]
        or digest(args.head_fixture.read_bytes()) != h_receipt["fixture_sha256"]
        or v_receipt["full_head_fixture_sha256"] != h_receipt["fixture_sha256"]
    ):
        raise ValueError("pinned V projection and attention captures differ")
    with np.load(args.v_fixture, allow_pickle=False) as f:
        a_words = f["activation_bf16_words"].copy()
        a_fp8 = f["activation_fp8"].copy()
        w_fp8 = f["weight_fp8"].copy()
        source_v = f["source_v_fp32"].copy()
    if a_words.shape != (30, 32, 32) or w_fp8.shape != (30, 32, 32):
        raise ValueError("wrong complete-K V projection panel geometry")
    with np.load(args.head_fixture, allow_pickle=False) as f:
        q = f["q_source_bf16_words"][:32].copy()
        kt = f["kt_fp8"].copy()
        v = f["v_fp8"][:, :64].copy()
        mask = f["mask"][:32].copy()
        source_out0 = f["output_source_fp32"][:32, :32].copy()
    source_v_fp8 = v[:32, :32].copy()
    if not np.array_equal(mask, np.arange(163)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("source attention mask differs")
    if not np.array_equal(bf16_to_e4m3_words(a_words, 121), a_fp8):
        raise ValueError("V producer activation pack differs from independent E4M3")
    v_source = directory / "v_projection_prefix32_virtual.mlir"
    h_source = directory / "attention_fullkeys_q0_n64_virtual.mlir"
    if v_source.read_text() != build_v(v_receipt) or h_source.read_text() != build_attention():
        raise ValueError("virtual sources differ from Merlin generators")
    slots = slots_from_source(h_source.read_text())
    if slots["v0_0"][0] != ATTENTION_V0_0 * 4:
        raise ValueError("producer/attention V slot ABI differs")
    model_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(atlas_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if (
        model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output(["git", "-C", str(args.model_root), "status", "--porcelain"])
        or subprocess.check_output(["git", "-C", str(atlas_root), "status", "--porcelain"])
        or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())
    ):
        raise ValueError("compiler/model source revision or cleanliness differs")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    pipeline = subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", "--dump-pass-pipeline", str(v_source), "-o", os.devnull],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("V producer did not use registered compiler pipeline")
    binaries = []
    instructions = []
    op_counts = []
    with TemporaryDirectory(dir=task / ".tmp") as temporary:
        for label, source, expected_matmuls in (("producer", v_source, PANELS), ("attention", h_source, 24)):
            machine = Path(temporary) / f"{label}.mlir"
            subprocess.run(
                [str(args.atlas_bin / "atlas-opt"), "--atlas-compile", str(source), "-o", str(machine)],
                check=True,
            )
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
                    [str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)],
                    text=True,
                )
            )
            image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
            operations = [row["operation"] for row in program["instructions"]]
            if (
                len(image) >= 65536
                or operations.count("atlas.mxu_matmul") != expected_matmuls
                or any("dma" in op for op in operations)
                or program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
            ):
                raise ValueError(f"{label} image size, compute or RTL gate failed")
            binaries.append(image)
            op_counts.append({name: operations.count(name) for name in sorted(set(operations))})
            instructions.append(
                InstantiableProgram(
                    [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
                )
            )

    # Ordered MXU0 BF16 FMA oracle, independent of model memory and program.
    acc = np.zeros((32, 32), dtype=np.float32)
    for panel in range(PANELS):
        a_float = torch.from_numpy(a_fp8[panel]).view(torch.float8_e4m3fn).float().numpy()
        w_float = torch.from_numpy(w_fp8[panel]).view(torch.float8_e4m3fn).float().numpy()
        for k in range(32):
            acc = (
                torch.from_numpy(acc + np.outer(a_float[:, k], w_float[:, k]) * np.float32(2.0**-15))
                .to(torch.bfloat16)
                .float()
                .numpy()
            )
    y_words = torch.from_numpy(acc).to(torch.bfloat16).view(torch.uint16).numpy().copy()
    y_bytes = physical_bf16(y_words)
    v_packed = bf16_to_e4m3_words(y_words, 121)
    projected_v = v_packed.T.tobytes()
    if np.max(np.abs(bf16_to_float(y_words) - source_v)) > 0.1:
        raise ValueError("quantized complete-K V tile differs excessively from source")
    v[:32, :32] = v_packed
    kt_pad = np.pad(kt, ((0, 0), (0, 29)))
    v_pad = np.pad(v, ((0, 29), (0, 0)))
    mask_pad = np.pad(mask, ((0, 0), (0, 29)))
    initial = bytearray(b"\xcd" * 1048576)

    def stage(name: str, data: bytes) -> None:
        address, size = slots[name]
        if len(data) != size:
            raise ValueError(f"attention slot {name} has wrong size")
        initial[address : address + size] = data

    for half in range(2):
        stage(f"q{half}", physical_bf16(q[:, half * 32 : (half + 1) * 32]))
    for tile in range(6):
        for half in range(2):
            stage(f"k{tile}_{half}", kt_pad[half * 32 : (half + 1) * 32, tile * 32 : (tile + 1) * 32].T.tobytes())
        additive = np.where(mask_pad[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
        stage(f"mask{tile}", physical_bf16(additive))
        for output in range(2):
            data = v_pad[tile * 32 : (tile + 1) * 32, output * 32 : (output + 1) * 32].T.tobytes()
            stage(f"v{output}_{tile}", b"\xa5" * 1024 if (tile, output) == (0, 0) else data)
        stage(f"p{tile}", b"\xa5" * 1024)
        stage(f"p_bf16_{tile}", b"\xa5" * 2048)
    for output in range(2):
        stage(f"out{output}", b"\xa5" * 2048)
    for panel in range(PANELS):
        start = (A_BASE + panel * 512) * 4
        initial[start : start + 2048] = physical_bf16(a_words[panel])
        start = (W_BASE + panel * 256) * 4
        initial[start : start + 1024] = w_fp8[panel].tobytes()
    for address, size in ((Y_BASE, 2048), (ROW_PACKED, 1024), (TRANSPOSED, 1024)):
        initial[address * 4 : address * 4 + size] = b"\xa5" * size
    producer_expected = initial.copy()
    for address, data in (
        (Y_BASE, y_bytes),
        (ROW_PACKED, v_packed.tobytes()),
        (TRANSPOSED, projected_v),
        (ATTENTION_V0_0, projected_v),
    ):
        producer_expected[address * 4 : address * 4 + len(data)] = data

    baseline_path = directory / "attention_fullkeys_q0_n64_virtual_target.bin"
    baseline_receipt = json.loads((directory / "attention_fullkeys_q0_n64_virtual_receipt.json").read_text())
    baseline = baseline_path.read_bytes()
    if digest(baseline) != baseline_receipt["target_sha256"] or len(baseline) != 22528:
        raise ValueError("wrong independent full-key attention baseline")
    if not all(
        sample["independent_mxu1_pv_both_tiles_exact"] and sample["independent_hand_stream_p_pv_first_tile_exact"]
        for sample in baseline_receipt["samples"]
    ):
        raise ValueError("baseline attention target lacks independent P/PV proof")
    p_tiles = [np.frombuffer(baseline[t * 3072 : t * 3072 + 1024], dtype=np.uint8).reshape(32, 32) for t in range(6)]
    p_all = np.concatenate(p_tiles, axis=1)
    if np.count_nonzero(p_all[:, :163][~mask]) or np.count_nonzero(p_all[:, 163:]):
        raise ValueError("frozen full-key P contains masked or padded nonzero lanes")
    weights = np.stack([v_pad[t * 32 : (t + 1) * 32, :32].T for t in range(6)])
    out0_words = scale_to_bf16(mxu1_accumulate(np.stack(p_tiles), weights, panels=6))
    out0_bytes = physical_bf16(out0_words)
    out1_bytes = baseline[20480:22528]
    target = y_bytes + v_packed.tobytes() + projected_v + baseline[:18432]
    target += out0_bytes + out1_bytes
    if args.target.exists() and args.target.read_bytes() != target:
        raise ValueError("frozen connected target differs")

    torch.set_num_threads(1)
    runs = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config,
            numerics="rtl",
            randomize_init=True,
            init_seed=seed,
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        phases = []
        for phase, program in enumerate(instructions):
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            start = core.cycle_count
            c0 = core.arch_state.read_csrf(0xC00)
            i0 = core.arch_state.read_csrf(0xC01)
            busy0 = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            while not core.is_finished() and core.cycle_count - start < 100000:
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {phase} did not halt and drain")
            observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            expected = producer_expected.copy()
            if phase == 1:
                for tile in range(6):
                    for name, offset, size in (
                        (f"p{tile}", tile * 3072, 1024),
                        (f"p_bf16_{tile}", tile * 3072 + 1024, 2048),
                    ):
                        address, _ = slots[name]
                        expected[address : address + size] = baseline[offset : offset + size]
                        if name.startswith("p_bf16"):
                            words = logical_bf16(observed[address : address + size])
                            p_address, _ = slots[f"p{tile}"]
                            actual_codes = np.frombuffer(
                                observed[p_address : p_address + 1024], dtype=np.uint8
                            ).reshape(32, 32)
                            if not np.array_equal(actual_codes, bf16_to_e4m3_words(words, 117)):
                                raise ValueError("connected P pack differs from independent oracle")
                for output, data in enumerate((out0_bytes, out1_bytes)):
                    address, _ = slots[f"out{output}"]
                    expected[address : address + 2048] = data
            if observed != expected:
                first = next(i for i, (a, b) in enumerate(zip(observed, expected)) if a != b)
                raise ValueError(f"phase {phase} full VMEM mismatch at {first:#x}")
            cycles = core.cycle_count - start
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if (
                core.arch_state.read_csrf(0xC00) - c0 != cycles
                or core.arch_state.read_csrf(0xC01) - i0 <= 0
                or busy["DmaExecutionUnit"]
            ):
                raise ValueError("counter or zero-DMA failure")
            phases.append(
                {
                    "phase": ("complete_k960_v_producer", "full163_key_attention")[phase],
                    "cycles": cycles,
                    "instructions": core.arch_state.read_csrf(0xC01) - i0,
                    "busy_cycles": busy,
                    "full_vmem_sha256": digest(observed),
                }
            )
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("two pinned connected runs differ")
    args.target.write_bytes(target)
    report = {
        "schema": "merlin.smolvla_v_projection_attention_connected.v1",
        "execution_tier": "two_registered_compiler_images_sequential_pinned_model",
        "board_runs": 0,
        "source_v_fixture_sha256": v_receipt["fixture_sha256"],
        "source_head_fixture_sha256": h_receipt["fixture_sha256"],
        "atlas_source_revision": atlas_revision,
        "model_revision": model_revision,
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "selected_rtl_revision": inventory["selected_sources"]["rtl_revision"],
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "virtual_source_sha256": [digest(x.read_bytes()) for x in (v_source, h_source)],
        "program_sha256": [digest(x) for x in binaries],
        "program_bytes": [len(x) for x in binaries],
        "operation_counts": op_counts,
        "target_sha256": digest(target),
        "target_layout": "V BF16[2048] || V row FP8[1024] || V attention FP8[1024] || attention P/P-BF16/out[22528]",
        "vmem_capacity_bytes": 1048576,
        "imem_practical_limit_bytes": 65536,
        "requires_dram": False,
        "host_numerical_intermediate": False,
        "source_v_max_abs_drift": float(np.max(np.abs(bf16_to_float(y_words) - source_v))),
        "projected_v_fp8_bytes_different_from_source_fixture": int(np.count_nonzero(v_packed != source_v_fp8)),
        "connected_output0_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(out0_words) - source_out0))),
        "connected_output0_max_abs_delta_vs_original_fixture_v": float(
            np.max(np.abs(bf16_to_float(out0_words) - bf16_to_float(logical_bf16(baseline[18432:20480]))))
        ),
        "scope": (
            "first 32 prefix V keys/head0 cols0:32 feed first 32 query rows, "
            "all 163 masked keys and 64 V output columns"
        ),
        "boundary": "other Q/K/V tiles are source-captured inputs; Q/K RoPE producers remain unconnected",
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_bytes": report["program_bytes"],
                "cycles": [x["cycles"] for x in runs[0]],
                "target_sha256": report["target_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
