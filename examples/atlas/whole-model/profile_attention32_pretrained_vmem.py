#!/usr/bin/env python3
"""Qualify source-derived Q/K/V operands through one scaled VMEM attention image.

The independent host comparison is a 32-key FP32 partial-tile diagnostic. It
is not the pretrained model's 163-key masked attention result.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from profile_attention32_vmem import digest, model_instruction


def fp8_to_float(codes: np.ndarray) -> np.ndarray:
    """Decode admitted finite normal E4M3FN bytes without using npu_model."""
    bits = codes.astype(np.uint8)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    if np.any((exponent == 0) & (mantissa != 0)) or np.any((exponent == 15) & (mantissa == 7)):
        raise ValueError("fixture includes subnormal or NaN FP8 outside this oracle")
    magnitude = np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int16) - 7)
    return np.where(exponent == 0, 0.0, np.where(bits & 0x80, -magnitude, magnitude)).astype(np.float32)


def bf16_to_float(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32)


def fp32_to_bf16_words(values: np.ndarray) -> np.ndarray:
    """Round finite FP32 to BF16, nearest ties to even, independent of npu_model."""
    source = np.ascontiguousarray(values, dtype="<f4")
    if not np.all(np.isfinite(source)):
        raise ValueError("source Q contains nonfinite values")
    bits = source.view("<u4")
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def bf16_to_e4m3_words(words: np.ndarray, e8m0_code: int) -> np.ndarray:
    """Independent finite-normal E4M3 packing with ties to even and flush."""
    codes = [0, *range(8, 127)]
    values = [0.0, *((1.0 + (code & 7) / 8.0) * 2.0 ** (((code >> 3) & 15) - 7) for code in range(8, 127))]
    scaled = bf16_to_float(words).astype(np.float64) * (2.0 ** (127 - e8m0_code))
    out = np.empty(words.shape, dtype=np.uint8)
    for index, value in np.ndenumerate(scaled):
        magnitude = abs(float(value))
        if magnitude < 0.01513671875:
            code = 0
        elif magnitude >= 448.0:
            code = 126
        else:
            upper = bisect.bisect_left(values, magnitude)
            lower = upper - 1
            if values[upper] == magnitude:
                code = codes[upper]
            elif magnitude - values[lower] < values[upper] - magnitude:
                code = codes[lower]
            elif magnitude - values[lower] > values[upper] - magnitude:
                code = codes[upper]
            else:
                code = codes[lower] if codes[lower] % 2 == 0 else codes[upper]
        out[index] = code | (0x80 if value < 0 and code else 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--guarded", action="store_true", help="use VMEM 0x1000 with guards at 0x0ffc and 0x2c00")
    parser.add_argument("--runtime-q", action="store_true", help="pack BF16 Q on Atlas before the connected tile")
    parser.add_argument("--baseline-snapshot", type=Path, help="exact guarded model snapshot for runtime Q regression")
    parser.add_argument("--snapshot-out", type=Path, help="freeze exact model VMEM bytes after both runs pass")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt already exists")
    if args.snapshot_out and args.snapshot_out.exists():
        parser.error("snapshot already exists")
    if args.runtime_q and (not args.guarded or not args.baseline_snapshot):
        parser.error("runtime Q requires --guarded and --baseline-snapshot")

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

    fixture_receipt = json.loads(args.fixture_receipt.read_text())
    if fixture_receipt["schema"] != "smolvla.atlas_expert_attention_panels.v1":
        raise ValueError("wrong source panel fixture")
    if digest(args.fixture_npz.read_bytes()) != fixture_receipt["fixture_sha256"]:
        raise ValueError("fixture file hash differs")
    if (
        fixture_receipt["panels"]["qk"]["lhs"]["e8m0_code"],
        fixture_receipt["panels"]["qk"]["rhs"]["e8m0_code"],
        fixture_receipt["panels"]["pv"]["lhs"]["e8m0_code"],
        fixture_receipt["panels"]["pv"]["rhs"]["e8m0_code"],
    ) != (121, 121, 117, 121):
        raise ValueError("the image expects E8M0 codes 121/121/117/121")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        q = fixture["qk_lhs_fp8"].copy()
        kt_logical = fixture["qk_rhs_fp8"].copy()
        v_logical = fixture["pv_rhs_fp8"].copy()
        q_source = fixture["qk_source_lhs_fp32"].copy() if args.runtime_q else None
    for array, name, panel in (
        (q, "qk_lhs_fp8", "qk"),
        (kt_logical, "qk_rhs_fp8", "qk"),
        (v_logical, "pv_rhs_fp8", "pv"),
    ):
        if array.shape != (32, 32) or array.dtype != np.uint8:
            raise ValueError(f"wrong {name} shape or dtype")
        if digest(array.tobytes()) != fixture_receipt["panels"][panel]["arrays"][name]["sha256"]:
            raise ValueError(f"{name} hash differs")
    # Atlas weight-buffer row j contains output column j's K weights.
    kt_physical = np.ascontiguousarray(kt_logical.T)
    v_physical = np.ascontiguousarray(v_logical.T)
    q_bf16 = None
    baseline_snapshot = None
    if args.runtime_q:
        if q_source.shape != (32, 32) or q_source.dtype != np.float32:
            raise ValueError("wrong source Q shape or dtype")
        if digest(q_source.tobytes()) != fixture_receipt["panels"]["qk"]["arrays"]["qk_source_lhs_fp32"]["sha256"]:
            raise ValueError("source Q differs from fixture receipt")
        q_bf16 = fp32_to_bf16_words(q_source).tobytes()
        q_oracle = bf16_to_e4m3_words(np.frombuffer(q_bf16, dtype="<u2").reshape(32, 32), 121)
        if not np.array_equal(q_oracle, q):
            bad = np.argwhere(q_oracle != q)[0]
            raise ValueError(f"independent E4M3 oracle differs from captured Q at {tuple(bad)}")
        baseline_snapshot = args.baseline_snapshot.read_bytes()
        if len(baseline_snapshot) != 0x1C08 or digest(baseline_snapshot) != (
            "756dd68f0d1dfa4ae084c950c826d40f1394bafe4522a7b13df7ce8504469b5a"
        ):
            raise ValueError("wrong pinned connected-tile baseline snapshot")

    source = Path(__file__).with_name(
        "attention32_runtime_q_pack_vmem.mlir"
        if args.runtime_q
        else "attention32_scaled_guarded_vmem.mlir"
        if args.guarded
        else "attention32_scaled_vmem.mlir"
    )
    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull], check=True
    )
    emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True)
    image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
    program_json = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    operations = [row["operation"] for row in program_json["instructions"]]
    if (
        len(image) >= 65536
        or any(op.startswith("atlas.dma") for op in operations)
        or operations[-1] != "atlas.trap"
        or operations.count("atlas.mxu_matmul") != 2
        or operations.count("atlas.vpu_pack") != (2 if args.runtime_q else 1)
    ):
        raise ValueError("image size, DMA, trap or MXU count differs")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program_json["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("emitter and decoder inventory select different RTL")
    decoded = decode_binary(inventory, image)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    model_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce":
        raise ValueError("wrong npu_model revision")
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("imported npu_model is outside the pinned source")
    if subprocess.check_output(["git", "-C", str(args.model_root), "status", "--porcelain"]):
        raise ValueError("npu_model source is dirty")

    touched = 0x2400 if args.runtime_q else 0x1C00
    window = touched + 8
    if 0x0FFC + window >= 1048576:
        raise ValueError("VMEM window exceeds 1 MiB bound")
    base = 0x0FFC if args.guarded else 0
    shift = 4 if args.guarded else 0
    initial = bytearray((i * 17 + 43) % 256 for i in range(window))
    initial[shift : shift + 0x400] = b"\xa5" * 1024 if args.runtime_q else q.tobytes()
    initial[shift + 0x400 : shift + 0x800] = kt_physical.tobytes()
    initial[shift + 0x800 : shift + 0xC00] = v_physical.tobytes()
    initial[shift + 0xC00 : shift + 0x1C00] = b"\xa5" * 4096
    if args.runtime_q:
        initial[shift + 0x1C00 : shift + 0x2400] = q_bf16

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    samples = []
    frozen_snapshot = None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(base, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(u).__name__: u.busy_cycles for u in core.exus if hasattr(u, "busy_cycles")}
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(base, 0, window).numpy().tobytes())
        if args.runtime_q:
            if (
                observed[:shift] != initial[:shift]
                or observed[shift : shift + 0x400] != q.tobytes()
                or observed[shift + 0x400 : shift + 0xC00] != initial[shift + 0x400 : shift + 0xC00]
                or observed[shift + 0x1C00 :] != initial[shift + 0x1C00 :]
            ):
                raise ValueError("runtime Q pack, K/V inputs, source BF16 or guards differ")
            if observed[shift + 0xC00 : shift + 0x1C00] != baseline_snapshot[4 + 0xC00 : 4 + 0x1C00]:
                raise ValueError("connected attention output/P differs from exact pinned target baseline")
        elif (
            observed[: shift + 0xC00] != initial[: shift + 0xC00]
            or observed[shift + 0x1C00 :] != initial[shift + 0x1C00 :]
        ):
            raise ValueError("preloaded operands or VMEM guards changed")
        data = observed[shift : shift + 0x1C00]
        packed = np.frombuffer(data[0x1400:0x1800], dtype=np.uint8).reshape(2, 32, 16)
        p = np.concatenate((packed[0], packed[1]), axis=1)
        relayout = np.frombuffer(data[0x1800:0x1C00], dtype=np.uint8).reshape(32, 32)
        if not np.array_equal(p, relayout):
            raise ValueError("FP8 probability relayout differs from packed halves")
        output_halves = np.frombuffer(data[0xC00:0x1400], dtype="<u2").reshape(2, 32, 16)
        out = bf16_to_float(np.concatenate((output_halves[0], output_halves[1]), axis=1))
        if not np.all(np.isfinite(out)):
            raise ValueError("nonfinite PV output")
        q_float = fp8_to_float(q)
        k_float = fp8_to_float(kt_logical)
        v_float = fp8_to_float(v_logical)
        score_ref = (q_float @ k_float) * (2.0**-12)
        logits = score_ref * (1.4426950408889634 / np.sqrt(32.0))
        exp = np.exp2(logits - np.max(logits, axis=1, keepdims=True))
        p_ref = exp / np.sum(exp, axis=1, keepdims=True)
        p_float = fp8_to_float(p) * (2.0**-10)
        output_from_observed_p = (p_float @ v_float) * (2.0**-6)
        output_ref = (p_ref @ v_float) * (2.0**-6)
        score_row_sums = np.sum(p_float, axis=1)
        comparison = {
            "probability_max_abs_vs_fp32_32key": float(np.max(np.abs(p_float - p_ref))),
            "pv_max_abs_vs_fp32_from_observed_p": float(np.max(np.abs(out - output_from_observed_p))),
            "pv_max_abs_vs_fp32_32key": float(np.max(np.abs(out - output_ref))),
            "probability_row_sum_min": float(np.min(score_row_sums)),
            "probability_row_sum_max": float(np.max(score_row_sums)),
            "output_min": float(np.min(out)),
            "output_max": float(np.max(out)),
        }
        # These loose but useful bounds catch layout/scale mistakes while
        # allowing BF16 rounding, selected exp2/recip, and FP8 packing.
        if (
            comparison["probability_max_abs_vs_fp32_32key"] >= 0.10
            or comparison["pv_max_abs_vs_fp32_from_observed_p"] >= 0.02
            or not 0.75 <= comparison["probability_row_sum_min"]
            or not comparison["probability_row_sum_max"] <= 1.25
        ):
            raise ValueError(f"source panel model comparison outside bounds: {comparison}")
        busy = {
            type(u).__name__: u.busy_cycles - before[type(u).__name__] for u in core.exus if hasattr(u, "busy_cycles")
        }
        if any(
            busy[name] <= 0
            for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        ):
            raise ValueError("MXU0, MXU1 or VPU did not become busy")
        if busy["DmaExecutionUnit"] != 0:
            raise ValueError("DMA ran")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "unit_busy_cycles": busy,
                "comparison": comparison,
                "output_sha256": digest(data[0xC00:0x1400]),
                "packed_probability_sha256": digest(data[0x1400:0x1800]),
                "relayout_probability_sha256": digest(data[0x1800:0x1C00]),
                **({"runtime_q_fp8_sha256": digest(data[0:0x400])} if args.runtime_q else {}),
            }
        )
        if frozen_snapshot is None:
            frozen_snapshot = observed
        elif observed != frozen_snapshot:
            raise ValueError("model VMEM snapshot differs between runs")
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    receipt = {
        "schema": "merlin.attention32_runtime_q_pack_vmem_model.v1"
        if args.runtime_q
        else "merlin.attention32_pretrained_vmem_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "source_sha256": digest(source.read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "atlas_revision": subprocess.check_output(
            ["git", "-C", str(atlas_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "selected_rtl_revision": program_json["selected_rtl_revision"],
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "fixture_sha256": fixture_receipt["fixture_sha256"],
        "fixture_receipt_sha256": digest(args.fixture_receipt.read_bytes()),
        "physical_qk_rhs_sha256": digest(kt_physical.tobytes()),
        "physical_pv_rhs_sha256": digest(v_physical.tobytes()),
        "model_revision": model_revision,
        "model_tree": subprocess.check_output(
            ["git", "-C", str(args.model_root), "rev-parse", "HEAD^{tree}"], text=True
        ).strip(),
        "requires_dram": False,
        "vmem_touched_bytes": touched,
        "vmem_guard_bytes": 8,
        "vmem_snapshot_base": base,
        "initial_vmem_sha256": digest(initial),
        "model_snapshot_sha256": digest(frozen_snapshot),
        "model_snapshot_bytes": len(frozen_snapshot),
        **(
            {
                "source_q_bf16_sha256": digest(q_bf16),
                "expected_runtime_q_fp8_sha256": digest(q.tobytes()),
                "independent_q_pack_oracle_sha256": digest(q_oracle.tobytes()),
                "baseline_snapshot_sha256": digest(baseline_snapshot),
                "target_baseline_output_and_probability_exact": True,
            }
            if args.runtime_q
            else {}
        ),
        "qk_e8m0_output_exponent": -12,
        "pv_e8m0_output_exponent": -16,
        "selected_policy": "unmasked 32-key, sqrt(32), BF16 VPU, E8M0-117 FP8 P",
        "source_equivalence": "none: 32/64 reduction, 32/163 keys, no mask, and different P values",
        "samples": samples,
        "modeled_busy_fraction": {
            "mxu0": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] / samples[0]["device_cycles"],
            "mxu1": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitInner"] / samples[0]["device_cycles"],
            "vpu": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / samples[0]["device_cycles"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.snapshot_out:
        args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot_out.write_bytes(frozen_snapshot)
    print(json.dumps({"program_bytes": len(image), "cycles": samples[0]["device_cycles"], **samples[0]["comparison"]}))


if __name__ == "__main__":
    main()
