#!/usr/bin/env python3
"""Qualify source-derived Q, all K and all V feeding resident head-0 attention."""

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
from build_k_projection_remaining_virtual import build as build_k_remaining
from build_k_projection_rope_prefix32_virtual import (
    A_BASE as KA_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    COS_BASE as KCOS_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    K0_TARGET,
    K1_TARGET,
)
from build_k_projection_rope_prefix32_virtual import (
    PANELS as K_PANELS,
)
from build_k_projection_rope_prefix32_virtual import (
    PRE0_BASE as KPRE0_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    PRE1_BASE as KPRE1_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    SIN_BASE as KSIN_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    W0_BASE as KW0_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    W1_BASE as KW1_BASE,
)
from build_k_projection_rope_prefix32_virtual import (
    build as build_k,
)
from build_k_projection_rope_prefix_next32_virtual import (
    K0_TARGET as K1_0_TARGET,
)
from build_k_projection_rope_prefix_next32_virtual import (
    K1_TARGET as K1_1_TARGET,
)
from build_k_projection_rope_prefix_next32_virtual import (
    build as build_k_next,
)
from build_q_projection_rope_prefix32_virtual import (
    A_BASE as QA_BASE,
)
from build_q_projection_rope_prefix32_virtual import (
    COS_BASE,
    PRE0_BASE,
    PRE1_BASE,
    Q0_TARGET,
    Q1_TARGET,
    SIN_BASE,
    W0_BASE,
    W1_BASE,
)
from build_q_projection_rope_prefix32_virtual import (
    PANELS as Q_PANELS,
)
from build_q_projection_rope_prefix32_virtual import (
    build as build_q,
)
from build_v_projection_all_keys_virtual import build as build_v_all
from build_v_projection_prefix32_virtual import (
    A_BASE as VA_BASE,
)
from build_v_projection_prefix32_virtual import (
    ATTENTION_V0_0,
    ROW_PACKED,
    TRANSPOSED,
)
from build_v_projection_prefix32_virtual import (
    PANELS as V_PANELS,
)
from build_v_projection_prefix32_virtual import (
    W_BASE as VW_BASE,
)
from build_v_projection_prefix32_virtual import (
    Y_BASE as VY_BASE,
)
from build_v_projection_prefix32_virtual import (
    build as build_v,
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
from profile_k_projection_remaining import block_operands, slots_from_virtual, source_kinds, target_oracle
from profile_v_projection_all_keys import (
    block_operands as v_block_operands,
)
from profile_v_projection_all_keys import (
    slots_from_virtual as v_slots_from_virtual,
)
from profile_v_projection_all_keys import (
    source_kinds as v_source_kinds,
)
from profile_v_projection_all_keys import (
    target_oracle as v_target_oracle,
)


def bf16_round(values: np.ndarray, torch) -> np.ndarray:
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def bf16_words(values: np.ndarray, torch) -> np.ndarray:
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(torch.bfloat16).view(torch.uint16).numpy().copy()


def bf16_trunc(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).copy().view(np.uint32)
    return bf16_to_float((bits >> 16).astype(np.uint16))


def ordered_mxu0(a: np.ndarray, w: np.ndarray, exponent: int, torch) -> np.ndarray:
    acc = np.zeros((32, 32), dtype=np.float32)
    for panel in range(len(a)):
        lhs = torch.from_numpy(a[panel]).view(torch.float8_e4m3fn).float().numpy()
        rhs = torch.from_numpy(w[panel]).view(torch.float8_e4m3fn).float().numpy()
        for k in range(32):
            acc = bf16_round(acc + np.outer(lhs[:, k], rhs[:, k]) * np.float32(2.0**exponent), torch)
    return bf16_words(acc, torch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v-fixture", type=Path, required=True)
    parser.add_argument("--v-receipt", type=Path, required=True)
    parser.add_argument("--q-fixture", type=Path, required=True)
    parser.add_argument("--q-receipt", type=Path, required=True)
    parser.add_argument("--k-fixture", type=Path, required=True)
    parser.add_argument("--k-receipt", type=Path, required=True)
    parser.add_argument("--k-next-fixture", type=Path, required=True)
    parser.add_argument("--k-next-receipt", type=Path, required=True)
    parser.add_argument("--all-k-fixture", type=Path, required=True)
    parser.add_argument("--all-k-receipt", type=Path, required=True)
    parser.add_argument("--all-k-virtual-dir", type=Path, required=True)
    parser.add_argument("--all-v-fixture", type=Path, required=True)
    parser.add_argument("--all-v-receipt", type=Path, required=True)
    parser.add_argument("--all-v-virtual-dir", type=Path, required=True)
    parser.add_argument("--head-fixture", type=Path, required=True)
    parser.add_argument("--head-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--v-transpose", choices=("scalar", "xlu"), default="scalar")
    parser.add_argument(
        "--v3-one-flag-dir", type=Path, help="replay Merlin's full-pass V3 binary in the connected chain"
    )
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
    atlas_root = args.atlas_source
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    receipts = [
        json.loads(path.read_text())
        for path in (args.v_receipt, args.q_receipt, args.k_receipt, args.k_next_receipt, args.head_receipt)
    ]
    vr, qr, kr, knr, hr = receipts
    all_k_receipt = json.loads(args.all_k_receipt.read_text())
    all_v_receipt = json.loads(args.all_v_receipt.read_text())
    if digest(args.all_k_fixture.read_bytes()) != all_k_receipt["fixture_sha256"]:
        raise ValueError("coherent all-K source fixture differs")
    if digest(args.all_v_fixture.read_bytes()) != all_v_receipt["fixture_sha256"]:
        raise ValueError("coherent all-V source fixture differs")
    for path, receipt in zip(
        (args.v_fixture, args.q_fixture, args.k_fixture, args.k_next_fixture, args.head_fixture), receipts
    ):
        if digest(path.read_bytes()) != receipt["fixture_sha256"]:
            raise ValueError(f"source fixture differs: {path}")
    if any(r["full_head_fixture_sha256"] != hr["fixture_sha256"] for r in (vr, qr, kr, knr)):
        raise ValueError("K/Q/V source captures do not match full-head fixture")
    if all_k_receipt["full_head_fixture_sha256"] != hr["fixture_sha256"]:
        raise ValueError("all-K capture does not match full-head fixture")
    if (
        all_v_receipt["full_head_fixture_sha256"] != hr["fixture_sha256"]
        or all_v_receipt["old_v_fixture_sha256"] != vr["fixture_sha256"]
    ):
        raise ValueError("all-V capture does not match full-head or old V0 fixture")
    with np.load(args.all_k_fixture, allow_pickle=False) as f:
        all_k = {name: f[name].copy() for name in f.files}
    if any(digest(value.tobytes()) != all_k_receipt["arrays"][name]["sha256"] for name, value in all_k.items()):
        raise ValueError("all-K source array differs")
    with np.load(args.all_v_fixture, allow_pickle=False) as f:
        all_v = {name: f[name].copy() for name in f.files}
    if any(digest(value.tobytes()) != all_v_receipt["arrays"][name]["sha256"] for name, value in all_v.items()):
        raise ValueError("all-V source array differs")
    with np.load(args.v_fixture, allow_pickle=False) as f:
        va_words = f["activation_bf16_words"].copy()
        va_fp8 = f["activation_fp8"].copy()
        vw_fp8 = f["weight_fp8"].copy()
        source_v = f["source_v_fp32"].copy()
    with np.load(args.q_fixture, allow_pickle=False) as f:
        qa_words = f["activation_bf16_words"].copy()
        qa_fp8 = f["activation_fp8"].copy()
        qw_fp8 = f["weight_fp8"].copy()
        cos_words = f["cos_bf16_words"].copy()
        sin_words = f["sin_bf16_words"].copy()
        source_q = f["source_q_fp32"].copy()
    with np.load(args.k_fixture, allow_pickle=False) as f:
        ka_words = f["activation_bf16_words"].copy()
        ka_fp8 = f["activation_fp8"].copy()
        kw_fp8 = f["weight_fp8"].copy()
        kcos_words = f["cos_bf16_words"].copy()
        ksin_words = f["sin_bf16_words"].copy()
        source_k = f["source_k_fp32"].copy()
    with np.load(args.k_next_fixture, allow_pickle=False) as f:
        kna_words = f["activation_bf16_words"].copy()
        kna_fp8 = f["activation_fp8"].copy()
        knw_fp8 = f["weight_fp8"].copy()
        kncos_words = f["cos_bf16_words"].copy()
        knsin_words = f["sin_bf16_words"].copy()
        source_kn = f["source_k_fp32"].copy()
    with np.load(args.head_fixture, allow_pickle=False) as f:
        kt = f["kt_fp8"].copy()
        source_v_full = f["v_source_fp32"][:, :64].copy()
        mask = f["mask"][:32].copy()
        source_out = f["output_source_fp32"][:32, :64].copy()
    for start, words, packed, weights, cosine, sine, reference in (
        (0, ka_words, ka_fp8, kw_fp8, kcos_words, ksin_words, source_k),
        (32, kna_words, kna_fp8, knw_fp8, kncos_words, knsin_words, source_kn),
    ):
        if not all(
            (
                np.array_equal(all_k["prefix_activation_bf16_words"][:, start : start + 32], words),
                np.array_equal(all_k["prefix_activation_fp8"][:, start : start + 32], packed),
                np.array_equal(all_k["prefix_weight_fp8"], weights),
                np.array_equal(all_k["prefix_cos_bf16_words"][start : start + 32], cosine),
                np.array_equal(all_k["prefix_sin_bf16_words"][start : start + 32], sine),
                np.array_equal(all_k["source_k_fp32"][start : start + 32], reference),
            )
        ):
            raise ValueError("all-K capture does not reproduce earlier K0/K1 fixture bytes")
    if (
        va_words.shape != (30, 32, 32)
        or qa_words.shape != (23, 32, 32)
        or qw_fp8.shape != (23, 64, 32)
        or ka_words.shape != (30, 32, 32)
        or kw_fp8.shape != (30, 64, 32)
        or kna_words.shape != (30, 32, 32)
        or knw_fp8.shape != (30, 64, 32)
        or not np.array_equal(mask, np.arange(163)[None, :] < 114 + np.arange(32)[:, None])
        or not np.array_equal(bf16_to_e4m3_words(va_words, 121), va_fp8)
        or not np.array_equal(bf16_to_e4m3_words(qa_words, 122), qa_fp8)
        or not np.array_equal(bf16_to_e4m3_words(ka_words, 121), ka_fp8)
        or not np.array_equal(bf16_to_e4m3_words(kna_words, 121), kna_fp8)
    ):
        raise ValueError("source geometry, mask or activation pack differs")
    v_name = (
        "v_projection_prefix32_xlu_virtual.mlir" if args.v_transpose == "xlu" else "v_projection_prefix32_virtual.mlir"
    )
    sources = [
        directory / v_name,
        directory / "q_projection_rope_prefix32_virtual.mlir",
        directory / "k_projection_rope_prefix32_virtual.mlir",
        directory / "k_projection_rope_prefix_next32_virtual.mlir",
        *(args.all_k_virtual_dir / f"k{block}.mlir" for block in (2, 3, 4, 5)),
        *(args.all_v_virtual_dir / f"v{block}.mlir" for block in range(6)),
        directory / "attention_fullkeys_q0_n64_virtual.mlir",
    ]
    if [source.read_text() for source in sources] != [
        build_v(vr, args.v_transpose),
        build_q(qr),
        build_k(kr),
        build_k_next(knr),
        *(build_k_remaining(all_k_receipt, block) for block in (2, 3, 4, 5)),
        *(build_v_all(all_v_receipt, block) for block in range(6)),
        build_attention(),
    ]:
        raise ValueError("virtual sources differ from Merlin builders")
    slots = slots_from_source(sources[-1].read_text())
    remaining_slots = [slots_from_virtual(source.read_text()) for source in sources[4:8]]
    all_v_slots = [v_slots_from_virtual(source.read_text()) for source in sources[8:14]]
    if (
        slots["q0"][0] != Q0_TARGET * 4
        or slots["q1"][0] != Q1_TARGET * 4
        or slots["k0_0"][0] != K0_TARGET * 4
        or slots["k0_1"][0] != K1_TARGET * 4
        or slots["k1_0"][0] != K1_0_TARGET * 4
        or slots["k1_1"][0] != K1_1_TARGET * 4
        or slots["v0_0"][0] != ATTENTION_V0_0 * 4
        or any(
            all_v_slots[block][f"v{half}_target"] != slots[f"v{half}_{block}"]
            for block in range(6)
            for half in range(2)
        )
    ):
        raise ValueError("K/Q/V producer-to-attention slot ABI differs")
    model_git_dir = args.model_root / ".git"
    if not model_git_dir.exists():
        model_git_dir = args.model_root.with_name("npu-model") / ".git"
    model_git = ["git", f"--git-dir={model_git_dir}", f"--work-tree={args.model_root}"]
    model_revision = subprocess.check_output([*model_git, "rev-parse", "HEAD"], text=True).strip()
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if (
        model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output([*model_git, "status", "--porcelain"])
        or subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"])
        or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())
    ):
        raise ValueError("unpinned or dirty compiler/model source")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    pipeline = subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--atlas-compile",
            "--dump-pass-pipeline",
            str(sources[1]),
            "-o",
            os.devnull,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("Q producer did not use registered compiler pipeline")
    binaries = []
    programs = []
    op_counts = []
    with TemporaryDirectory(dir=task / ".tmp") as temporary:
        for label, source, matmuls in zip(
            ("V", "Q", "K0", "K1", "K2", "K3", "K4", "K5", "V0", "V1", "V2", "V3", "V4", "V5", "attention"),
            sources,
            (30, 46, 60, 60, 60, 106, 46, 46, 60, 60, 60, 106, 46, 46, 24),
        ):
            machine = Path(temporary) / f"{label}.mlir"
            if label == "V3" and args.v3_one_flag_dir is not None:
                one_flag_receipt = json.loads((args.v3_one_flag_dir / "receipt.json").read_text())
                if (
                    one_flag_receipt["mode_flag"] != "--atlas-bringup-no-dram"
                    or one_flag_receipt["virtual_sha256"] != digest(source.read_bytes())
                    or one_flag_receipt["source_receipt_sha256"]
                    != digest(source.with_suffix(".source_receipt.json").read_bytes())
                    or one_flag_receipt["compiler_source_revision"] != atlas_revision
                    or one_flag_receipt["compiler_tool_sha256"] != digest((args.atlas_bin / "atlas-opt").read_bytes())
                    or one_flag_receipt["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
                    or one_flag_receipt["dma_instruction_count"] != 0
                    or one_flag_receipt["requires_dram"]
                    or "precise-resident-slots=true" not in one_flag_receipt["compiler_pass"]
                    or "prefetch-resident-weights=true" not in one_flag_receipt["compiler_pass"]
                ):
                    raise ValueError("V3 override is not the admitted one-flag full-pass program")
                machine = args.v3_one_flag_dir / "compiled.mlir"
            else:
                subprocess.run(
                    [
                        str(args.atlas_bin / "atlas-opt"),
                        "--atlas-compile=program-size-limit-bytes=65536",
                        str(source),
                        "-o",
                        str(machine),
                    ],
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
            if label == "V3" and args.v3_one_flag_dir is not None:
                if (
                    image != (args.v3_one_flag_dir / "program.bin").read_bytes()
                    or digest(image) != one_flag_receipt["program_sha256"]
                ):
                    raise ValueError("V3 one-flag image differs from independently emitted machine IR")
            operations = [row["operation"] for row in program["instructions"]]
            if (
                len(image) >= 65536
                or operations.count("atlas.mxu_matmul") != matmuls
                or any("dma" in op for op in operations)
                or program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
            ):
                raise ValueError(f"{label} program image, DMA, or selected RTL differs")
            binaries.append(image)
            op_counts.append({name: operations.count(name) for name in sorted(set(operations))})
            programs.append(
                InstantiableProgram(
                    [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
                )
            )

    v_words = ordered_mxu0(va_fp8, vw_fp8, -15, torch)
    v_packed = bf16_to_e4m3_words(v_words, 121)
    q_pre = [ordered_mxu0(qa_fp8, qw_fp8[:, half * 32 : (half + 1) * 32], -16, torch) for half in range(2)]
    x0, x1 = (bf16_to_float(words) for words in q_pre)
    cosine, sine = bf16_to_float(cos_words), bf16_to_float(sin_words)
    q0 = bf16_words(bf16_trunc(bf16_round(x0 * cosine, torch) - bf16_round(x1 * sine, torch)), torch)
    q1 = bf16_words(bf16_trunc(bf16_round(x1 * cosine, torch) + bf16_round(x0 * sine, torch)), torch)
    q_packed = np.concatenate((bf16_to_e4m3_words(q0, 121), bf16_to_e4m3_words(q1, 121)), axis=1)
    k_pre = [ordered_mxu0(ka_fp8, kw_fp8[:, half * 32 : (half + 1) * 32], -12, torch) for half in range(2)]
    kx0, kx1 = (bf16_to_float(words) for words in k_pre)
    kcos, ksin = bf16_to_float(kcos_words), bf16_to_float(ksin_words)
    k0 = bf16_words(bf16_trunc(bf16_round(kx0 * kcos, torch) - bf16_round(kx1 * ksin, torch)), torch)
    k1 = bf16_words(bf16_trunc(bf16_round(kx1 * kcos, torch) + bf16_round(kx0 * ksin, torch)), torch)
    k_packed = (bf16_to_e4m3_words(k0, 121), bf16_to_e4m3_words(k1, 121))
    kn_pre = [ordered_mxu0(kna_fp8, knw_fp8[:, half * 32 : (half + 1) * 32], -12, torch) for half in range(2)]
    knx0, knx1 = (bf16_to_float(words) for words in kn_pre)
    kncos, knsin = bf16_to_float(kncos_words), bf16_to_float(knsin_words)
    kn0 = bf16_words(bf16_trunc(bf16_round(knx0 * kncos, torch) - bf16_round(knx1 * knsin, torch)), torch)
    kn1 = bf16_words(bf16_trunc(bf16_round(knx1 * kncos, torch) + bf16_round(knx0 * knsin, torch)), torch)
    kn_packed = (bf16_to_e4m3_words(kn0, 121), bf16_to_e4m3_words(kn1, 121))
    if (
        np.max(np.abs(bf16_to_float(v_words) - source_v)) > 0.1
        or np.max(np.abs(bf16_to_float(np.concatenate((q0, q1), axis=1)) - source_q)) > 0.5
        or np.max(np.abs(bf16_to_float(np.concatenate((k0, k1), axis=1)) - source_k)) > 0.5
        or np.max(np.abs(bf16_to_float(np.concatenate((kn0, kn1), axis=1)) - source_kn)) > 0.5
    ):
        raise ValueError("quantized producer drift exceeds bounded FP32 diagnostic")
    kt[:32, :32] = k_packed[0].T
    kt[32:64, :32] = k_packed[1].T
    kt[:32, 32:64] = kn_packed[0].T
    kt[32:64, 32:64] = kn_packed[1].T
    remaining_operands = [block_operands(all_k, block) for block in (2, 3, 4, 5)]
    remaining_oracles = [
        target_oracle(operands, block, torch) for block, operands in zip((2, 3, 4, 5), remaining_operands)
    ]
    v_operands = [v_block_operands(all_v, block) for block in range(6)]
    v_oracles = [v_target_oracle(operands, all_v_receipt, block, torch) for block, operands in enumerate(v_operands)]
    if not np.array_equal(v_oracles[0]["v0_target"], v_packed.T):
        raise ValueError("all-V ordered oracle does not reproduce old V0 target")
    v_full = np.zeros((192, 64), dtype=np.uint8)
    for block, oracle in enumerate(v_oracles):
        for half in range(2):
            v_full[block * 32 : (block + 1) * 32, half * 32 : (half + 1) * 32] = oracle[f"v{half}_target"].T
    if not np.array_equal(all_v["source_v_fp32"], source_v_full):
        raise ValueError("all-V source differs from full-head V operand")
    for block, oracle in zip((2, 3, 4, 5), remaining_oracles):
        valid = min(32, 163 - block * 32)
        for half in range(2):
            kt[half * 32 : (half + 1) * 32, block * 32 : block * 32 + valid] = oracle[f"k{half}_target"][:valid].T
    v_pad = v_full
    mask_pad = np.pad(mask, ((0, 0), (0, 29)))

    initial = bytearray(b"\xcd" * 1048576)

    def stage(name: str, data: bytes) -> None:
        address, size = slots[name]
        if len(data) != size:
            raise ValueError(f"attention slot {name} has wrong size")
        initial[address : address + size] = data

    stage("q0", b"\xa5" * 2048)
    stage("q1", b"\xa5" * 2048)
    for tile in range(6):
        for half in range(2):
            stage(f"k{tile}_{half}", b"\xa5" * 1024)
        additive = np.where(mask_pad[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
        stage(f"mask{tile}", physical_bf16(additive))
        for output in range(2):
            stage(f"v{output}_{tile}", b"\xa5" * 1024)
        stage(f"p{tile}", b"\xa5" * 1024)
        stage(f"p_bf16_{tile}", b"\xa5" * 2048)
    for output in range(2):
        stage(f"out{output}", b"\xa5" * 2048)
    for panel in range(V_PANELS):
        a = (VA_BASE + panel * 512) * 4
        w = (VW_BASE + panel * 256) * 4
        initial[a : a + 2048] = physical_bf16(va_words[panel])
        initial[w : w + 1024] = vw_fp8[panel].tobytes()
    for address, size in ((VY_BASE, 2048), (ROW_PACKED, 1024), (TRANSPOSED, 1024)):
        initial[address * 4 : address * 4 + size] = b"\xa5" * size
    v_expected = initial.copy()
    for address, data in (
        (VY_BASE, physical_bf16(v_words)),
        (ROW_PACKED, v_packed.tobytes()),
        (TRANSPOSED, v_packed.T.tobytes()),
        (ATTENTION_V0_0, v_packed.T.tobytes()),
    ):
        v_expected[address * 4 : address * 4 + len(data)] = data

    q_stage = v_expected.copy()
    for panel in range(Q_PANELS):
        a = (QA_BASE + panel * 512) * 4
        q_stage[a : a + 2048] = physical_bf16(qa_words[panel])
        for half, base in enumerate((W0_BASE, W1_BASE)):
            w = (base + panel * 256) * 4
            q_stage[w : w + 1024] = qw_fp8[panel, half * 32 : (half + 1) * 32].tobytes()
    for address, data in ((COS_BASE, physical_bf16(cos_words)), (SIN_BASE, physical_bf16(sin_words))):
        q_stage[address * 4 : address * 4 + len(data)] = data
    for address in (PRE0_BASE, PRE1_BASE):
        q_stage[address * 4 : address * 4 + 2048] = b"\xa5" * 2048
    q_expected = q_stage.copy()
    for address, words in ((PRE0_BASE, q_pre[0]), (PRE1_BASE, q_pre[1]), (Q0_TARGET, q0), (Q1_TARGET, q1)):
        q_expected[address * 4 : address * 4 + 2048] = physical_bf16(words)

    k_stage = q_expected.copy()
    for panel in range(K_PANELS):
        a = (KA_BASE + panel * 512) * 4
        k_stage[a : a + 2048] = physical_bf16(ka_words[panel])
        for half, base in enumerate((KW0_BASE, KW1_BASE)):
            w = (base + panel * 256) * 4
            k_stage[w : w + 1024] = kw_fp8[panel, half * 32 : (half + 1) * 32].tobytes()
    for address, data in ((KCOS_BASE, physical_bf16(kcos_words)), (KSIN_BASE, physical_bf16(ksin_words))):
        k_stage[address * 4 : address * 4 + len(data)] = data
    for address in (KPRE0_BASE, KPRE1_BASE):
        k_stage[address * 4 : address * 4 + 2048] = b"\xa5" * 2048
    k_expected = k_stage.copy()
    for address, data in (
        (KPRE0_BASE, physical_bf16(k_pre[0])),
        (KPRE1_BASE, physical_bf16(k_pre[1])),
        (K0_TARGET, k_packed[0].tobytes()),
        (K1_TARGET, k_packed[1].tobytes()),
    ):
        k_expected[address * 4 : address * 4 + len(data)] = data
    kn_stage = k_expected.copy()
    for panel in range(K_PANELS):
        a = (KA_BASE + panel * 512) * 4
        kn_stage[a : a + 2048] = physical_bf16(kna_words[panel])
        for half, base in enumerate((KW0_BASE, KW1_BASE)):
            w = (base + panel * 256) * 4
            kn_stage[w : w + 1024] = knw_fp8[panel, half * 32 : (half + 1) * 32].tobytes()
    for address, data in ((KCOS_BASE, physical_bf16(kncos_words)), (KSIN_BASE, physical_bf16(knsin_words))):
        kn_stage[address * 4 : address * 4 + len(data)] = data
    for address in (KPRE0_BASE, KPRE1_BASE):
        kn_stage[address * 4 : address * 4 + 2048] = b"\xa5" * 2048
    kn_expected = kn_stage.copy()
    for address, data in (
        (KPRE0_BASE, physical_bf16(kn_pre[0])),
        (KPRE1_BASE, physical_bf16(kn_pre[1])),
        (K1_0_TARGET, kn_packed[0].tobytes()),
        (K1_1_TARGET, kn_packed[1].tobytes()),
    ):
        kn_expected[address * 4 : address * 4 + len(data)] = data

    remaining_states = []
    retained = kn_expected
    for block, slot_map, operands, oracle in zip((2, 3, 4, 5), remaining_slots, remaining_operands, remaining_oracles):
        staged = retained.copy()

        def put(state: bytearray, name: str, data: bytes) -> None:
            address, size = slot_map[name]
            if len(data) != size:
                raise ValueError(f"K{block} {name} staged size differs")
            state[address : address + size] = data

        for tag in source_kinds(block):
            for panel in range(30 if tag == "prefix" else 23):
                put(staged, f"{tag}_a{panel}", physical_bf16(operands[f"{tag}_a_words"][panel]))
                for half in range(2):
                    put(
                        staged,
                        f"{tag}_w{half}_{panel}",
                        operands[f"{tag}_w_fp8"][panel, half * 32 : (half + 1) * 32].tobytes(),
                    )
        put(staged, "cos", physical_bf16(operands["cos_words"]))
        put(staged, "sin", physical_bf16(operands["sin_words"]))
        expected_state = staged.copy()
        for name, value in oracle.items():
            put(
                expected_state,
                name,
                value.tobytes() if name.endswith("target") else physical_bf16(value),
            )
        remaining_states.append((staged, expected_state))
        retained = expected_state

    v_states = []
    for block, slot_map, operands, oracle in zip(range(6), all_v_slots, v_operands, v_oracles):
        staged = retained.copy()

        def put_v(state: bytearray, name: str, data: bytes) -> None:
            address, size = slot_map[name]
            if len(data) != size:
                raise ValueError(f"V{block} {name} size differs")
            state[address : address + size] = data

        for tag in v_source_kinds(block):
            for panel in range(30 if tag == "prefix" else 23):
                put_v(staged, f"{tag}_a{panel}", physical_bf16(operands[f"{tag}_a_words"][panel]))
                for half in range(2):
                    put_v(
                        staged,
                        f"{tag}_w{half}_{panel}",
                        operands[f"{tag}_w_fp8"][panel, half * 32 : (half + 1) * 32].tobytes(),
                    )
        expected_state = staged.copy()
        for name, value in oracle.items():
            if name in slot_map:
                put_v(
                    expected_state,
                    name,
                    physical_bf16(value) if name in ("prefix_tmp", "y") else value.tobytes(),
                )
        v_states.append((staged, expected_state))
        retained = expected_state

    q_float = fp8_to_float(q_packed)
    kt_float = fp8_to_float(kt)
    v_float = fp8_to_float(v_full[:163])
    logits = (q_float @ kt_float) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_float_oracle = exp / exp.sum(axis=1, keepdims=True)
    out_float_oracle = (p_float_oracle @ v_float) * 2.0**-6

    torch.set_num_threads(1)
    runs = []
    frozen_target = None
    frozen_vmem = None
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
        for phase, program in enumerate(programs):
            if phase == 1:
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before != v_expected:
                    raise ValueError("V state changed before immutable Q upload")
                # Only source Q inputs, weights and static positional constants are uploaded.
                for a, b in ((QA_BASE * 4, (PRE1_BASE + 512) * 4),):
                    core.arch_state.write_vmem(0, a, torch.frombuffer(q_stage[a:b], dtype=torch.uint8))
                if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != q_stage:
                    raise ValueError("Q immutable upload changed unexpected VMEM")
            if phase == 2:
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before != q_expected:
                    raise ValueError("Q state changed before immutable K upload")
                # Reuse producer staging for captured K input/weights and static RoPE constants.
                lo, hi = KA_BASE * 4, (KPRE1_BASE + 512) * 4
                core.arch_state.write_vmem(0, lo, torch.frombuffer(k_stage[lo:hi], dtype=torch.uint8))
                if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != k_stage:
                    raise ValueError("K immutable upload changed unexpected VMEM")
            if phase == 3:
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before != k_expected:
                    raise ValueError("K0 state changed before immutable K1 upload")
                lo, hi = KA_BASE * 4, (KPRE1_BASE + 512) * 4
                core.arch_state.write_vmem(0, lo, torch.frombuffer(kn_stage[lo:hi], dtype=torch.uint8))
                if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != kn_stage:
                    raise ValueError("K1 immutable upload changed unexpected VMEM")
            if 4 <= phase <= 7:
                block = phase - 2
                index = phase - 4
                slot_map = remaining_slots[index]
                staged, _ = remaining_states[index]
                previous = kn_expected if index == 0 else remaining_states[index - 1][1]
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before[2048:] != previous[2048:]:
                    raise ValueError(f"K{block} previous state changed before immutable upload")
                for tag in source_kinds(block):
                    for panel in range(30 if tag == "prefix" else 23):
                        for name in (f"{tag}_a{panel}", f"{tag}_w0_{panel}", f"{tag}_w1_{panel}"):
                            address, size = slot_map[name]
                            core.arch_state.write_vmem(
                                0,
                                address,
                                torch.frombuffer(staged[address : address + size], dtype=torch.uint8),
                            )
                for name in ("cos", "sin"):
                    address, size = slot_map[name]
                    core.arch_state.write_vmem(
                        0,
                        address,
                        torch.frombuffer(staged[address : address + size], dtype=torch.uint8),
                    )
                after_upload = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if after_upload[2048:] != staged[2048:]:
                    raise ValueError(f"K{block} immutable upload changed unexpected VMEM")
            if 8 <= phase <= 13:
                block = phase - 8
                staged, _ = v_states[block]
                previous = remaining_states[-1][1] if block == 0 else v_states[block - 1][1]
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before[2048:] != previous[2048:]:
                    raise ValueError(f"V{block} previous state changed before immutable upload")
                slot_map = all_v_slots[block]
                for tag in v_source_kinds(block):
                    for panel in range(30 if tag == "prefix" else 23):
                        for name in (f"{tag}_a{panel}", f"{tag}_w0_{panel}", f"{tag}_w1_{panel}"):
                            address, size = slot_map[name]
                            core.arch_state.write_vmem(
                                0,
                                address,
                                torch.frombuffer(staged[address : address + size], dtype=torch.uint8),
                            )
                after_upload = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if after_upload[2048:] != staged[2048:]:
                    raise ValueError(f"V{block} immutable upload changed unexpected VMEM")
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
            expected = (
                v_expected,
                q_expected,
                k_expected,
                kn_expected,
                *(state[1] for state in remaining_states),
                *(state[1] for state in v_states),
                v_states[-1][1].copy(),
            )[phase]
            phase_target = b""
            diagnostics = {}
            if phase == 14:
                p_tiles = []
                target_parts = []
                for tile in range(6):
                    p_address, _ = slots[f"p{tile}"]
                    b_address, _ = slots[f"p_bf16_{tile}"]
                    p_bytes = observed[p_address : p_address + 1024]
                    b_bytes = observed[b_address : b_address + 2048]
                    codes = np.frombuffer(p_bytes, dtype=np.uint8).reshape(32, 32)
                    words = logical_bf16(b_bytes)
                    if not np.array_equal(codes, bf16_to_e4m3_words(words, 117)):
                        raise ValueError(f"P{tile} differs from independent pack oracle")
                    expected[p_address : p_address + 1024] = p_bytes
                    expected[b_address : b_address + 2048] = b_bytes
                    p_tiles.append(codes)
                    target_parts.extend((p_bytes, b_bytes))
                p_codes = np.concatenate(p_tiles, axis=1)
                if np.count_nonzero(p_codes[:, :163][~mask]) or np.count_nonzero(p_codes[:, 163:]):
                    raise ValueError("masked or padded P lane is nonzero")
                p_float = fp8_to_float(p_codes[:, :163]) * 2.0**-10
                diagnostics["p_max_abs_vs_quantized_fp32"] = float(np.max(np.abs(p_float - p_float_oracle)))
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
                output_float = bf16_to_float(np.concatenate(output_words, axis=1))
                diagnostics["out_max_abs_vs_quantized_fp32"] = float(np.max(np.abs(output_float - out_float_oracle)))
                diagnostics["out_max_abs_vs_source_fp32"] = float(np.max(np.abs(output_float - source_out)))
                if (
                    diagnostics["p_max_abs_vs_quantized_fp32"] > 0.1
                    or diagnostics["out_max_abs_vs_quantized_fp32"] > 0.04
                ):
                    raise ValueError(f"connected attention FP32 oracle drift: {diagnostics}")
                phase_target = b"".join(target_parts)
            if phase >= 4:
                # Full-resident PACK relayout owns the private 2 KiB prefix.
                expected[:2048] = observed[:2048]
            if observed != expected:
                first = next(i for i, (a, b) in enumerate(zip(observed, expected)) if a != b)
                raise ValueError(f"phase {phase} full 1MiB VMEM mismatch at {first:#x}")
            if 4 <= phase <= 7:
                remaining_states[phase - 4] = (remaining_states[phase - 4][0], expected)
            if 8 <= phase <= 13:
                v_states[phase - 8] = (v_states[phase - 8][0], expected)
            cycles = core.cycle_count - start
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            inst = core.arch_state.read_csrf(0xC01) - i0
            if core.arch_state.read_csrf(0xC00) - c0 != cycles or inst <= 0 or busy["DmaExecutionUnit"]:
                raise ValueError("cycle/instret or zero-DMA gate failed")
            phases.append(
                {
                    "phase": (
                        "complete_k960_v",
                        "complete_k720_q_rope",
                        "complete_k960_k_rope",
                        "complete_k960_k_rope_next32",
                        "complete_k960_k2_rope",
                        "mixed_prefix_expert_k3_rope",
                        "complete_k720_k4_rope",
                        "tail_k720_k5_rope",
                        "all_v0_k960",
                        "all_v1_k960",
                        "all_v2_k960",
                        "all_v3_mixed_prefix_expert",
                        "all_v4_k720",
                        "all_v5_k720_tail",
                        "full163_key_attention",
                    )[phase],
                    "cycles": cycles,
                    "instructions": inst,
                    "busy_cycles": busy,
                    "full_vmem_sha256": digest(observed),
                    "diagnostics": diagnostics,
                }
            )
            print(f"model seed={seed} phase={phase} cycles={cycles}", file=sys.stderr, flush=True)
            if phase == 14:
                target = (
                    physical_bf16(v_words)
                    + v_packed.tobytes()
                    + v_packed.T.tobytes()
                    + physical_bf16(q_pre[0])
                    + physical_bf16(q_pre[1])
                    + physical_bf16(q0)
                    + physical_bf16(q1)
                    + physical_bf16(k_pre[0])
                    + physical_bf16(k_pre[1])
                    + k_packed[0].tobytes()
                    + k_packed[1].tobytes()
                    + physical_bf16(kn_pre[0])
                    + physical_bf16(kn_pre[1])
                    + kn_packed[0].tobytes()
                    + kn_packed[1].tobytes()
                    + b"".join(oracle[f"k{half}_target"].tobytes() for oracle in remaining_oracles for half in range(2))
                    + b"".join(oracle[f"v{half}_target"].tobytes() for oracle in v_oracles for half in range(2))
                    + phase_target
                )
                if frozen_target is None:
                    frozen_target, frozen_vmem = target, observed
                elif target != frozen_target or observed != frozen_vmem:
                    raise ValueError("connected target or full VMEM differs across seeds")
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("two pinned connected runs/counters differ")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen target differs")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.smolvla_head0_q_all_k_all_v_attention_connected.v1",
        "execution_tier": "fifteen_registered_compiler_images_sequential_pinned_model",
        "board_runs": 0,
        "source_fixture_sha256": {
            "q": qr["fixture_sha256"],
            "k": kr["fixture_sha256"],
            "k_next": knr["fixture_sha256"],
            "all_k": all_k_receipt["fixture_sha256"],
            "all_v": all_v_receipt["fixture_sha256"],
            "v": vr["fixture_sha256"],
            "attention": hr["fixture_sha256"],
        },
        "model_revision": model_revision,
        "atlas_source_revision": atlas_revision,
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "selected_rtl_revision": inventory["selected_sources"]["rtl_revision"],
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "compiler_pass": "--atlas-compile=program-size-limit-bytes=65536",
        "v3_one_flag_receipt_sha256": digest((args.v3_one_flag_dir / "receipt.json").read_bytes())
        if args.v3_one_flag_dir is not None
        else None,
        "virtual_source_sha256": [digest(x.read_bytes()) for x in sources],
        "program_sha256": [digest(x) for x in binaries],
        "program_bytes": [len(x) for x in binaries],
        "operation_counts": op_counts,
        "target_sha256": digest(frozen_target),
        "vmem_capacity_bytes": 1048576,
        "imem_practical_limit_bytes": 65536,
        "requires_dram": False,
        "v_transpose_lowering": args.v_transpose,
        "host_numerical_intermediate": False,
        "q_rope_target_policy": "BF16 mul rounds to nearest, BF16 add/sub truncates upper FP32 bits as RTL",
        "q_position_ids": [113, 144],
        "k_position_ids": [0, 31],
        "k_next_position_ids": [32, 63],
        "remaining_k_blocks": [2, 3, 4, 5],
        "all_v_blocks": [0, 1, 2, 3, 4, 5],
        "all_k_source_capture_stack": all_k_receipt["capture_stack"],
        "all_v_source_capture_stack": all_v_receipt["capture_stack"],
        "all_k_k0_k1_source_bytes_match": True,
        "all_v_v0_source_bytes_match": True,
        "checked_vmem_bytes_after_full_resident_phases": 1048576 - 2048,
        "excluded_private_pack_scratch_bytes": [0, 2048],
        "q_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(np.concatenate((q0, q1), axis=1)) - source_q))),
        "v_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(v_words) - source_v))),
        "k_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(np.concatenate((k0, k1), axis=1)) - source_k))),
        "k_next_max_abs_vs_source_fp32": float(
            np.max(np.abs(bf16_to_float(np.concatenate((kn0, kn1), axis=1)) - source_kn))
        ),
        "boundary": (
            "Q first32 rows/head0 N64, all163 K keys/head0 N64, and all163 V "
            "keys/head0 N64 are device-produced; remaining 18 query rows are separate"
        ),
        "softmax_oracle_limit": (
            "BF16 probability bytes come from target execution and are checked by "
            "independent FP8 pack/mask/zero-tail and bounded FP32 oracle drift; "
            "there is no bit-exact independent BF16 softmax oracle"
        ),
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_bytes": report["program_bytes"],
                "cycles": [phase["cycles"] for phase in runs[0]],
                "target_sha256": report["target_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
