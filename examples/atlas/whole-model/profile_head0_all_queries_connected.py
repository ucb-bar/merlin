#!/usr/bin/env python3
"""Qualify full head-0 Q/K/V attention on one retained Core without DRAM."""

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
from build_attention_head0_retain_output_virtual import (
    OUT0_WORD,
    RETAINED_WORD,
)
from build_attention_head0_retain_output_virtual import (
    build as build_retain,
)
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
from build_q_projection_rope_tail18_virtual import (
    A_BASE as QTA_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    COS_BASE as QTCOS_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    PRE0_BASE as QTPRE0_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    PRE1_BASE as QTPRE1_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    SIN_BASE as QTSIN_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    W0_BASE as QTW0_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    W1_BASE as QTW1_BASE,
)
from build_q_projection_rope_tail18_virtual import (
    build as build_q_tail,
)
from build_v_projection_all_keys_virtual import build as build_v_all
from build_v_projection_prefix32_virtual import (
    ATTENTION_V0_0,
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
    parser.add_argument("--q-tail-fixture", type=Path, required=True)
    parser.add_argument("--q-tail-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--v-transpose", choices=("scalar", "xlu"), default="scalar")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--board-package-dir",
        type=Path,
        help="fresh directory for profiled one-flag images and exact connected board uploads",
    )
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
    q_tail_receipt = json.loads(args.q_tail_receipt.read_text())
    if digest(args.all_k_fixture.read_bytes()) != all_k_receipt["fixture_sha256"]:
        raise ValueError("coherent all-K source fixture differs")
    if digest(args.all_v_fixture.read_bytes()) != all_v_receipt["fixture_sha256"]:
        raise ValueError("coherent all-V source fixture differs")
    if (
        digest(args.q_tail_fixture.read_bytes()) != q_tail_receipt["fixture_sha256"]
        or q_tail_receipt["full_head_fixture_sha256"] != hr["fixture_sha256"]
        or q_tail_receipt["generator_sha256"] != digest((directory / "capture_q_projection_tail18.py").read_bytes())
    ):
        raise ValueError("tail-Q source capture differs")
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
    with np.load(args.q_tail_fixture, allow_pickle=False) as f:
        qta_words = f["activation_bf16_words"].copy()
        qta_fp8 = f["activation_fp8"].copy()
        qtw_fp8 = f["weight_fp8"].copy()
        qtcos_words = f["cos_bf16_words"].copy()
        qtsin_words = f["sin_bf16_words"].copy()
        source_q_tail = f["source_q_fp32"].copy()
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
        tail_mask = f["mask"][32:50].copy()
        source_out = f["output_source_fp32"][:32, :64].copy()
        source_out_tail = f["output_source_fp32"][32:50, :64].copy()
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
        or qta_words.shape != (23, 32, 32)
        or qtw_fp8.shape != (23, 64, 32)
        or not np.array_equal(bf16_to_e4m3_words(qta_words, 122), qta_fp8)
        or not np.array_equal(tail_mask, np.arange(163)[None, :] < 114 + np.arange(32, 50)[:, None])
    ):
        raise ValueError("source geometry, mask or activation pack differs")
    v_name = (
        "v_projection_prefix32_xlu_virtual.mlir" if args.v_transpose == "xlu" else "v_projection_prefix32_virtual.mlir"
    )
    sources = [
        directory / "q_projection_rope_prefix32_virtual.mlir",
        directory / "k_projection_rope_prefix32_virtual.mlir",
        directory / "k_projection_rope_prefix_next32_virtual.mlir",
        *(args.all_k_virtual_dir / f"k{block}.mlir" for block in (2, 3, 4, 5)),
        *(args.all_v_virtual_dir / f"v{block}.mlir" for block in range(6)),
        directory / "attention_fullkeys_q0_n64_virtual.mlir",
        directory / "attention_head0_retain_output_virtual.mlir",
        directory / "q_projection_rope_tail18_virtual.mlir",
        directory / "attention_fullkeys_q0_n64_virtual.mlir",
    ]
    if (directory / v_name).read_text() != build_v(vr, args.v_transpose):
        raise ValueError("old V0 source bridge differs")
    if [source.read_text() for source in sources] != [
        build_q(qr),
        build_k(kr),
        build_k_next(knr),
        *(build_k_remaining(all_k_receipt, block) for block in (2, 3, 4, 5)),
        *(build_v_all(all_v_receipt, block) for block in range(6)),
        build_attention(),
        build_retain(),
        build_q_tail(q_tail_receipt),
        build_attention(),
    ]:
        raise ValueError("virtual sources differ from Merlin builders")
    slots = slots_from_source(sources[-1].read_text())
    remaining_slots = [slots_from_virtual(source.read_text()) for source in sources[3:7]]
    all_v_slots = [v_slots_from_virtual(source.read_text()) for source in sources[7:13]]
    retained_slots = slots_from_virtual(sources[14].read_text())
    if (
        slots["q0"][0] != Q0_TARGET * 4
        or slots["q1"][0] != Q1_TARGET * 4
        or slots["k0_0"][0] != K0_TARGET * 4
        or slots["k0_1"][0] != K1_TARGET * 4
        or slots["k1_0"][0] != K1_0_TARGET * 4
        or slots["k1_1"][0] != K1_1_TARGET * 4
        or slots["v0_0"][0] != ATTENTION_V0_0 * 4
        or retained_slots["out0"] != slots["out0"]
        or retained_slots["out1"] != slots["out1"]
        or retained_slots["retained0"][0] != RETAINED_WORD * 4
        or retained_slots["out0"][0] != OUT0_WORD * 4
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
            str(sources[0]),
            "-o",
            os.devnull,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("Q producer did not use registered compiler pipeline")
    board_dir = args.board_package_dir
    if board_dir is not None:
        if board_dir.exists():
            raise ValueError("board package directory must be fresh")
        board_dir.mkdir(parents=True)
    binaries = []
    programs = []
    op_counts = []
    with TemporaryDirectory(dir=task / ".tmp") as temporary:
        for label, source, matmuls in zip(
            (
                "Q0",
                "K0",
                "K1",
                "K2",
                "K3",
                "K4",
                "K5",
                "V0",
                "V1",
                "V2",
                "V3",
                "V4",
                "V5",
                "attention0",
                "retain0",
                "Qtail",
                "attention_tail",
            ),
            sources,
            (46, 60, 60, 60, 106, 46, 46, 60, 60, 60, 106, 46, 46, 24, 0, 46, 24),
        ):
            if board_dir is None:
                machine = Path(temporary) / f"{label}.mlir"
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
            else:
                # The board image goes through the same one-flag Merlin adapter
                # as other no-DRAM tests. The source was checked against its
                # Merlin builder above; bind that exact virtual IR by hash.
                source_receipt = Path(temporary) / f"{label}.source-receipt.json"
                source_receipt.write_text(
                    json.dumps(
                        {
                            "schema": "merlin.smolvla_head0_connected_virtual.v1",
                            "phase": label,
                            "virtual_sha256": digest(source.read_bytes()),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                compiled_dir = Path(temporary) / f"{label}.compiled"
                compiled = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-m",
                            "merlin.compile_cli",
                            "--atlas-bringup-no-dram",
                            "--bringup-profile-kernel-cycles",
                            "--workload",
                            f"smolvla-head0-connected-{label.lower()}",
                            "--bringup-virtual-ir",
                            str(source),
                            "--bringup-source-receipt",
                            str(source_receipt),
                            "--bringup-compiler-bin",
                            str(args.atlas_bin),
                            "--bringup-compiler-source",
                            str(args.atlas_source),
                            "--output",
                            str(compiled_dir),
                            "--run",
                            "none",
                            "--json",
                        ],
                        text=True,
                    )
                )
                if compiled.get("status") != "compiled":
                    raise ValueError(f"one-flag profiled compilation failed for {label}: {compiled}")
                machine = compiled_dir / "compiled.mlir"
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
            if board_dir is not None:
                if image != (compiled_dir / "program.bin").read_bytes():
                    raise ValueError(f"Merlin and Atlas emitted different {label} image bytes")
                (board_dir / f"program-{len(binaries):02d}.bin").write_bytes(image)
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
    qt_pre = [ordered_mxu0(qta_fp8, qtw_fp8[:, half * 32 : (half + 1) * 32], -16, torch) for half in range(2)]
    tx0, tx1 = (bf16_to_float(words) for words in qt_pre)
    qt_cos, qt_sin = bf16_to_float(qtcos_words), bf16_to_float(qtsin_words)
    qt0 = bf16_words(bf16_trunc(bf16_round(tx0 * qt_cos, torch) - bf16_round(tx1 * qt_sin, torch)), torch)
    qt1 = bf16_words(bf16_trunc(bf16_round(tx1 * qt_cos, torch) + bf16_round(tx0 * qt_sin, torch)), torch)
    qt_words = np.concatenate((qt0, qt1), axis=1)
    qt_packed = bf16_to_e4m3_words(qt_words, 121)
    if np.count_nonzero(qt_words[18:]) or np.max(np.abs(bf16_to_float(qt_words[:18]) - source_q_tail[:18])) > 0.5:
        raise ValueError("tail-Q ordered oracle differs from source or padded rows")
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
    q_stage = initial.copy()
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

    kt_float = fp8_to_float(kt)
    v_float = fp8_to_float(v_full[:163])
    tail_mask_full = np.ones((32, 163), dtype=bool)
    tail_mask_full[:18] = tail_mask

    def attention_fp32_oracle(packed_q: np.ndarray, causal_mask: np.ndarray):
        logits = (fp8_to_float(packed_q) @ kt_float) * (2.0**-12 / np.sqrt(64.0))
        logits = np.where(causal_mask, logits, -np.inf)
        exponentials = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        p_reference = exponentials / exponentials.sum(axis=1, keepdims=True)
        return p_reference, (p_reference @ v_float) * 2.0**-6

    p_float_oracle, out_float_oracle = attention_fp32_oracle(q_packed, mask)
    p_tail_oracle, out_tail_oracle = attention_fp32_oracle(qt_packed, tail_mask_full)

    torch.set_num_threads(1)
    runs = []
    board_phases = []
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
        core.arch_state.write_vmem(0, 0, torch.frombuffer(q_stage, dtype=torch.uint8))
        phases = []
        first_attention_target = None
        first_attention_state = None
        retained_state = None
        tail_q_stage = None
        tail_q_expected = None
        previous_board_state = None
        for phase, program in enumerate(programs):
            if phase == 1:
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before != q_expected:
                    raise ValueError("Q state changed before immutable K upload")
                # Reuse producer staging for captured K input/weights and static RoPE constants.
                lo, hi = KA_BASE * 4, (KPRE1_BASE + 512) * 4
                core.arch_state.write_vmem(0, lo, torch.frombuffer(k_stage[lo:hi], dtype=torch.uint8))
                if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != k_stage:
                    raise ValueError("K immutable upload changed unexpected VMEM")
            if phase == 2:
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before != k_expected:
                    raise ValueError("K0 state changed before immutable K1 upload")
                lo, hi = KA_BASE * 4, (KPRE1_BASE + 512) * 4
                core.arch_state.write_vmem(0, lo, torch.frombuffer(kn_stage[lo:hi], dtype=torch.uint8))
                if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != kn_stage:
                    raise ValueError("K1 immutable upload changed unexpected VMEM")
            if 3 <= phase <= 6:
                block = phase - 1
                index = phase - 3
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
            if 7 <= phase <= 12:
                block = phase - 7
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
            if phase == 15:
                if retained_state is None:
                    raise ValueError("first attention output was not retained")
                before = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if before[2048:] != retained_state[2048:]:
                    raise ValueError("retained output changed before immutable Q-tail upload")
                tail_q_stage = retained_state.copy()
                for panel in range(23):
                    a = (QTA_BASE + panel * 512) * 4
                    tail_q_stage[a : a + 2048] = physical_bf16(qta_words[panel])
                    for half, base in enumerate((QTW0_BASE, QTW1_BASE)):
                        w = (base + panel * 256) * 4
                        tail_q_stage[w : w + 1024] = qtw_fp8[panel, half * 32 : (half + 1) * 32].tobytes()
                for address, words in ((QTCOS_BASE, qtcos_words), (QTSIN_BASE, qtsin_words)):
                    tail_q_stage[address * 4 : address * 4 + 2048] = physical_bf16(words)
                tail_mask_pad = np.pad(tail_mask_full, ((0, 0), (0, 29)))
                for tile in range(6):
                    mask_address, _ = slots[f"mask{tile}"]
                    additive = np.where(tail_mask_pad[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
                    tail_q_stage[mask_address : mask_address + 2048] = physical_bf16(additive)
                    core.arch_state.write_vmem(
                        0,
                        mask_address,
                        torch.frombuffer(tail_q_stage[mask_address : mask_address + 2048], dtype=torch.uint8),
                    )
                lo, hi = QTA_BASE * 4, (QTSIN_BASE + 512) * 4
                core.arch_state.write_vmem(0, lo, torch.frombuffer(tail_q_stage[lo:hi], dtype=torch.uint8))
                after_upload = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
                if after_upload[2048:] != tail_q_stage[2048:]:
                    raise ValueError("tail-Q immutable upload changed unexpected VMEM")
                tail_q_expected = tail_q_stage.copy()
                for address, words in (
                    (QTPRE0_BASE, qt_pre[0]),
                    (QTPRE1_BASE, qt_pre[1]),
                    (Q0_TARGET, qt0),
                    (Q1_TARGET, qt1),
                ):
                    tail_q_expected[address * 4 : address * 4 + 2048] = physical_bf16(words)
            staged_board_state = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            if board_dir is not None:
                if seed == 317:
                    uploads = []
                    if phase == 0:
                        if staged_board_state != q_stage:
                            raise ValueError("initial board stage differs from model stage")
                        initial_name = "initial-vmem.bin"
                        (board_dir / initial_name).write_bytes(staged_board_state)
                        uploads.append(
                            {
                                "file": initial_name,
                                "byte": 0,
                                "bytes": 1048576,
                                "sha256": digest(staged_board_state),
                                "kind": "initial_state",
                            }
                        )
                    else:
                        if previous_board_state is None:
                            raise ValueError("missing prior board phase state")
                        # Only changed, word-aligned bytes may be uploaded.
                        # This preserves every numerical intermediate produced
                        # by earlier phases instead of replaying it from host.
                        old_words = np.frombuffer(previous_board_state, dtype="<u4")
                        new_words = np.frombuffer(staged_board_state, dtype="<u4")
                        changed = np.flatnonzero(old_words != new_words)
                        if changed.size:
                            starts = np.r_[changed[0], changed[1:][np.diff(changed) != 1]]
                            ends = np.r_[changed[:-1][np.diff(changed) != 1] + 1, changed[-1] + 1]
                            for segment, (start_word, end_word) in enumerate(zip(starts, ends)):
                                start, end = int(start_word) * 4, int(end_word) * 4
                                payload = staged_board_state[start:end]
                                name = f"upload-{phase:02d}-{segment:03d}.bin"
                                (board_dir / name).write_bytes(payload)
                                uploads.append(
                                    {
                                        "file": name,
                                        "byte": start,
                                        "bytes": len(payload),
                                        "sha256": digest(payload),
                                        "kind": "immutable_phase_input",
                                    }
                                )
                    board_phases.append(
                        {
                            "index": phase,
                            "program_file": f"program-{phase:02d}.bin",
                            "program_bytes": len(binaries[phase]),
                            "program_sha256": digest(binaries[phase]),
                            "staged_vmem_sha256": digest(staged_board_state),
                            "uploads": uploads,
                        }
                    )
                elif digest(staged_board_state) != board_phases[phase]["staged_vmem_sha256"]:
                    raise ValueError(f"second-seed board stage differs at phase {phase}")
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
            if board_dir is not None:
                if seed == 317:
                    expected_name = f"expected-{phase:02d}.bin"
                    (board_dir / expected_name).write_bytes(observed)
                    board_phases[phase]["expected_file"] = expected_name
                    board_phases[phase]["expected_sha256"] = digest(observed)
                elif digest(observed) != board_phases[phase]["expected_sha256"]:
                    raise ValueError(f"second-seed board output differs at phase {phase}")
            previous_board_state = observed
            base_states = (
                q_expected,
                k_expected,
                kn_expected,
                *(state[1] for state in remaining_states),
                *(state[1] for state in v_states),
            )
            if phase <= 12:
                expected = base_states[phase]
            elif phase == 13:
                expected = v_states[-1][1].copy()
            elif phase == 14:
                if first_attention_state is None:
                    raise ValueError("first attention did not complete")
                expected = first_attention_state.copy()
                for half in range(2):
                    address, size = retained_slots[f"retained{half}"]
                    source_address, _ = slots[f"out{half}"]
                    expected[address : address + size] = first_attention_state[source_address : source_address + size]
            elif phase == 15:
                expected = tail_q_expected
            else:
                expected = tail_q_expected.copy()
            phase_target = b""
            diagnostics = {}
            if phase in (13, 16):
                active_mask = mask if phase == 13 else tail_mask_full
                real_rows = 32 if phase == 13 else 18
                p_reference = p_float_oracle if phase == 13 else p_tail_oracle
                out_reference = out_float_oracle if phase == 13 else out_tail_oracle
                source_reference = source_out if phase == 13 else source_out_tail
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
                if np.count_nonzero(p_codes[:real_rows, :163][~active_mask[:real_rows]]) or np.count_nonzero(
                    p_codes[:, 163:]
                ):
                    raise ValueError("masked or padded P lane is nonzero")
                p_float = fp8_to_float(p_codes[:, :163]) * 2.0**-10
                diagnostics["p_max_abs_vs_quantized_fp32"] = float(
                    np.max(np.abs(p_float[:real_rows] - p_reference[:real_rows]))
                )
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
                diagnostics["out_max_abs_vs_quantized_fp32"] = float(
                    np.max(np.abs(output_float[:real_rows] - out_reference[:real_rows]))
                )
                diagnostics["out_max_abs_vs_source_fp32"] = float(
                    np.max(np.abs(output_float[:real_rows] - source_reference))
                )
                if (
                    diagnostics["p_max_abs_vs_quantized_fp32"] > 0.1
                    or diagnostics["out_max_abs_vs_quantized_fp32"] > 0.04
                ):
                    raise ValueError(f"connected attention FP32 oracle drift: {diagnostics}")
                phase_target = b"".join(target_parts)
            if phase >= 3:
                # Full-resident PACK relayout owns the private 2 KiB prefix.
                expected[:2048] = observed[:2048]
            if observed != expected:
                first = next(i for i, (a, b) in enumerate(zip(observed, expected)) if a != b)
                raise ValueError(f"phase {phase} full 1MiB VMEM mismatch at {first:#x}")
            if 3 <= phase <= 6:
                remaining_states[phase - 3] = (remaining_states[phase - 3][0], expected)
            if 7 <= phase <= 12:
                v_states[phase - 7] = (v_states[phase - 7][0], expected)
            if phase == 13:
                first_attention_state = expected.copy()
                first_attention_target = phase_target
            if phase == 14:
                retained_state = expected.copy()
            if phase == 15:
                tail_q_expected = expected.copy()
            cycles = core.cycle_count - start
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            inst = core.arch_state.read_csrf(0xC01) - i0
            profile_cycles = core.arch_state.read_csrf(0xC11) if board_dir is not None else None
            if board_dir is not None and not (0 < profile_cycles <= cycles):
                raise ValueError(f"phase {phase} has no bounded in-program DBG1 cycle interval")
            csr_cycles = core.arch_state.read_csrf(0xC00) - c0
            # In the profiled image the model's C00 register is two ticks
            # behind Core.cycle_count after the final CSR/ECALL sequence. The
            # DBG1 delta is the on-chip interval used by the physical runner.
            cycle_consistent = csr_cycles == cycles if board_dir is None else csr_cycles == cycles - 2
            if not cycle_consistent or inst <= 0 or busy["DmaExecutionUnit"]:
                raise ValueError(
                    f"phase {phase} cycle/instret or zero-DMA gate failed: "
                    f"core_cycles={cycles} csr_cycles={csr_cycles} instret={inst} "
                    f"dma_busy={busy['DmaExecutionUnit']} profile_cycles={profile_cycles}"
                )
            phases.append(
                {
                    "phase": (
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
                        "full163_key_attention_q0",
                        "retain_q0_attention_output",
                        "complete_k720_q_rope_tail18",
                        "full163_key_attention_qtail",
                    )[phase],
                    "cycles": cycles,
                    "instructions": inst,
                    **({"profile_cycles": profile_cycles} if board_dir is not None else {}),
                    "busy_cycles": busy,
                    "full_vmem_sha256": digest(observed),
                    "diagnostics": diagnostics,
                }
            )
            print(f"model seed={seed} phase={phase} cycles={cycles}", file=sys.stderr, flush=True)
            if phase == 16:
                target = (
                    physical_bf16(q_pre[0])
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
                    + first_attention_target
                    + b"".join(
                        first_attention_state[slots[f"out{half}"][0] : slots[f"out{half}"][0] + 2048]
                        for half in range(2)
                    )
                    + physical_bf16(qt_pre[0])
                    + physical_bf16(qt_pre[1])
                    + physical_bf16(qt0)
                    + physical_bf16(qt1)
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
    if board_dir is not None:
        for package_phase, model_phase in zip(board_phases, runs[0]):
            package_phase.update(
                {
                    "name": model_phase["phase"],
                    "model_cycles": model_phase["cycles"],
                    "model_profile_cycles": model_phase["profile_cycles"],
                    "model_instret": model_phase["instructions"],
                }
            )
        board_manifest = {
            "schema": "merlin.atlas_connected_board_episode.v1",
            "workload": "smolvla_head0_all50q_all163kv",
            "mode_flag": "--atlas-bringup-no-dram",
            "profile_flag": "--bringup-profile-kernel-cycles",
            "vmem_bytes": 1048576,
            "imem_limit_bytes": 65536,
            "requires_dram": False,
            "dma_bytes": 0,
            "phase_count": len(board_phases),
            "program_upload_bytes": sum(phase["program_bytes"] for phase in board_phases),
            "activation_upload_bytes": sum(
                upload["bytes"]
                for phase in board_phases
                for upload in phase["uploads"]
                if upload["kind"] == "initial_state"
            ),
            "immutable_upload_bytes": sum(
                upload["bytes"]
                for phase in board_phases
                for upload in phase["uploads"]
                if upload["kind"] == "immutable_phase_input"
            ),
            "phases": board_phases,
        }
        (board_dir / "manifest.json").write_text(json.dumps(board_manifest, indent=2) + "\n")
    if args.target.exists() and args.target.read_bytes() != frozen_target:
        raise ValueError("frozen target differs")
    args.target.write_bytes(frozen_target)
    report = {
        "schema": "merlin.smolvla_head0_all50q_all163kv_connected.v1",
        "execution_tier": "seventeen_registered_compiler_images_sequential_pinned_model",
        "board_runs": 0,
        "source_fixture_sha256": {
            "q": qr["fixture_sha256"],
            "q_tail": q_tail_receipt["fixture_sha256"],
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
        "compiler_pass": (
            "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
            if board_dir is not None
            else "--atlas-compile=program-size-limit-bytes=65536"
        ),
        "mode_flag": "--atlas-bringup-no-dram" if board_dir is not None else None,
        "virtual_source_sha256": [digest(x.read_bytes()) for x in sources],
        "program_sha256": [digest(x) for x in binaries],
        "program_bytes": [len(x) for x in binaries],
        "operation_counts": op_counts,
        "target_sha256": digest(frozen_target),
        "target_layout": (
            "Q0 pre/tile BF16; K0..K5 output FP8; V0..V5 output FP8; "
            "attention0 P FP8/BF16 and PV BF16; retained PV BF16; "
            "Qtail pre/tile BF16; attention-tail P FP8/BF16 and PV BF16"
        ),
        "vmem_capacity_bytes": 1048576,
        "imem_practical_limit_bytes": 65536,
        "requires_dram": False,
        "v_transpose_lowering": args.v_transpose,
        "host_numerical_intermediate": False,
        "first_attention_output_retained_in_vmem": True,
        "first_attention_retained_words": [RETAINED_WORD, RETAINED_WORD + 512],
        "q_real_rows": 50,
        "q_rope_target_policy": "BF16 mul rounds to nearest, BF16 add/sub truncates upper FP32 bits as RTL",
        "q_position_ids": [113, 144],
        "q_tail_position_ids": [145, 162],
        "q_tail_padded_rows": 14,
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
        "q_tail_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(qt_words[:18]) - source_q_tail[:18]))),
        "v_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(v_words) - source_v))),
        "k_max_abs_vs_source_fp32": float(np.max(np.abs(bf16_to_float(np.concatenate((k0, k1), axis=1)) - source_k))),
        "k_next_max_abs_vs_source_fp32": float(
            np.max(np.abs(bf16_to_float(np.concatenate((kn0, kn1), axis=1)) - source_kn))
        ),
        "boundary": (
            "All 50 expert query rows/head0 N64, all163 K keys/head0 N64, and all163 V "
            "keys/head0 N64 are device-produced; first output block remains in VMEM"
        ),
        "softmax_oracle_limit": (
            "BF16 probability bytes come from target execution and are checked by "
            "independent FP8 pack/mask/zero-tail and bounded FP32 oracle drift; "
            "there is no bit-exact independent BF16 softmax oracle"
        ),
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if board_dir is not None:
        (board_dir / "model_receipt.json").write_bytes(args.out.read_bytes())
        manifest_path = board_dir / "manifest.json"
        package_manifest = json.loads(manifest_path.read_text())
        package_manifest["model_receipt_sha256"] = digest(args.out.read_bytes())
        manifest_path.write_text(json.dumps(package_manifest, indent=2) + "\n")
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
