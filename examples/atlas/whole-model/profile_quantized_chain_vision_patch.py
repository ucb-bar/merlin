#!/usr/bin/env python3
"""Replay SmolVLA's SigLIP patch embedding (32 no-DRAM phases) in npu_model.

The oracle checks the zero-copy identity of every raw BF16 image band with
its 24 physical K32 panel tiles, predicts every byte each phase writes (MXU0
from the independent ordered-FMA library; BF16 VPU via npu_model
RtlNumerics), and two randomized-architectural replays must equal it over the
full 1 MiB after every phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from generate_quantized_chain_vision_layer_phases import scale_bits, sha
from generate_quantized_chain_vision_patch_phases import (
    ACTIVATION_CODE,
    HIDDEN,
    M_BLOCKS,
    PANELS,
    PHASE_BLOCKS,
    PHASE_TILES,
    QUANTIZATION_ID,
    SCHEMA,
    TOKENS,
    WEIGHT_CODE,
    Layout,
    load_fixture,
    phase_names,
)
from layer_phase_replay import (
    MODEL_SCHEMA,
    PhaseSpec,
    Upload,
    default_workers,
    load_programs,
    replay_parallel,
    summarize,
    write_state_manifest,
)
from profile_quantized_chain_vision_layer import as_float, bf16_floor, stats, upload_accounting
from vision_phase_oracle import (
    ORACLE_COMPONENTS,
    Oracle,
    bf16_words_of,
    broadcast_tiles,
    physical,
    splat,
    tiles,
    words_tensor,
)

FILL = 0xCD
MARK = 0xA5


def build_oracle(arrays: dict[str, np.ndarray], ctx: Oracle) -> dict:
    R = ctx.R
    names = phase_names()
    image = arrays["image_bf16_words"]  # [3, 512, 512]
    bands = image.reshape(3, M_BLOCKS, 16, 512).transpose(1, 0, 2, 3)  # [m][c][16 rows][512]
    raw_bands = [np.ascontiguousarray(bands[m]).astype("<u2").tobytes() for m in range(M_BLOCKS)]
    # Logical K32 panel p = (channel, row pair): patch i, k = kernel_row * 16 + kernel_column.
    panels = (
        bands.reshape(M_BLOCKS, 3, 8, 2, 32, 16)  # [m][c][row pair][kernel row][patch][kernel column]
        .transpose(0, 1, 2, 4, 3, 5)
        .reshape(M_BLOCKS, PANELS, 32, 32)
    )
    for m in range(M_BLOCKS):
        if physical(panels[m]) != raw_bands[m]:
            raise ValueError(f"raw image band {m} is not its 24 physical K32 panel tiles")
    weight = tiles(arrays["weight_fp8"])  # [24 n][24 p]
    ctx.census("patch_weight", weight)
    bias = broadcast_tiles(arrays["bias_fp32"])
    position = tiles(bf16_words_of(arrays["position_embedding_fp32"]))  # [32 m][24 n]
    a8 = ctx.census("patch_activation", ctx.pack(words_tensor(panels), ACTIVATION_CODE))
    raw = ctx.dots(
        np.broadcast_to(a8[:, None], (M_BLOCKS, PANELS, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
        np.broadcast_to(weight[None], (M_BLOCKS, PANELS, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
    ).reshape(M_BLOCKS, PANELS, 32, 32)
    conv = R.add(
        R.mul(words_tensor(raw), splat(scale_bits(ACTIVATION_CODE + WEIGHT_CODE - 254))), words_tensor(bias)[None]
    )
    embeddings = R.add(conv, words_tensor(position))
    words = embeddings.contiguous().view(torch.int16).numpy().view(np.uint16)
    writes = {name: [] for name in names}
    for m0 in range(0, M_BLOCKS, PHASE_BLOCKS):
        for n0 in range(0, PANELS, PHASE_TILES):
            for b in range(PHASE_BLOCKS):
                for n in range(n0, n0 + PHASE_TILES):
                    writes[f"patch_m{m0:02d}_n{n0:02d}"].append((Layout.out(b, n), physical(words[m0 + b, n])))
    initial = bytearray([FILL]) * 1048576
    initial[Layout.W : Layout.BIAS] = weight.tobytes()
    initial[Layout.BIAS : Layout.STRIP] = physical(bias)
    initial[Layout.STRIP : Layout.POS] = raw_bands[0] + raw_bands[1]
    initial[Layout.POS : Layout.OUT] = physical(position[0:2])
    initial[Layout.OUT : Layout.END] = bytes([MARK]) * (Layout.END - Layout.OUT)
    specs = []
    for name in names:
        m0, n0 = (int(part[1:]) for part in name.split("_")[1:])
        uploads: tuple = ()
        if m0 and n0 == 0:
            uploads = (
                Upload(Layout.STRIP, raw_bands[m0] + raw_bands[m0 + 1], "activation_in"),
                Upload(Layout.POS, physical(position[m0 : m0 + PHASE_BLOCKS])),
            )
        specs.append(
            PhaseSpec(uploads, tuple(sorted(writes[name])), expected_matmuls=PHASE_BLOCKS * PHASE_TILES * PANELS)
        )
    return {
        "names": names,
        "initial": bytes(initial),
        "specs": specs,
        "writes": writes,
        "device": {"conv": as_float(conv), "embeddings": as_float(embeddings)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "fixture-receipt", "reference", "phase-dir", "compiled-dir", "atlas-source", "model-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-git-dir", "oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--oracle-workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists() or args.export_state_dir.exists():
        parser.error("model receipt and state export must be fresh")
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(4)
    receipt_raw, receipt, arrays = load_fixture(args.fixture, args.fixture_receipt)
    if sha(args.reference.read_bytes()) != receipt["reference_sha256"]:
        raise ValueError("patch reference archive differs from the fixture receipt")
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    if (
        abi.get("schema") != SCHEMA
        or abi["source_fixture_sha256"] != receipt["fixture_sha256"]
        or abi["phase_names"] != phase_names()
        or abi["vmem_regions"] != Layout.regions()
    ):
        raise ValueError("patch source or phase ABI differs")
    ctx = Oracle(args.oracle_lib, args.oracle_workers)
    oracle = build_oracle(arrays, ctx)
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)
    args.export_state_dir.mkdir(parents=True)
    runs, exported = replay_parallel(
        workers=args.workers if args.workers > 0 else default_workers(),
        names=oracle["names"],
        programs=programs,
        images=images,
        operation_counts=operation_counts,
        initial=oracle["initial"],
        specs=oracle["specs"],
        initial_fill=FILL,
        export_dir=args.export_state_dir,
        max_ticks=1000000,
    )
    write_state_manifest(
        args.export_state_dir,
        args.phase_dir,
        args.compiled_dir,
        exported,
        source_fixture_sha256=receipt["fixture_sha256"],
    )
    with np.load(args.reference, allow_pickle=False) as source:
        reference = {name: source[name].copy() for name in source.files}
    device = oracle["device"]
    errors = {
        "conv_vs_source_fp32": stats(device["conv"], reference["conv_output_fp32"]),
        "embeddings_vs_source_fp32": {
            **stats(device["embeddings"], reference["embeddings_fp32"]),
            "bf16_floor_mae": bf16_floor(reference["embeddings_fp32"]),
        },
        "conv_vs_fp8_operands_fp32_math": stats(device["conv"], reference["torchao_style_conv_fp32"]),
        "embeddings_vs_fp8_operands_fp32_math": stats(device["embeddings"], reference["torchao_style_embeddings_fp32"]),
    }
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    by_category, readback = upload_accounting(runs[0])
    useful = TOKENS * HIDDEN * HIDDEN
    names = oracle["names"]
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": "prefix_encode_vision_embeddings_patch_conv_bias_position",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_module",
        "quantization_id": QUANTIZATION_ID,
        "conv_precision": abi["conv_precision"],
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_reference_sha256": receipt["reference_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(ctx.triples),
        "oracle_components": {key: ORACLE_COMPONENTS[key] for key in ("mxu0", "fp8_pack", "bf16_vpu")},
        "initial_vmem_fill_byte": FILL,
        "initial_marker_byte": MARK,
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "upload_bytes_between_phases_by_category": by_category,
        "inference_transfer_bytes_between_phases": by_category.get("weights_in", 0)
        + by_category.get("activation_in", 0),
        "board_staging_bytes": by_category.get("board_staging", 0),
        "host_numerical_intermediate_bytes": by_category.get("board_staging", 0),
        "board_staging_readback": readback,
        "raw_band_panel_identity": f"all {M_BLOCKS} bands x {PANELS} panels byte-equal to physical K32 tiles",
        "source_useful_mac_count": useful,
        "source_useful_mac_per_target_cycle": useful / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": useful / (1024 * target),
        "source_useful_mxu1_peak_fraction": 0.0,
        "embeddings_sha256": sha(b"".join(value for name in names for _, value in oracle["writes"][name])),
        "error": errors,
        "diagnostics": {"oracle_checks": ctx.checks},
        "mxu0_operand_bytes_outside_conservative_set": ctx.admission,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phases": len(names),
                "target_cycles": target,
                "instret": summary["instret_sum"],
                "max_program_bytes": summary["max_program_bytes"],
                "uploads": by_category,
                "mxu0_fraction": result["source_useful_mxu0_peak_fraction"],
                "embeddings_mae": errors["embeddings_vs_source_fp32"]["mae"],
            }
        )
    )


if __name__ == "__main__":
    main()
