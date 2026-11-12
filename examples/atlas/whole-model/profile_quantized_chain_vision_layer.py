#!/usr/bin/env python3
"""Replay SmolVLA's SigLIP vision encoder layer 0 (408 no-DRAM phases) in npu_model.

The oracle predicts every VMEM byte each phase writes before execution (see
``vision_phase_oracle.py`` for the component independence), builds the
initial image and the per-phase host uploads, and records the provenance of
every ``board_staging`` byte (the exact output of an earlier phase). Two
randomized-architectural replays must then equal that state over the full
1 MiB after every phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from generate_quantized_chain_vision_layer_phases import (
    BF16_INV_HIDDEN,
    BF16_LN_EPS,
    FC1_PHASE_TILES,
    FC1_TILES,
    FC2_PHASE_TILES,
    GELU_CUBIC,
    GELU_HALF,
    GELU_ONE,
    GELU_ROOT,
    GROUP_BLOCKS,
    GROUPS,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    INTERMEDIATE,
    LN1_BLOCKS,
    M_BLOCKS,
    O_TILES,
    PANELS,
    QUANTIZATION_ID,
    SCHEMA,
    STAGED_PANELS,
    TOKENS,
    Codes,
    Layout,
    check_layout,
    load_fixture,
    phase_names,
    sha,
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
from vision_phase_oracle import (
    ORACLE_COMPONENTS,
    Oracle,
    bf16_words_of,
    broadcast_tiles,
    physical,
    splat,
    tensor_words,
    tiles,
    words_tensor,
)

FILL = 0xCD
MARK = 0xA5
SCOPE = "prefix_encode_vision_encoder_layer0_layernorm1_through_mlp_residual"


def check_constants() -> None:
    expected = {
        BF16_INV_HIDDEN: 1.0 / HIDDEN,
        BF16_LN_EPS: 1e-6,
        GELU_HALF: 0.5,
        GELU_ONE: 1.0,
        GELU_CUBIC: 0.044715,
        GELU_ROOT: (2.0 / np.pi) ** 0.5,
    }
    for bits, value in expected.items():
        if int(bf16_words_of(np.array([value]))[0]) != bits:
            raise ValueError(f"BF16 constant {bits:#06x} is not the RNE of {value}")


def as_float(value: torch.Tensor) -> np.ndarray:
    """[M, T, 32, 32] tiles -> [M*32, T*32] float32."""
    m, t = value.shape[:2]
    return value.float().numpy().transpose(0, 2, 1, 3).reshape(m * 32, t * 32)


def build_oracle(arrays: dict[str, np.ndarray], receipt: dict, ctx: Oracle) -> dict:
    R = ctx.R
    codes = Codes(receipt)
    names = phase_names()
    index_of = {name: i for i, name in enumerate(names)}
    writes: dict[str, list[tuple[int, bytes]]] = {name: [] for name in names}
    device: dict[str, np.ndarray] = {}
    x_words = tiles(arrays["input_bf16_words"])  # [32 m][24 t]
    x = words_tensor(x_words)
    weights = {kind: tiles(arrays[f"{kind}_weight_fp8"]) for kind in ("q_proj", "k_proj", "v_proj", "out_proj")}
    weights["fc1"], weights["fc2"] = tiles(arrays["fc1_weight_fp8"]), tiles(arrays["fc2_weight_fp8"])
    for kind, value in weights.items():
        ctx.census(f"{kind}_weight", value)
    bias = {kind: broadcast_tiles(arrays[f"{kind}_bias_fp32"]) for kind in weights}
    norm = {
        index: (
            broadcast_tiles(arrays[f"layer_norm{index}_weight_fp32"]),
            broadcast_tiles(arrays[f"layer_norm{index}_bias_fp32"]),
        )
        for index in (1, 2)
    }

    def scale(kind: str) -> torch.Tensor:
        return splat(codes.projection_scale(kind))

    # LayerNorm1 -> FP8 projection operand of all 32 blocks.
    y1 = ctx.layer_norm(x, words_tensor(norm[1][0]), words_tensor(norm[1][1]), BF16_INV_HIDDEN, BF16_LN_EPS)
    x1 = ctx.census("layer_norm1", ctx.pack(y1, codes.x))
    device["layer_norm1"] = as_float(y1)
    for m0 in range(0, M_BLOCKS, LN1_BLOCKS):
        for m in range(m0, m0 + LN1_BLOCKS):
            for t in range(PANELS):
                writes[f"ln1_m{m0:02d}"].append((Layout.x1(m, t), x1[m, t].tobytes()))
    # q/k/v per head: BF16 projection + bias, FP8 pack (V transposed for MXU1).
    projected = {}
    for kind in ("q_proj", "k_proj", "v_proj"):
        raw = ctx.dots(
            np.broadcast_to(x1[:, None], (M_BLOCKS, PANELS, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
            np.broadcast_to(weights[kind][None], (M_BLOCKS, PANELS, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
        ).reshape(M_BLOCKS, PANELS, 32, 32)
        value = R.add(R.mul(words_tensor(raw), scale(kind)), words_tensor(bias[kind])[None])
        projected[kind] = value
        device[kind[0]] = as_float(value)
    q8 = ctx.census("q", ctx.pack(projected["q_proj"], codes.q))  # [32 m][24 n]
    k8 = ctx.census("k", ctx.pack(projected["k_proj"], codes.k))
    v8 = ctx.pack(projected["v_proj"], codes.v)
    vt8 = np.ascontiguousarray(v8.transpose(0, 1, 3, 2))  # XLU transpose per tile
    for h in range(HEADS):
        for half in range(2):
            n = 2 * h + half
            for m in range(M_BLOCKS):
                writes[f"q_h{h:02d}_n{half}"].append((Layout.q(m, half), q8[m, n].tobytes()))
                writes[f"k_h{h:02d}_n{half}"].append((Layout.k(m, half), k8[m, n].tobytes()))
                writes[f"v_h{h:02d}_n{half}"].append((Layout.vt(half, m), vt8[m, n].tobytes()))

    # Attention: raw QK once (both passes recompute identical bits), two-pass softmax, MXU1 PV.
    qh = q8.reshape(M_BLOCKS, HEADS, 2, 32, 32).transpose(1, 0, 2, 3, 4)  # [h][m][half]
    kh = k8.reshape(M_BLOCKS, HEADS, 2, 32, 32).transpose(1, 0, 2, 3, 4)  # [h][key tile][half]
    vth = vt8.reshape(M_BLOCKS, HEADS, 2, 32, 32).transpose(1, 2, 0, 3, 4)  # [h][half][key tile]
    factor, pv_scale = splat(codes.qk_scale_log2e), splat(codes.pv_scale)
    att8 = np.zeros((HEADS, M_BLOCKS, 2, 32, 32), dtype=np.uint8)
    attention_device = np.zeros((TOKENS, HIDDEN), dtype=np.float32)
    probability_rows = np.zeros((HEADS, 32, TOKENS), dtype=np.float32)
    for h in range(HEADS):
        left = np.broadcast_to(qh[h][:, None], (M_BLOCKS, M_BLOCKS, 2, 32, 32)).reshape(-1, 2, 32, 32)
        right = np.broadcast_to(kh[h][None], (M_BLOCKS, M_BLOCKS, 2, 32, 32)).reshape(-1, 2, 32, 32)
        raw = words_tensor(ctx.dots(left, right).reshape(M_BLOCKS, M_BLOCKS, 32, 32))  # [m][key tile]
        running = raw[:, 0]
        for t in range(1, M_BLOCKS):
            running = R.maximum(running, raw[:, t])
        row_max = ctx.row("row_max", running)
        exp = R.unary("exp2", R.mul(R.sub(raw, row_max[:, None]), factor))
        total = ctx.row("row_sum", exp[:, 0])
        for t in range(1, M_BLOCKS):
            total = R.add(total, ctx.row("row_sum", exp[:, t]))
        p8 = ctx.pack(exp, codes.p)  # [m][key tile]
        reciprocal = R.unary("rcp", total)
        for half in range(2):
            chain = ctx.mxu1_chain(p8, np.broadcast_to(vth[h, half][None], (M_BLOCKS, M_BLOCKS, 32, 32)))
            out = R.mul(R.mul(words_tensor(chain), pv_scale), reciprocal)
            att8[h, :, half] = ctx.census("attention_output", ctx.pack(out, codes.o_act))
            attention_device[:, (2 * h + half) * 32 : (2 * h + half + 1) * 32] = out.float().numpy().reshape(TOKENS, 32)
        probability_rows[h] = R.mul(exp[0], reciprocal[0][None]).float().numpy().transpose(1, 0, 2).reshape(32, TOKENS)
        for m0 in range(0, M_BLOCKS, 4):
            for m in range(m0, m0 + 4):
                for half in range(2):
                    writes[f"attn_h{h:02d}_m{m0:02d}"].append(
                        (Layout.attention_out(m, half), att8[h, m, half].tobytes())
                    )
    device["attention_output"] = attention_device
    device["probabilities_rows_0_31"] = probability_rows
    att_panels = att8.transpose(1, 0, 2, 3, 4).reshape(M_BLOCKS, 2 * HEADS, 32, 32)  # [m][panel = 2h + half]

    # out_proj + bias + residual.
    raw = ctx.dots(
        np.broadcast_to(att_panels[:, None], (M_BLOCKS, PANELS, 2 * HEADS, 32, 32)).reshape(-1, 2 * HEADS, 32, 32),
        np.broadcast_to(weights["out_proj"][None], (M_BLOCKS, PANELS, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
    ).reshape(M_BLOCKS, PANELS, 32, 32)
    o_proj = R.add(R.mul(words_tensor(raw), scale("out_proj")), words_tensor(bias["out_proj"])[None])
    residual = R.add(x, o_proj)
    device["out_proj"], device["attention_half"] = as_float(o_proj), as_float(residual)
    # LayerNorm2, fc1 + GELU, fc2 + residual.
    y2 = ctx.layer_norm(residual, words_tensor(norm[2][0]), words_tensor(norm[2][1]), BF16_INV_HIDDEN, BF16_LN_EPS)
    x2 = ctx.census("layer_norm2", ctx.pack(y2, codes.fc1_act))
    device["layer_norm2"] = as_float(y2)
    raw = ctx.dots(
        np.broadcast_to(x2[:, None], (M_BLOCKS, FC1_TILES, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
        np.broadcast_to(weights["fc1"][None], (M_BLOCKS, FC1_TILES, PANELS, 32, 32)).reshape(-1, PANELS, 32, 32),
    ).reshape(M_BLOCKS, FC1_TILES, 32, 32)
    z = R.add(R.mul(words_tensor(raw), scale("fc1")), words_tensor(bias["fc1"])[None])
    gelu = ctx.gelu(z, GELU_HALF, GELU_ONE, GELU_CUBIC, GELU_ROOT)
    a8 = ctx.census("gelu_output", ctx.pack(gelu, codes.fc2_act))
    device["fc1"], device["gelu"] = as_float(z), as_float(gelu)
    raw = ctx.dots(
        np.broadcast_to(a8[:, None], (M_BLOCKS, PANELS, FC1_TILES, 32, 32)).reshape(-1, FC1_TILES, 32, 32),
        np.broadcast_to(weights["fc2"][None], (M_BLOCKS, PANELS, FC1_TILES, 32, 32)).reshape(-1, FC1_TILES, 32, 32),
    ).reshape(M_BLOCKS, PANELS, 32, 32)
    fc2 = R.add(R.mul(words_tensor(raw), scale("fc2")), words_tensor(bias["fc2"])[None])
    output = R.add(residual, fc2)
    device["fc2"], device["layer_output"] = as_float(fc2), as_float(output)
    residual_words, output_words = tensor_words(residual), tensor_words(output)

    stage_sources: dict[int, tuple] = {}
    staged: dict[int, bytes] = {}
    for g in range(GROUPS):
        blocks = range(g * GROUP_BLOCKS, (g + 1) * GROUP_BLOCKS)
        for local, m in enumerate(blocks):
            for n in range(PANELS):
                writes[f"o_g{g}_n{n // O_TILES * O_TILES:02d}"].append(
                    (Layout.h(local, n), physical(residual_words[m, n]))
                )
                writes[f"ln2_g{g}"].append((Layout.x2(local, n), x2[m, n].tobytes()))
            for n in range(FC1_TILES):
                writes[f"fc1_g{g}_n{n // FC1_PHASE_TILES * FC1_PHASE_TILES:02d}"].append(
                    (Layout.a(local, n), a8[m, n].tobytes())
                )
            for n in range(PANELS):
                writes[f"fc2_g{g}_n{n // FC2_PHASE_TILES * FC2_PHASE_TILES:02d}"].append(
                    (Layout.layer_out(local, n), physical(output_words[m, n]))
                )
        raw_stage, segments = b"", []
        for local, m in enumerate(blocks):
            for panel in range(STAGED_PANELS):
                h, half = divmod(panel, 2)
                source = f"attn_h{h:02d}_m{m // 4 * 4:02d}"
                segments.append((len(raw_stage), 1024, index_of[source], Layout.attention_out(m, half)))
                raw_stage += att8[h, m, half].tobytes()
        staged[g], stage_sources[g] = raw_stage, tuple(segments)
    for name in names:
        writes[name].sort()

    # Initial image and per-phase uploads.
    initial = bytearray([FILL]) * 1048576
    initial[Layout.X1 : Layout.Q] = bytes([MARK]) * (Layout.Q - Layout.X1)
    for b in range(LN1_BLOCKS):
        initial[Layout.ln1_x(b, 0) : Layout.ln1_x(b, 0) + PANELS * 2048] = physical(x_words[b])
    initial[Layout.LN1_GAMMA : Layout.LN1_GAMMA + PANELS * 2048] = physical(norm[1][0])
    initial[Layout.LN1_BETA : Layout.LN1_BETA + PANELS * 2048] = physical(norm[1][1])

    def fp8(array: np.ndarray) -> bytes:
        return np.ascontiguousarray(array).tobytes()

    specs, counts = [], []
    for name in names:
        kind, *rest = name.split("_")
        fields = {part[0]: int(part[1:]) for part in rest}
        uploads: tuple = ()
        if kind == "ln1":
            m0 = fields["m"]
            if m0:
                uploads = (Upload(Layout.LN1_X, physical(x_words[m0 : m0 + LN1_BLOCKS]), "activation_in"),)
            count = 0
        elif kind in ("q", "k", "v"):
            n = 2 * fields["h"] + fields["n"]
            source = f"{kind}_proj"
            uploads = (Upload(Layout.BANK_A, fp8(weights[source][n]) + physical(bias[source][n])),)
            count = M_BLOCKS * PANELS
        elif kind == "attn":
            count = 4 * M_BLOCKS * 2 * 2 + 4 * M_BLOCKS * 2  # pass-1 pairs + pass-2 QK (MXU0) and PV (MXU1)
        else:
            g = fields["g"]
            blocks = slice(g * GROUP_BLOCKS, (g + 1) * GROUP_BLOCKS)
            if kind == "o":
                n0 = fields["n"]
                if n0 == 0:
                    uploads = (
                        Upload(Layout.O_STAGE, staged[g], "board_staging", stage_sources[g]),
                        Upload(Layout.X_IN, physical(x_words[blocks]), "activation_in"),
                    )
                uploads += (
                    Upload(Layout.WBANK, fp8(weights["out_proj"][n0 : n0 + O_TILES])),
                    Upload(Layout.BIAS_B, physical(bias["out_proj"][n0 : n0 + O_TILES])),
                )
                count = GROUP_BLOCKS * O_TILES * PANELS
            elif kind == "ln2":
                uploads = (Upload(Layout.WBANK, physical(norm[2][0]) + physical(norm[2][1])),)
                count = 0
            elif kind == "fc1":
                n0 = fields["n"]
                uploads = (
                    Upload(Layout.WBANK, fp8(weights["fc1"][n0 : n0 + FC1_PHASE_TILES])),
                    Upload(Layout.BIAS_B, physical(bias["fc1"][n0 : n0 + FC1_PHASE_TILES])),
                )
                count = GROUP_BLOCKS * FC1_PHASE_TILES * PANELS
            else:
                n0 = fields["n"]
                uploads = (
                    Upload(Layout.WBANK, fp8(weights["fc2"][n0 : n0 + FC2_PHASE_TILES])),
                    Upload(Layout.BIAS_B, physical(bias["fc2"][n0 : n0 + FC2_PHASE_TILES])),
                )
                count = GROUP_BLOCKS * FC2_PHASE_TILES * FC1_TILES
        specs.append(PhaseSpec(uploads, tuple(writes[name]), expected_matmuls=count))
        counts.append(count)
    return {
        "names": names,
        "initial": bytes(initial),
        "specs": specs,
        "writes": writes,
        "device": device,
        "codes": codes,
        "x1": x1,
        "x2": x2,
        "a8": a8,
        "output_words": output_words,
    }


def stats(device: np.ndarray, reference: np.ndarray) -> dict:
    delta = np.abs(device.astype(np.float64) - reference.astype(np.float64))
    scale = np.sqrt((reference.astype(np.float64) ** 2).sum())
    return {
        "mae": float(delta.mean()),
        "max_abs": float(delta.max()),
        "rel_l2": float(np.sqrt((delta**2).sum()) / scale) if scale else 0.0,
        "reference_max_abs": float(np.abs(reference).max()),
    }


def bf16_floor(reference: np.ndarray) -> float:
    """MAE of BF16 RNE representation alone."""
    rounded = torch.from_numpy(reference.astype(np.float32)).to(torch.bfloat16).float().numpy()
    return float(np.abs(rounded - reference).mean())


def gelu_bound(ctx: Oracle, observed_max: float) -> dict:
    """Exhaustive device GELU vs FP32 gelu_pytorch_tanh over every finite BF16 input with |z| <= observed max."""
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    z = words[torch.isfinite(words) & (words.float().abs() <= observed_max)]
    padded = torch.zeros(-(-z.numel() // 1024) * 1024, dtype=torch.bfloat16)
    padded[: z.numel()] = z
    device = ctx.gelu(padded.reshape(-1, 32, 32), GELU_HALF, GELU_ONE, GELU_CUBIC, GELU_ROOT).reshape(-1)[: z.numel()]
    reference = torch.nn.functional.gelu(z.float(), approximate="tanh")
    delta = (device.float() - reference).abs()
    ulp = torch.where(
        reference.abs() > 0,
        2.0 ** (torch.floor(torch.log2(reference.abs().clamp_min(2.0**-126))) - 7),
        torch.tensor(2.0**-133),
    )
    in_ulps = delta / ulp
    worst = int(delta.argmax())
    return {
        "policy": "Atlas BF16 0.5 z (1 + tanh(BF16(sqrt(2/pi)) (z + BF16(0.044715) VCUBE(z)))), truncating adds",
        "source": "torch.nn.functional.gelu(approximate='tanh') in FP32 (gelu_pytorch_tanh)",
        "domain": f"all {z.numel()} finite BF16 z with |z| <= {observed_max}",
        "max_abs_error": float(delta.max()),
        "max_abs_error_at": float(z[worst]),
        "mean_abs_error": float(delta.mean()),
        "max_error_bf16_ulps_of_reference": float(in_ulps.max()),
        "inputs_over_one_ulp": int((in_ulps > 1).sum()),
    }


def useful_macs() -> dict[str, int]:
    return {
        "q_proj": TOKENS * HIDDEN * HIDDEN,
        "k_proj": TOKENS * HIDDEN * HIDDEN,
        "v_proj": TOKENS * HIDDEN * HIDDEN,
        "qk": HEADS * TOKENS * TOKENS * HEAD_DIM,
        "pv": HEADS * TOKENS * TOKENS * HEAD_DIM,
        "out_proj": TOKENS * HIDDEN * HIDDEN,
        "fc1": TOKENS * INTERMEDIATE * HIDDEN,
        "fc2": TOKENS * HIDDEN * INTERMEDIATE,
    }


GROUP_OF = {
    "ln1": "layer_norm1",
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "attn": "attention",
    "o": "out_proj_residual",
    "ln2": "layer_norm2",
    "fc1": "fc1_gelu",
    "fc2": "fc2_residual",
}


def group_totals(rows: list[dict]) -> dict:
    groups: dict[str, dict] = {}
    for row in rows:
        entry = groups.setdefault(
            GROUP_OF[row["phase"].split("_")[0]], {"phases": 0, "target_cycles_dbg1": 0, "instret": 0}
        )
        entry["phases"] += 1
        entry["target_cycles_dbg1"] += row["target_cycles_dbg1"]
        entry["instret"] += row["instret"]
    return groups


def upload_accounting(rows: list[dict]) -> tuple[dict, dict]:
    by_category: dict[str, int] = {}
    segments, sources = 0, set()
    for row in rows[1:]:
        for upload in row["uploads"]:
            by_category[upload["category"]] = by_category.get(upload["category"], 0) + upload["bytes"]
            for segment in upload.get("source", []):
                segments += 1
                sources.add(segment["source_phase_index"])
    staging = by_category.get("board_staging", 0)
    readback = {
        "policy": "board_staging bytes are restored from the model's exact prior output, which equals the "
        "board-verified output window of the source phase; no numerical value is recomputed on the host",
        "staged_bytes": staging,
        "staged_segments": segments,
        "source_phases": sorted(sources),
        "covered_by_per_phase_output_verification_bytes": staging,
        "additional_readback_bytes_required": 0,
        "counted_in_inference_cycles": False,
        "counted_in_inference_transfer": False,
    }
    return by_category, readback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "fixture-receipt", "reference", "phase-dir", "compiled-dir", "atlas-source", "model-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-git-dir", "oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--workers", type=int, default=-1, help="replay workers; -1 = load-bounded")
    parser.add_argument("--oracle-workers", type=int, default=8)
    parser.add_argument("--probe", default="", help="comma-separated phases: replay only these on one seed")
    args = parser.parse_args()
    if not args.probe and (args.out.exists() or args.export_state_dir.exists()):
        parser.error("model receipt and state export must be fresh")
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(4)
    check_layout()
    check_constants()
    receipt_raw, receipt, arrays = load_fixture(args.fixture, args.fixture_receipt)
    if sha(args.reference.read_bytes()) != receipt["reference_sha256"]:
        raise ValueError("TorchAO reference archive differs from the fixture receipt")
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    if (
        abi.get("schema") != SCHEMA
        or abi["source_fixture_sha256"] != receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(receipt_raw)
        or (not args.probe and abi["phase_names"] != phase_names())
        or abi["vmem_regions"] != Layout.regions()
    ):
        raise ValueError("SigLIP layer source or phase ABI differs")
    ctx = Oracle(args.oracle_lib, args.oracle_workers)
    oracle = build_oracle(arrays, receipt, ctx)
    names = oracle["names"]
    if args.probe:
        probe(args, oracle)
        return
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)
    args.export_state_dir.mkdir(parents=True)
    runs, exported = replay_parallel(
        workers=args.workers if args.workers > 0 else default_workers(),
        names=names,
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
    pairs = {
        "layer_norm1": "layer_norm1_fp32",
        "q": "q_fp32",
        "k": "k_fp32",
        "v": "v_fp32",
        "attention_output": "attention_output_fp32",
        "out_proj": "out_proj_fp32",
        "attention_half": "attention_half_output_fp32",
        "layer_norm2": "layer_norm2_fp32",
        "fc1": "fc1_fp32",
        "gelu": "gelu_fp32",
        "fc2": "fc2_fp32",
        "layer_output": "layer_output_fp32",
    }
    errors = {
        name: {**stats(device[name], reference[key]), "bf16_floor_mae": bf16_floor(reference[key])}
        for name, key in pairs.items()
    }
    codes = oracle["codes"]
    torchao_x1 = ctx.pack(words_tensor(tiles(bf16_words_of(reference["layer_norm1_fp32"]))), codes.x)
    torchao_x2 = ctx.pack(words_tensor(tiles(bf16_words_of(reference["layer_norm2_fp32"]))), codes.fc1_act)
    diagnostics = {
        "layer_norm1_fp8_bytes_differing_from_torchao_pack": int(np.count_nonzero(torchao_x1 != oracle["x1"])),
        "layer_norm2_fp8_bytes_differing_from_torchao_pack": int(np.count_nonzero(torchao_x2 != oracle["x2"])),
        "gelu_bound": gelu_bound(ctx, float(np.abs(device["fc1"]).max())),
        "oracle_checks": ctx.checks,
        "device_probability_row_sum_range_rows_0_31": [
            float(device["probabilities_rows_0_31"].sum(-1).min()),
            float(device["probabilities_rows_0_31"].sum(-1).max()),
        ],
    }
    useful = useful_macs()
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    by_category, readback = upload_accounting(runs[0])
    staging = by_category.get("board_staging", 0)
    mxu0_useful = sum(value for key, value in useful.items() if key != "pv")
    layer_output = b"".join(value for name in names if name.startswith("fc2_") for _, value in oracle["writes"][name])
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": SCOPE,
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_layer",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_reference_sha256": receipt["reference_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(ctx.triples),
        "oracle_components": ORACLE_COMPONENTS,
        "initial_vmem_fill_byte": FILL,
        "initial_marker_byte": MARK,
        "fp8_codes": codes.record(),
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "upload_bytes_between_phases_by_category": by_category,
        "inference_transfer_bytes_between_phases": by_category.get("weights_in", 0)
        + by_category.get("activation_in", 0),
        "board_staging_bytes": staging,
        "host_numerical_intermediate_bytes": staging,
        "board_staging_readback": readback,
        "phase_group_totals": group_totals(runs[0]),
        "source_useful_mac_count": sum(useful.values()),
        "source_useful_mac_breakdown": useful,
        "source_useful_mac_per_target_cycle": sum(useful.values()) / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "nominal_mxu1_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": mxu0_useful / (1024 * target),
        "source_useful_mxu1_peak_fraction": useful["pv"] / (1024 * target),
        "source_useful_dual_mxu_peak_fraction": sum(useful.values()) / (2048 * target),
        "mxu0_recomputed_qk_macs_not_counted": HEADS * TOKENS * TOKENS * HEAD_DIM,
        "layer_output_sha256": sha(layer_output),
        "torchao_fp32_error": errors,
        "diagnostics": diagnostics,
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
                "useful_macs": sum(useful.values()),
                "mxu0_fraction": result["source_useful_mxu0_peak_fraction"],
                "mxu1_fraction": result["source_useful_mxu1_peak_fraction"],
                "layer_output_mae": errors["layer_output"]["mae"],
            }
        )
    )


def probe(args, oracle: dict) -> None:
    """Debug aid: replay selected phases (compiled in --compiled-dir) from their oracle-chained pre-state."""
    import layer_phase_replay as lpr

    selection = args.probe.split(",")
    names, specs = oracle["names"], oracle["specs"]
    pre, post, state = [], [], bytearray(oracle["initial"])
    for spec in specs:
        for upload in spec.uploads:
            state[upload.byte : upload.byte + len(upload.raw)] = upload.raw
        pre.append(bytes(state))
        for address, value in spec.writes:
            state[address : address + len(value)] = value
        post.append(bytes(state))
    from npu_model.configs import isa_definition as isa
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    for name in selection:
        index = names.index(name)
        image = (args.compiled_dir / name / "program.bin").read_bytes()
        decoded = decode_binary(inventory, image)["instructions"]
        program = InstantiableProgram([model_instruction(row, inventory, isa) for row in decoded])
        lpr._PARALLEL.clear()
        lpr._PARALLEL.update(
            {
                "pre": {index: pre[index]},
                "post": {index: post[index]},
                "programs": {index: program},
                "names": names,
                "fill": FILL,
                "max_ticks": 1000000,
            }
        )
        try:
            _seed, _index, _sha, counters = lpr._parallel_phase((317, index))
            print(name, "EXACT", counters["target_cycles_dbg1"], counters["instret"], flush=True)
        except ValueError as error:
            print(name, "MISMATCH", str(error)[-200:], flush=True)


if __name__ == "__main__":
    main()
