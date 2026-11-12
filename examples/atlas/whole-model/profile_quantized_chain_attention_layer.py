#!/usr/bin/env python3
"""Replay the 80-phase TorchAO-chain expert layer-0 attention half in npu_model.

The oracle predicts every VMEM byte each phase writes before execution:
MXU0 contractions come from the independent ordered FP8 FMA library (checked
against the pinned model's fma_bits), MXU1 PV from the pure-integer anchored
dot oracle, FP8 packs from the Atlas lane packer (checked against the RTL
converter), and BF16 VPU arithmetic (RMSNorm, RoPE, scaling, residual and the
softmax exp2/reduction/reciprocal) from the RTL-exhaustive tables and
datapath semantics in npu_model's RtlNumerics. Two randomized-architectural
replays must then equal that state over the full 1 MiB after every phase.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from generate_quantized_chain_attention_layer_phases import (
    BF16_LOG2E_OVER_SQRT_D,
    BF16_NEG_INF,
    BF16_ONE_OVER_HIDDEN,
    BF16_RMS_EPS,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    K_CODE,
    KEY_TILES,
    KV_HEADS,
    M_BLOCKS,
    O_ACT_CODE,
    O_PANELS,
    O_SCALE,
    O_TILES,
    P_CODE,
    PANELS,
    PREFIX_KEYS,
    PREFIX_TILES,
    PROJECTION_SCALE,
    PV_SCALE,
    Q_CODE,
    QK_SCALE,
    QUANTIZATION_ID,
    QUERIES,
    REGIONS,
    SCHEMA,
    V_CODE,
    X_CODE,
    att_bf16_byte,
    att_fp8_byte,
    bank_byte,
    check_fixture,
    k_byte,
    mask_byte,
    out_byte,
    phase_names,
    q_byte,
    residual_byte,
    rope_byte,
    sha,
    stage_byte,
    vt_byte,
    x_bf16_byte,
    x_fp8_byte,
)
from independent_mxu1_attention_oracle import mxu1_accumulate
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

FILL = 0xCD
MARK = 0xA5
MXU0_ADMITTED = np.zeros(256, dtype=bool)
MXU0_ADMITTED[[0, *range(8, 120), *range(136, 248)]] = True


def words_tensor(words: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(words, dtype=np.uint16).view(np.int16).copy()).view(torch.bfloat16)


def tensor_words(value: torch.Tensor) -> np.ndarray:
    return value.contiguous().view(torch.int16).numpy().view(np.uint16).copy()


def splat(bits: int) -> torch.Tensor:
    return words_tensor(np.full((32, 32), bits, dtype=np.uint16))


def physical(value: torch.Tensor | np.ndarray) -> bytes:
    from atlas_mlir_native.layout import pack_bf16_pair_halves

    words = tensor_words(value) if isinstance(value, torch.Tensor) else np.asarray(value, dtype=np.uint16)
    if words.shape != (32, 32):
        raise ValueError("BF16 tile must be 32x32")
    return pack_bf16_pair_halves(words.astype("<u2").tobytes())


def bf16_words_of(values: np.ndarray) -> np.ndarray:
    return tensor_words(torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(torch.bfloat16))


def bf16_float(value: torch.Tensor) -> np.ndarray:
    return value.float().numpy()


def _mxu1_task(task: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return mxu1_accumulate(task[0], task[1], panels=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "fixture-receipt", "phase-dir", "compiled-dir", "atlas-source", "model-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-git-dir", "oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--workers", type=int, default=-1, help="replay workers; -1 = load-bounded")
    parser.add_argument("--oracle-workers", type=int, default=8)
    parser.add_argument(
        "--probe", default="", help="comma-separated phase names: replay only these on one seed and report"
    )
    args = parser.parse_args()
    if not args.probe and (args.out.exists() or args.export_state_dir.exists()):
        parser.error("model receipt and state export must be fresh")

    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs.numerics import RtlNumerics as R
    from npu_model.configs.rtl_math import fma_bits
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    receipt, receipt_raw, arrays = check_fixture(args.fixture, args.fixture_receipt)
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    names = phase_names()
    if (
        abi.get("schema") != SCHEMA
        or abi.get("layer_type") != "smolvla_action_expert_attention"
        or abi["source_fixture_sha256"] != receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(receipt_raw)
        or abi["phase_names"] != names
        or abi["vmem_regions"] != REGIONS
    ):
        raise ValueError("expert attention layer source or phase ABI differs")
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)

    library = ctypes.CDLL(str(args.oracle_lib.resolve(strict=True)))
    library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
    library.atlas_ordered_fma.restype = ctypes.c_uint16
    library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    rng = random.Random(317)
    triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(20000)]
    if any(library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c) for a, b, c in triples):
        raise ValueError("native ordered-FMA oracle differs from pinned model RTL")

    def dot(a: np.ndarray, w: np.ndarray) -> torch.Tensor:
        left = np.ascontiguousarray(a, dtype=np.uint8)
        right = np.ascontiguousarray(w, dtype=np.uint8)
        if left.shape != right.shape or left.shape[1:] != (32, 32):
            raise ValueError("ordered dot geometry differs")
        out = np.empty((32, 32), dtype=np.uint16)
        library.atlas_ordered_dot(left.ctypes.data, right.ctypes.data, left.shape[0], out.ctypes.data)
        return words_tensor(out)

    admission: dict[str, int] = {}

    def mxu0_operand(name: str, codes: np.ndarray) -> np.ndarray:
        bad = int(np.count_nonzero(~MXU0_ADMITTED[codes]))
        admission[name] = admission.get(name, 0) + bad
        return codes

    def pack(value: torch.Tensor, code: int) -> np.ndarray:
        words = tensor_words(value)
        independent = np.fromiter((pack_bf16_lane(int(x), code) for x in words.flat), dtype=np.uint8, count=1024)
        rtl = R.to_fp8(value, code).contiguous().view(torch.uint8).numpy().reshape(-1)
        if not np.array_equal(independent, rtl):
            raise ValueError(f"FP8 lane pack differs from the RTL converter at code {code}")
        return independent.reshape(32, 32)

    # ---- source operands in tile layouts ----
    def pad(value: np.ndarray, rows: int, cols: int) -> np.ndarray:
        out = np.zeros((rows, cols), dtype=value.dtype)
        out[: value.shape[0], : value.shape[1]] = value
        return out

    def tiles(matrix: np.ndarray) -> np.ndarray:
        """[R, C] -> [R/32, C/32, 32, 32]."""
        r, c = matrix.shape
        return np.ascontiguousarray(matrix.reshape(r // 32, 32, c // 32, 32).transpose(0, 2, 1, 3))

    wq = tiles(pad(arrays["q_weight_fp8"], HEADS * HEAD_DIM, PANELS * 32))  # [30 n32][23 k32]
    wk = tiles(pad(arrays["k_weight_fp8"], KV_HEADS * HEAD_DIM, PANELS * 32))  # [10][23]
    wv = tiles(pad(arrays["v_weight_fp8"], KV_HEADS * HEAD_DIM, PANELS * 32))
    wo = tiles(pad(arrays["o_weight_fp8"], O_TILES * 32, O_PANELS * 32))  # [23][30]
    for name, weights in (("q_weight", wq), ("k_weight", wk), ("v_weight", wv), ("o_weight", wo)):
        mxu0_operand(name, weights)
    residual_words = tiles(pad(arrays["residual_input_bf16_words"], M_BLOCKS * 32, PANELS * 32))  # [2][23]
    prefix_rows = PREFIX_TILES * 32
    prefix = {
        kind: bf16_words_of(np.pad(arrays[f"prefix_{kind}_fp32"], ((0, prefix_rows - PREFIX_KEYS), (0, 0), (0, 0))))
        for kind in ("key", "value")
    }  # [128, 5, 64]
    cos_words = bf16_words_of(pad(arrays["rope_cos_fp32"], M_BLOCKS * 32, 32))
    sin_words = bf16_words_of(pad(arrays["rope_sin_fp32"], M_BLOCKS * 32, 32))
    source_mask = arrays["attention_mask"]
    mask_bool = np.zeros((M_BLOCKS * 32, KEY_TILES * 32), dtype=bool)  # True = visible
    slot_key = np.full(KEY_TILES * 32, -1)
    slot_key[:PREFIX_KEYS] = np.arange(PREFIX_KEYS)
    slot_key[prefix_rows : prefix_rows + QUERIES] = PREFIX_KEYS + np.arange(QUERIES)
    real_slot = slot_key >= 0
    for row in range(M_BLOCKS * 32):
        mask_bool[row] = real_slot if row >= QUERIES else real_slot & source_mask[row][np.maximum(slot_key, 0)]
    mask_words = np.where(mask_bool, 0, BF16_NEG_INF).astype(np.uint16)

    # ---- oracle ----
    writes: dict[str, list[tuple[int, bytes]]] = {name: [] for name in names}
    diagnostics: dict[str, list] = {}
    x8 = np.zeros((M_BLOCKS, PANELS, 32, 32), dtype=np.uint8)
    x_device = np.zeros((M_BLOCKS * 32, PANELS * 32), dtype=np.float32)
    one_over_hidden, eps = splat(BF16_ONE_OVER_HIDDEN), splat(BF16_RMS_EPS)
    for m in range(M_BLOCKS):
        stack: list[tuple[int, torch.Tensor]] = []
        for t in range(PANELS):
            h = words_tensor(residual_words[m, t])
            level, value = 0, R.row_sum(R.mul(h, h)).expand(32, 32)
            while stack and stack[-1][0] == level:
                value = R.add(stack.pop()[1], value)
                level += 1
            stack.append((level, value))
        total = stack.pop()[1]
        while stack:
            total = R.add(stack.pop()[1], total)
        inverse = R.unary("rcp", R.unary("sqrt", R.add(R.mul(total, one_over_hidden), eps)))
        for t in range(PANELS):
            x = R.mul(words_tensor(residual_words[m, t]), inverse)
            x8[m, t] = mxu0_operand("x", pack(x, X_CODE))
            x_device[m * 32 : (m + 1) * 32, t * 32 : (t + 1) * 32] = bf16_float(x)
            writes[f"norm_m{m}"] += [(x_bf16_byte(m, t), physical(x)), (x_fp8_byte(m, t), x8[m, t].tobytes())]
    captured_fp8 = pad(arrays["attention_input_fp8"], M_BLOCKS * 32, PANELS * 32)
    diagnostics["attention_input_fp8_bytes_differing_from_torchao"] = int(np.count_nonzero(tiles(captured_fp8) != x8))

    projection_factor, o_factor = splat(PROJECTION_SCALE), splat(O_SCALE)

    def project(weights: np.ndarray, n_tile: int, m: int) -> torch.Tensor:
        return R.mul(dot(x8[m], weights[n_tile]), projection_factor)

    def rope(x0: torch.Tensor, x1: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        cosine, sine = words_tensor(cos_words[m * 32 : (m + 1) * 32]), words_tensor(sin_words[m * 32 : (m + 1) * 32])
        return R.sub(R.mul(x0, cosine), R.mul(x1, sine)), R.add(R.mul(x1, cosine), R.mul(x0, sine))

    q8 = np.zeros((HEADS, M_BLOCKS, 2, 32, 32), dtype=np.uint8)
    k8 = np.zeros((KV_HEADS, KEY_TILES, 2, 32, 32), dtype=np.uint8)
    vt8 = np.zeros((KV_HEADS, 2, KEY_TILES, 32, 32), dtype=np.uint8)
    q_device = np.zeros((M_BLOCKS * 32, HEADS, HEAD_DIM), dtype=np.float32)
    k_device = np.zeros((M_BLOCKS * 32, KV_HEADS, HEAD_DIM), dtype=np.float32)
    v_device = np.zeros((M_BLOCKS * 32, KV_HEADS, HEAD_DIM), dtype=np.float32)
    for h in range(HEADS):
        for m in range(M_BLOCKS):
            r0, r1 = rope(project(wq, 2 * h, m), project(wq, 2 * h + 1, m), m)
            for half, value in enumerate((r0, r1)):
                q8[h, m, half] = mxu0_operand("q", pack(value, Q_CODE))
                q_device[m * 32 : (m + 1) * 32, h, half * 32 : (half + 1) * 32] = bf16_float(value)
                writes[f"q_h{h:02d}"].append((q_byte(h, m, half), q8[h, m, half].tobytes()))
    prefix_uploads: dict[str, bytes] = {}
    for kind in ("k", "v"):
        weights = wk if kind == "k" else wv
        for g in range(KV_HEADS):
            phase = f"{kind}_g{g}"
            staged = b""
            for tile in range(PREFIX_TILES):
                for half in range(2):
                    words = prefix["key" if kind == "k" else "value"][
                        tile * 32 : (tile + 1) * 32, g, half * 32 : (half + 1) * 32
                    ]
                    staged += physical(words)
                    packed = pack(words_tensor(words), K_CODE if kind == "k" else V_CODE)
                    if kind == "k":
                        k8[g, tile, half] = mxu0_operand("k", packed)
                        writes[phase].append((k_byte(g, tile, half), packed.tobytes()))
                    else:
                        vt8[g, half, tile] = packed.T
                        writes[phase].append((vt_byte(g, half, tile), vt8[g, half, tile].tobytes()))
            if len(staged) != PREFIX_TILES * 2 * 2048 or stage_byte(0, 0) + len(staged) != stage_byte(3, 1) + 2048:
                raise AssertionError("prefix stage geometry differs")
            prefix_uploads[phase] = staged
            for m in range(M_BLOCKS):
                x0, x1 = project(weights, 2 * g, m), project(weights, 2 * g + 1, m)
                if kind == "k":
                    x0, x1 = rope(x0, x1, m)
                for half, value in enumerate((x0, x1)):
                    target = (k_device if kind == "k" else v_device)[m * 32 : (m + 1) * 32, g]
                    target[:, half * 32 : (half + 1) * 32] = bf16_float(value)
                    if kind == "k":
                        packed = mxu0_operand("k", pack(value, K_CODE))
                        k8[g, PREFIX_TILES + m, half] = packed
                        writes[phase].append((k_byte(g, PREFIX_TILES + m, half), packed.tobytes()))
                    else:
                        vt8[g, half, PREFIX_TILES + m] = pack(value, V_CODE).T
                        writes[phase].append(
                            (vt_byte(g, half, PREFIX_TILES + m), vt8[g, half, PREFIX_TILES + m].tobytes())
                        )

    # Softmax and the MXU0 QK (BF16 VPU), then the MXU1 PV independent oracle in a pool.
    qk_factor, softmax_factor, pv_factor = splat(QK_SCALE), splat(BF16_LOG2E_OVER_SQRT_D), splat(PV_SCALE)
    p8 = np.zeros((HEADS, M_BLOCKS, KEY_TILES, 32, 32), dtype=np.uint8)
    p_device = np.zeros((HEADS, M_BLOCKS * 32, KEY_TILES * 32), dtype=np.float32)
    for h in range(HEADS):
        g = h // (HEADS // KV_HEADS)
        for m in range(M_BLOCKS):
            scores, global_max = [], None
            for tile in range(KEY_TILES):
                raw = dot(q8[h, m], k8[g, tile])
                masked = R.add(
                    R.mul(raw, qk_factor), words_tensor(mask_words[m * 32 : (m + 1) * 32, tile * 32 : (tile + 1) * 32])
                )
                scores.append(masked)
                row_max = R.amax(masked, 1).expand(32, 32)
                global_max = row_max if global_max is None else R.maximum(global_max, row_max)
            exponentials, global_sum = [], None
            for score in scores:
                exp = R.unary("exp2", R.mul(R.sub(score, global_max), softmax_factor))
                exponentials.append(exp)
                row_sum = R.row_sum(exp).expand(32, 32)
                global_sum = row_sum if global_sum is None else R.add(global_sum, row_sum)
            reciprocal = R.unary("rcp", global_sum)
            for tile, exp in enumerate(exponentials):
                probability = R.mul(exp, reciprocal)
                p_device[h, m * 32 : (m + 1) * 32, tile * 32 : (tile + 1) * 32] = bf16_float(probability)
                p8[h, m, tile] = pack(probability, P_CODE)
    masked_p = int(np.count_nonzero(p8.transpose(0, 1, 3, 2, 4).reshape(HEADS, M_BLOCKS * 32, -1)[:, ~mask_bool]))
    if masked_p or not np.isfinite(p_device).all():
        raise ValueError("masked or padded probability lane is nonzero or nonfinite")
    tasks = [(p8[h, m], vt8[h // 3, half]) for h in range(HEADS) for m in range(M_BLOCKS) for half in range(2)]
    with ProcessPoolExecutor(max_workers=args.oracle_workers) as pool:
        pv_raw = list(pool.map(_mxu1_task, tasks, chunksize=1))
    cross = torch.zeros(32, 32, dtype=torch.bfloat16)
    for tile in range(KEY_TILES):
        cross = R.inner_product_matmul(
            torch.from_numpy(p8[0, 0, tile].copy()).view(torch.float8_e4m3fn),
            torch.from_numpy(np.ascontiguousarray(vt8[0, 0, tile].T)).view(torch.float8_e4m3fn),
            cross,
        )
    diagnostics["mxu1_independent_equals_rtl_numerics_h0_m0_half0"] = bool(
        np.array_equal(tensor_words(cross), pv_raw[0])
    )
    att8 = np.zeros((M_BLOCKS, O_PANELS, 32, 32), dtype=np.uint8)
    att_device = np.zeros((M_BLOCKS * 32, O_PANELS * 32), dtype=np.float32)
    index = 0
    for h in range(HEADS):
        for m in range(M_BLOCKS):
            for half in range(2):
                out = R.mul(words_tensor(pv_raw[index]), pv_factor)
                index += 1
                panel = 2 * h + half
                att8[m, panel] = mxu0_operand("attention_output", pack(out, O_ACT_CODE))
                att_device[m * 32 : (m + 1) * 32, panel * 32 : (panel + 1) * 32] = bf16_float(out)
                writes[f"attn_h{h:02d}_m{m}"] += [
                    (att_bf16_byte(m, panel), physical(out)),
                    (att_fp8_byte(m, panel), att8[m, panel].tobytes()),
                ]
    o_device = np.zeros((M_BLOCKS * 32, O_TILES * 32), dtype=np.float32)
    layer_device = np.zeros_like(o_device)
    for n in range(O_TILES):
        for m in range(M_BLOCKS):
            projected = R.mul(dot(att8[m], wo[n]), o_factor)
            total = R.add(projected, words_tensor(residual_words[m, n]))
            o_device[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = bf16_float(projected)
            layer_device[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = bf16_float(total)
            writes[f"o_n{n:02d}"].append((out_byte(m, n), physical(total)))
    # The pinned plan's 121/115 projection operands carry the same FP8 codes 120..122/248..249
    # as the board-exact true-chain MLP; the Atlas-chosen attention operand codes must stay inside
    # the conservative pre-true-chain MXU0 set.
    if any(admission[name] for name in ("q", "k", "attention_output")):
        raise ValueError(f"Atlas-chosen MXU0 operand codes leave the conservative FP8 set: {admission}")

    # ---- initial image and phase specs ----
    initial = bytearray([FILL]) * 1048576
    for m in range(M_BLOCKS):
        for t in range(PANELS):
            initial[residual_byte(m, t) : residual_byte(m, t) + 2048] = physical(residual_words[m, t])
        for kind, words in (("cos", cos_words), ("sin", sin_words)):
            initial[rope_byte(m, kind) : rope_byte(m, kind) + 2048] = physical(words[m * 32 : (m + 1) * 32])
        for tile in range(KEY_TILES):
            initial[mask_byte(m, tile) : mask_byte(m, tile) + 2048] = physical(
                mask_words[m * 32 : (m + 1) * 32, tile * 32 : (tile + 1) * 32]
            )
    for region in (
        "attention_input_bf16",
        "attention_input_fp8",
        "q_fp8",
        "k_fp8",
        "v_transposed_fp8",
        "attention_output_bf16",
        "attention_output_fp8",
        "layer_output_bf16",
    ):
        start, size = REGIONS[region]["byte"], REGIONS[region]["bytes"]
        initial[start : start + size] = bytes([MARK]) * size

    def bank(panels: list[np.ndarray]) -> Upload:
        return Upload(bank_byte(0), b"".join(np.ascontiguousarray(tile).tobytes() for tile in panels))

    specs, matmuls = [], []
    for name in names:
        kind = name.split("_")[0]
        if kind == "norm":
            uploads, count = (), 0
        elif kind == "q":
            h = int(name[3:])
            uploads, count = (bank([wq[2 * h + half, p] for half in range(2) for p in range(PANELS)]),), 4 * PANELS
        elif kind in ("k", "v"):
            g = int(name[3:])
            weights = wk if kind == "k" else wv
            uploads = (
                bank([weights[2 * g + half, p] for half in range(2) for p in range(PANELS)]),
                Upload(stage_byte(0, 0), prefix_uploads[name], "activation_in"),
            )
            count = 4 * PANELS
        elif kind == "attn":
            uploads, count = (), 2 * KEY_TILES * 2
        else:
            n = int(name[3:])
            uploads, count = (bank([wo[n, p] for p in range(O_PANELS)]),), 2 * O_PANELS
        specs.append(PhaseSpec(uploads, tuple(writes[name]), expected_matmuls=count))
        matmuls.append(count)

    if args.probe:
        probe(args, names, programs, images, operation_counts, bytes(initial), specs)
        return
    args.export_state_dir.mkdir(parents=True)
    runs, exported = replay_parallel(
        workers=args.workers if args.workers > 0 else default_workers(),
        names=names,
        programs=programs,
        images=images,
        operation_counts=operation_counts,
        initial=bytes(initial),
        specs=specs,
        initial_fill=FILL,
        export_dir=args.export_state_dir,
    )
    write_state_manifest(
        args.export_state_dir,
        args.phase_dir,
        args.compiled_dir,
        exported,
        source_fixture_sha256=receipt["fixture_sha256"],
    )

    # ---- errors versus the FP32 TorchAO chain ----
    def stats(device: np.ndarray, reference: np.ndarray) -> dict:
        delta = np.abs(device - reference)
        return {
            "mae": float(delta.mean()),
            "max_abs": float(delta.max()),
            "reference_max_abs": float(np.abs(reference).max()),
        }

    q_rows = slice(0, QUERIES)
    slot_of_key = np.argsort(np.where(real_slot, slot_key, 10**6))[: PREFIX_KEYS + QUERIES]
    errors = {
        "input_rmsnorm": stats(x_device[q_rows, :HIDDEN], arrays["attention_input_fp32"]),
        "q_rope": stats(q_device[q_rows], arrays["q_rope_fp32"]),
        "k_rope_expert": stats(k_device[q_rows], arrays["k_rope_fp32"]),
        "v_expert": stats(v_device[q_rows], arrays["v_proj_output_fp32"].reshape(QUERIES, KV_HEADS, HEAD_DIM)),
        "probabilities": stats(p_device[:, q_rows][:, :, slot_of_key], arrays["probabilities_fp32"]),
        "attention_output_pre_o_proj": stats(att_device[q_rows], arrays["attention_output_fp32"]),
        "o_proj_output": stats(o_device[q_rows, :HIDDEN], arrays["o_proj_output_fp32"]),
        "attention_half_output_with_residual": stats(
            layer_device[q_rows, :HIDDEN], arrays["attention_half_output_fp32"]
        ),
    }
    p_sum = p_device[:, q_rows].sum(-1)
    diagnostics["device_probability_row_sum_range"] = [float(p_sum.min()), float(p_sum.max())]
    useful = {
        "q_proj": QUERIES * HEADS * HEAD_DIM * HIDDEN,
        "k_proj": QUERIES * KV_HEADS * HEAD_DIM * HIDDEN,
        "v_proj": QUERIES * KV_HEADS * HEAD_DIM * HIDDEN,
        "qk": HEADS * QUERIES * (PREFIX_KEYS + QUERIES) * HEAD_DIM,
        "pv": HEADS * QUERIES * (PREFIX_KEYS + QUERIES) * HEAD_DIM,
        "o_proj": QUERIES * HIDDEN * HEADS * HEAD_DIM,
    }
    mxu0_useful = sum(value for key, value in useful.items() if key != "pv")
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    rows = runs[0]
    kinds = {}
    for row in rows:
        kind = row["phase"].split("_")[0]
        entry = kinds.setdefault(kind, {"phases": 0, "target_cycles": 0, "instret": 0})
        entry["phases"] += 1
        entry["target_cycles"] += row["target_cycles_dbg1"]
        entry["instret"] += row["instret"]
    upload_by_category: dict[str, int] = {}
    for row in rows[1:]:
        for upload in row["uploads"]:
            upload_by_category[upload["category"]] = upload_by_category.get(upload["category"], 0) + upload["bytes"]
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": "first_flow_step_expert_layer0_attention_half_input_rmsnorm_through_residual",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_sublayer",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(triples),
        "oracle_components": {
            "mxu0": "independent ordered FP8 FMA library (ctypes), differential vs npu_model fma_bits",
            "mxu1": "independent pure-integer anchored dot (independent_mxu1_attention_oracle.py)",
            "fp8_pack": "atlas_mlir_native pack_bf16_lane, every tile equal to RtlNumerics.to_fp8",
            "xlu_transpose": "numpy transpose",
            "bf16_vpu": "npu_model RtlNumerics (RTL-exhaustive unary tables for exp2/rcp/sqrt; "
            "truncating add/sub, RNE mul, balanced row_sum, ordered row_max); not independent of npu_model numerics",
        },
        "initial_vmem_fill_byte": FILL,
        "initial_marker_byte": MARK,
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "upload_bytes_between_phases_by_category": upload_by_category,
        "initial_image_source_bytes": {
            "residual_input_bf16": REGIONS["residual_bf16"]["bytes"],
            "rope_tables_bf16": REGIONS["rope_tables_bf16"]["bytes"],
            "mask_bf16": REGIONS["mask_bf16"]["bytes"],
        },
        "phase_kind_totals": kinds,
        "source_useful_mac_count": sum(useful.values()),
        "source_useful_mac_breakdown": useful,
        "source_useful_mac_per_target_cycle": sum(useful.values()) / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "nominal_mxu1_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": mxu0_useful / (1024 * target),
        "source_useful_mxu1_peak_fraction": useful["pv"] / (1024 * target),
        "source_useful_dual_mxu_peak_fraction": sum(useful.values()) / (2048 * target),
        "host_numerical_intermediate_bytes": 0,
        "layer_output_sha256": sha(
            b"".join(value for name in names if name.startswith("o_n") for _, value in writes[name])
        ),
        "torchao_fp32_error": errors,
        "diagnostics": diagnostics,
        "mxu0_operand_bytes_outside_conservative_set": admission,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phases": len(names),
                "target_cycles": target,
                "instret": summary["instret_sum"],
                "max_program_bytes": summary["max_program_bytes"],
                "upload_bytes": summary["immutable_upload_bytes_between_phases"],
                "useful_macs": sum(useful.values()),
                "mxu0_fraction": result["source_useful_mxu0_peak_fraction"],
                "mxu1_fraction": result["source_useful_mxu1_peak_fraction"],
                "layer_output_mae": errors["attention_half_output_with_residual"]["mae"],
            }
        )
    )


def probe(args, names, programs, images, operation_counts, initial: bytes, specs) -> None:
    """Debug aid: run selected phases from their oracle-chained pre-state and name the first differing region."""
    import layer_phase_replay as lpr
    from generate_quantized_chain_attention_layer_phases import REGIONS as regions

    lpr._validate_specs(names, programs, images, operation_counts, initial, specs)
    pre, post, state = [], [], bytearray(initial)
    for spec in specs:
        for upload in spec.uploads:
            state[upload.byte : upload.byte + len(upload.raw)] = upload.raw
        pre.append(bytes(state))
        for address, value in spec.writes:
            state[address : address + len(value)] = value
        post.append(bytes(state))
    lpr._PARALLEL.update(
        {"pre": pre, "post": post, "programs": programs, "names": names, "fill": FILL, "max_ticks": 400000}
    )

    def region_of(byte: int) -> str:
        for name, row in regions.items():
            if row["byte"] <= byte < row["byte"] + row["bytes"]:
                return f"{name}+{byte - row['byte']:#x}"
        return f"outside regions {byte:#x}"

    for name in args.probe.split(","):
        index = names.index(name)
        try:
            _seed, _index, _sha, counters = lpr._parallel_phase((317, index))
            print(name, "EXACT", counters["target_cycles_dbg1"], counters["instret"], flush=True)
        except ValueError as error:
            text = str(error)
            first = int(text.split(" at ")[1].split(":")[0], 16) if " at 0x" in text else -1
            print(name, "MISMATCH", region_of(first), text[-140:], flush=True)


if __name__ == "__main__":
    main()
