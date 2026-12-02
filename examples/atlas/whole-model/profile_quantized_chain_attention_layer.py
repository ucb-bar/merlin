#!/usr/bin/env python3
"""Replay a TorchAO-chain SmolVLA layer-0 attention half in npu_model.

``--geometry expert`` is the first flow step's 80-phase action-expert layer 0;
``--geometry lm`` is the prefix program's 119-phase SmolLM2 layer 0.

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
    BF16_RMS_EPS,
    GEOMETRIES,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    O_PANELS,
    QUANTIZATION_ID,
    SCHEMA,
    Geometry,
    Layout,
    check_fixture,
    phase_names,
    sha,
)
from independent_mxu1_attention_oracle import _anchor_dot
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
SCOPES = {
    "expert": "first_flow_step_expert_layer0_attention_half_input_rmsnorm_through_residual",
    "lm": "prefix_encode_vlm_text_layer0_attention_half_input_rmsnorm_through_residual",
}
OUTPUT_REGIONS = (
    "attention_input_bf16",
    "attention_input_fp8",
    "q_fp8",
    "k_fp8",
    "v_transposed_fp8",
    "attention_output_bf16",
    "attention_output_fp8",
    "layer_output_bf16",
)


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


def pad(value: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols), dtype=value.dtype)
    out[: value.shape[0], : value.shape[1]] = value
    return out


def tiles(matrix: np.ndarray) -> np.ndarray:
    """[R, C] -> [R/32, C/32, 32, 32]."""
    r, c = matrix.shape
    return np.ascontiguousarray(matrix.reshape(r // 32, 32, c // 32, 32).transpose(0, 2, 1, 3))


def mxu1_accumulate_panels(task: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Independent integer MXU1 oracle over any number of ordered K32 panels."""
    activation, weight = task
    if activation.shape != weight.shape or activation.shape[1:] != (32, 32):
        raise ValueError("MXU1 panel geometry differs")
    result = np.zeros((32, 32), dtype=np.uint16)
    for panel in range(activation.shape[0]):
        for row in range(32):
            for column in range(32):
                result[row, column] = _anchor_dot(
                    activation[panel, row], weight[panel, column], int(result[row, column])
                )
    return result


class OracleContext:
    """Independent MXU0 dot, checked FP8 pack and MXU0 operand-code census."""

    def __init__(self, oracle_lib: Path) -> None:
        from atlas_mlir_native.pack_lane import pack_bf16_lane
        from npu_model.configs.numerics import RtlNumerics
        from npu_model.configs.rtl_math import fma_bits

        self.R, self._pack_lane = RtlNumerics, pack_bf16_lane
        self.oracle_lib = oracle_lib
        self.library = ctypes.CDLL(str(oracle_lib.resolve(strict=True)))
        self.library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
        self.library.atlas_ordered_fma.restype = ctypes.c_uint16
        self.library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        rng = random.Random(317)
        self.triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(20000)]
        if any(self.library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c) for a, b, c in self.triples):
            raise ValueError("native ordered-FMA oracle differs from pinned model RTL")
        self.admission: dict[str, int] = {}

    def dot(self, a: np.ndarray, w: np.ndarray) -> torch.Tensor:
        left = np.ascontiguousarray(a, dtype=np.uint8)
        right = np.ascontiguousarray(w, dtype=np.uint8)
        if left.shape != right.shape or left.shape[1:] != (32, 32):
            raise ValueError("ordered dot geometry differs")
        out = np.empty((32, 32), dtype=np.uint16)
        self.library.atlas_ordered_dot(left.ctypes.data, right.ctypes.data, left.shape[0], out.ctypes.data)
        return words_tensor(out)

    def mxu0_operand(self, name: str, codes: np.ndarray) -> np.ndarray:
        self.admission[name] = self.admission.get(name, 0) + int(np.count_nonzero(~MXU0_ADMITTED[codes]))
        return codes

    def pack(self, value: torch.Tensor, code: int) -> np.ndarray:
        words = tensor_words(value)
        independent = np.fromiter((self._pack_lane(int(x), code) for x in words.flat), dtype=np.uint8, count=1024)
        rtl = self.R.to_fp8(value, code).contiguous().view(torch.uint8).numpy().reshape(-1)
        if not np.array_equal(independent, rtl):
            raise ValueError(f"FP8 lane pack differs from the RTL converter at code {code}")
        return independent.reshape(32, 32)


def rms_norm(R, residual_tiles: list[torch.Tensor], one_over_hidden: int) -> torch.Tensor:
    """BF16 inverse RMS in the emitted order: tile row sums, binary-counter adds, mean, eps, sqrt, rcp."""
    stack: list[tuple[int, torch.Tensor]] = []
    for h in residual_tiles:
        level, value = 0, R.row_sum(R.mul(h, h)).expand(32, 32)
        while stack and stack[-1][0] == level:
            value = R.add(stack.pop()[1], value)
            level += 1
        stack.append((level, value))
    total = stack.pop()[1]
    while stack:
        total = R.add(stack.pop()[1], total)
    return R.unary("rcp", R.unary("sqrt", R.add(R.mul(total, splat(one_over_hidden)), splat(BF16_RMS_EPS))))


def build_oracle(g: Geometry, arrays: dict[str, np.ndarray], ctx: OracleContext, oracle_workers: int) -> dict:
    """Expected writes, uploads and the initial image of one attention-half sequence."""
    R, dot, pack, mxu0_operand = ctx.R, ctx.dot, ctx.pack, ctx.mxu0_operand
    lay = Layout(g)
    names = phase_names(g)
    m_blocks, panels, key_tiles, prefix_tiles = g.m_blocks, g.panels, g.key_tiles, g.prefix_tiles
    wq = tiles(pad(arrays["q_weight_fp8"], HEADS * HEAD_DIM, panels * 32))  # [30 n32][panels k32]
    wk = tiles(pad(arrays["k_weight_fp8"], KV_HEADS * HEAD_DIM, panels * 32))
    wv = tiles(pad(arrays["v_weight_fp8"], KV_HEADS * HEAD_DIM, panels * 32))
    wo = tiles(pad(arrays["o_weight_fp8"], g.o_tiles * 32, O_PANELS * 32))  # [o_tiles][30]
    for name, weights in (("q_weight", wq), ("k_weight", wk), ("v_weight", wv), ("o_weight", wo)):
        mxu0_operand(name, weights)
    residual_words = tiles(pad(arrays["residual_input_bf16_words"], m_blocks * 32, panels * 32))
    norm_weight_words = np.broadcast_to(
        bf16_words_of(pad(arrays["input_norm_weight_fp32"][None], 1, panels * 32)), (32, panels * 32)
    )
    prefix_rows = prefix_tiles * 32
    prefix = (
        {
            kind: bf16_words_of(
                np.pad(arrays[f"prefix_{kind}_fp32"], ((0, prefix_rows - g.cache_keys), (0, 0), (0, 0)))
            )
            for kind in ("key", "value")
        }
        if prefix_tiles
        else {}
    )
    cos_words = bf16_words_of(pad(arrays["rope_cos_fp32"], m_blocks * 32, 32))
    sin_words = bf16_words_of(pad(arrays["rope_sin_fp32"], m_blocks * 32, 32))
    source_mask = arrays["attention_mask"]
    slot_key = np.full(key_tiles * 32, -1)
    slot_key[: g.cache_keys] = np.arange(g.cache_keys)
    slot_key[prefix_rows : prefix_rows + g.queries] = g.cache_keys + np.arange(g.queries)
    real_slot = slot_key >= 0
    mask_bool = np.zeros((m_blocks * 32, key_tiles * 32), dtype=bool)  # True = visible
    for row in range(m_blocks * 32):
        mask_bool[row] = real_slot if row >= g.queries else real_slot & source_mask[row][np.maximum(slot_key, 0)]
    mask_words = np.where(mask_bool, 0, BF16_NEG_INF).astype(np.uint16)

    writes: dict[str, list[tuple[int, bytes]]] = {name: [] for name in names}
    diagnostics: dict = {}
    x8 = np.zeros((m_blocks, panels, 32, 32), dtype=np.uint8)
    x_device = np.zeros((m_blocks * 32, panels * 32), dtype=np.float32)
    for m in range(m_blocks):
        inverse = rms_norm(R, [words_tensor(residual_words[m, t]) for t in range(panels)], g.one_over_hidden)
        for t in range(panels):
            x = R.mul(words_tensor(residual_words[m, t]), inverse)
            if g.norm_weight:
                x = R.mul(x, words_tensor(norm_weight_words[:, t * 32 : (t + 1) * 32]))
            x8[m, t] = mxu0_operand("x", pack(x, g.x_code))
            x_device[m * 32 : (m + 1) * 32, t * 32 : (t + 1) * 32] = bf16_float(x)
            if g.store_x_bf16:
                writes[f"norm_m{m}"].append((lay.x_bf16(m, t), physical(x)))
            writes[f"norm_m{m}"].append((lay.x_fp8(m, t), x8[m, t].tobytes()))
    captured_fp8 = pad(arrays["attention_input_fp8"], m_blocks * 32, panels * 32)
    diagnostics["attention_input_fp8_bytes_differing_from_torchao"] = int(np.count_nonzero(tiles(captured_fp8) != x8))

    def project(weights: np.ndarray, kind: str, n_tile: int, m: int) -> torch.Tensor:
        return R.mul(dot(x8[m], weights[n_tile]), splat(g.projection_scale(kind)))

    def rope(x0: torch.Tensor, x1: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        cosine, sine = words_tensor(cos_words[m * 32 : (m + 1) * 32]), words_tensor(sin_words[m * 32 : (m + 1) * 32])
        return R.sub(R.mul(x0, cosine), R.mul(x1, sine)), R.add(R.mul(x1, cosine), R.mul(x0, sine))

    q8 = np.zeros((HEADS, m_blocks, 2, 32, 32), dtype=np.uint8)
    k8 = np.zeros((KV_HEADS, key_tiles, 2, 32, 32), dtype=np.uint8)
    vt8 = np.zeros((KV_HEADS, 2, key_tiles, 32, 32), dtype=np.uint8)
    q_device = np.zeros((m_blocks * 32, HEADS, HEAD_DIM), dtype=np.float32)
    k_device = np.zeros((m_blocks * 32, KV_HEADS, HEAD_DIM), dtype=np.float32)
    v_device = np.zeros((m_blocks * 32, KV_HEADS, HEAD_DIM), dtype=np.float32)
    for h in range(HEADS):
        for m in range(m_blocks):
            r0, r1 = rope(project(wq, "q", 2 * h, m), project(wq, "q", 2 * h + 1, m), m)
            for half, value in enumerate((r0, r1)):
                q8[h, m, half] = mxu0_operand("q", pack(value, g.q_code))
                q_device[m * 32 : (m + 1) * 32, h, half * 32 : (half + 1) * 32] = bf16_float(value)
                writes[f"q_h{h:02d}"].append((lay.q(h, m, half), q8[h, m, half].tobytes()))
    prefix_uploads: dict[str, bytes] = {}
    for kind in ("k", "v"):
        weights = wk if kind == "k" else wv
        code = g.k_code if kind == "k" else g.v_code
        for group in range(KV_HEADS):
            phase = f"{kind}_g{group}"
            staged = b""
            for tile in range(prefix_tiles):
                for half in range(2):
                    words = prefix["key" if kind == "k" else "value"][
                        tile * 32 : (tile + 1) * 32, group, half * 32 : (half + 1) * 32
                    ]
                    staged += physical(words)
                    packed = pack(words_tensor(words), code)
                    if kind == "k":
                        k8[group, tile, half] = mxu0_operand("k", packed)
                        writes[phase].append((lay.k(group, tile, half), packed.tobytes()))
                    else:
                        vt8[group, half, tile] = packed.T
                        writes[phase].append((lay.vt(group, half, tile), vt8[group, half, tile].tobytes()))
            if prefix_tiles:
                if lay.stage(0, 0) + len(staged) != lay.stage(prefix_tiles - 1, 1) + 2048:
                    raise AssertionError("prefix stage geometry differs")
                prefix_uploads[phase] = staged
            for m in range(m_blocks):
                x0, x1 = project(weights, kind, 2 * group, m), project(weights, kind, 2 * group + 1, m)
                if kind == "k":
                    x0, x1 = rope(x0, x1, m)
                tile = prefix_tiles + m
                for half, value in enumerate((x0, x1)):
                    target = (k_device if kind == "k" else v_device)[m * 32 : (m + 1) * 32, group]
                    target[:, half * 32 : (half + 1) * 32] = bf16_float(value)
                    if kind == "k":
                        k8[group, tile, half] = mxu0_operand("k", pack(value, code))
                        writes[phase].append((lay.k(group, tile, half), k8[group, tile, half].tobytes()))
                    else:
                        vt8[group, half, tile] = pack(value, code).T
                        writes[phase].append((lay.vt(group, half, tile), vt8[group, half, tile].tobytes()))

    # Softmax and the MXU0 QK (BF16 VPU), then the MXU1 PV independent oracle in a pool.
    qk_factor, softmax_factor, pv_factor = splat(g.qk_scale), splat(BF16_LOG2E_OVER_SQRT_D), splat(g.pv_scale)
    p8 = np.zeros((HEADS, m_blocks, key_tiles, 32, 32), dtype=np.uint8)
    p_device = np.zeros((HEADS, m_blocks * 32, key_tiles * 32), dtype=np.float32)
    for h in range(HEADS):
        group = h // (HEADS // KV_HEADS)
        for m in range(m_blocks):
            scores, global_max = [], None
            for tile in range(key_tiles):
                raw = dot(q8[h, m], k8[group, tile])
                mask_tile = words_tensor(mask_words[m * 32 : (m + 1) * 32, tile * 32 : (tile + 1) * 32])
                masked = R.add(R.mul(raw, qk_factor), mask_tile)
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
                p8[h, m, tile] = pack(probability, g.p_code)
    masked_p = int(np.count_nonzero(p8.transpose(0, 1, 3, 2, 4).reshape(HEADS, m_blocks * 32, -1)[:, ~mask_bool]))
    if masked_p or not np.isfinite(p_device).all():
        raise ValueError("masked or padded probability lane is nonzero or nonfinite")
    tasks = [(p8[h, m], vt8[h // 3, half]) for h in range(HEADS) for m in range(m_blocks) for half in range(2)]
    with ProcessPoolExecutor(max_workers=oracle_workers) as pool:
        pv_raw = list(pool.map(mxu1_accumulate_panels, tasks, chunksize=1))
    cross = torch.zeros(32, 32, dtype=torch.bfloat16)
    for tile in range(key_tiles):
        cross = R.inner_product_matmul(
            torch.from_numpy(p8[0, 0, tile].copy()).view(torch.float8_e4m3fn),
            torch.from_numpy(np.ascontiguousarray(vt8[0, 0, tile].T)).view(torch.float8_e4m3fn),
            cross,
        )
    diagnostics["mxu1_independent_equals_rtl_numerics_h0_m0_half0"] = bool(
        np.array_equal(tensor_words(cross), pv_raw[0])
    )
    att8 = np.zeros((m_blocks, O_PANELS, 32, 32), dtype=np.uint8)
    att_device = np.zeros((m_blocks * 32, O_PANELS * 32), dtype=np.float32)
    index = 0
    for h in range(HEADS):
        for m in range(m_blocks):
            for half in range(2):
                out = R.mul(words_tensor(pv_raw[index]), pv_factor)
                index += 1
                panel = 2 * h + half
                att8[m, panel] = mxu0_operand("attention_output", pack(out, g.o_act_code))
                att_device[m * 32 : (m + 1) * 32, panel * 32 : (panel + 1) * 32] = bf16_float(out)
                if g.store_attention_bf16:
                    writes[f"attn_h{h:02d}_m{m}"].append((lay.att_bf16(m, panel), physical(out)))
                writes[f"attn_h{h:02d}_m{m}"].append((lay.att_fp8(m, panel), att8[m, panel].tobytes()))
    o_device = np.zeros((m_blocks * 32, g.o_tiles * 32), dtype=np.float32)
    layer_device = np.zeros_like(o_device)
    layer_words = np.zeros((m_blocks, g.o_tiles, 32, 32), dtype=np.uint16)
    o_factor = splat(g.o_scale)
    for n in range(g.o_tiles):
        for m in range(m_blocks):
            projected = R.mul(dot(att8[m], wo[n]), o_factor)
            total = R.add(projected, words_tensor(residual_words[m, n]))
            o_device[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = bf16_float(projected)
            layer_device[m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = bf16_float(total)
            layer_words[m, n] = tensor_words(total)
            writes[f"o_n{n:02d}"].append((lay.out(m, n), physical(total)))
    # The pinned plan's projection operands carry the same FP8 codes 120..122/248..249 as the
    # board-exact true-chain MLP; the Atlas-chosen Q/K operand codes must stay inside the
    # conservative pre-true-chain MXU0 set.
    if any(ctx.admission[name] for name in ("q", "k")):
        raise ValueError(f"Atlas-chosen MXU0 operand codes leave the conservative FP8 set: {ctx.admission}")

    initial = bytearray([FILL]) * 1048576
    for m in range(m_blocks):
        for t in range(panels):
            initial[lay.residual(m, t) : lay.residual(m, t) + 2048] = physical(residual_words[m, t])
        for kind, words in (("cos", cos_words), ("sin", sin_words)):
            initial[lay.rope(m, kind) : lay.rope(m, kind) + 2048] = physical(words[m * 32 : (m + 1) * 32])
        for tile in range(key_tiles):
            initial[lay.mask(m, tile) : lay.mask(m, tile) + 2048] = physical(
                mask_words[m * 32 : (m + 1) * 32, tile * 32 : (tile + 1) * 32]
            )
    for region in OUTPUT_REGIONS:
        if region in lay.regions:
            start, size = lay.regions[region]["byte"], lay.regions[region]["bytes"]
            initial[start : start + size] = bytes([MARK]) * size
    if g.norm_weight:
        # The first phases read the BF16 norm weight from the bank before Q weights replace it.
        for t in range(panels):
            initial[lay.bank(2 * t) : lay.bank(2 * t) + 2048] = physical(norm_weight_words[:, t * 32 : (t + 1) * 32])

    def bank(tiles_: list[np.ndarray]) -> Upload:
        return Upload(lay.bank(0), b"".join(np.ascontiguousarray(tile).tobytes() for tile in tiles_))

    specs = []
    for name in names:
        kind = name.split("_")[0]
        if kind == "norm":
            uploads, count = (), 0
        elif kind == "q":
            h = int(name[3:])
            uploads = (bank([wq[2 * h + half, p] for half in range(2) for p in range(panels)]),)
            count = 2 * panels * m_blocks
        elif kind in ("k", "v"):
            group = int(name[3:])
            weights = wk if kind == "k" else wv
            uploads = (bank([weights[2 * group + half, p] for half in range(2) for p in range(panels)]),)
            if prefix_tiles:
                uploads += (Upload(lay.stage(0, 0), prefix_uploads[name], "activation_in"),)
            count = 2 * panels * m_blocks
        elif kind == "attn":
            uploads, count = (), 2 * key_tiles * 2
        else:
            n = int(name[3:])
            uploads, count = (bank([wo[n, p] for p in range(O_PANELS)]),), O_PANELS * m_blocks
        specs.append(PhaseSpec(uploads, tuple(writes[name]), expected_matmuls=count))
    slot_of_key = np.argsort(np.where(real_slot, slot_key, 10**6))[: g.keys]
    return {
        "layout": lay,
        "names": names,
        "initial": bytes(initial),
        "specs": specs,
        "writes": writes,
        "diagnostics": diagnostics,
        "layer_words": layer_words,
        "device": {
            "x": x_device,
            "q": q_device,
            "k": k_device,
            "v": v_device,
            "p": p_device[:, :, slot_of_key],
            "attention": att_device,
            "o": o_device,
            "layer": layer_device,
        },
    }


def stats(device: np.ndarray, reference: np.ndarray) -> dict:
    delta = np.abs(device - reference)
    return {
        "mae": float(delta.mean()),
        "max_abs": float(delta.max()),
        "reference_max_abs": float(np.abs(reference).max()),
    }


def attention_errors(g: Geometry, device: dict, arrays: dict[str, np.ndarray]) -> dict:
    rows, hidden = slice(0, g.queries), g.hidden
    own = "_expert" if g.cache_keys else ""
    return {
        "input_rmsnorm": stats(device["x"][rows, :hidden], arrays["attention_input_fp32"]),
        "q_rope": stats(device["q"][rows], arrays["q_rope_fp32"]),
        f"k_rope{own}": stats(device["k"][rows], arrays["k_rope_fp32"]),
        f"v{own}": stats(device["v"][rows], arrays["v_proj_output_fp32"].reshape(g.queries, KV_HEADS, HEAD_DIM)),
        "probabilities": stats(device["p"][:, rows], arrays["probabilities_fp32"]),
        "attention_output_pre_o_proj": stats(device["attention"][rows], arrays["attention_output_fp32"]),
        "o_proj_output": stats(device["o"][rows, :hidden], arrays["o_proj_output_fp32"]),
        "attention_half_output_with_residual": stats(
            device["layer"][rows, :hidden], arrays["attention_half_output_fp32"]
        ),
    }


def useful_macs(g: Geometry) -> dict[str, int]:
    return {
        "q_proj": g.queries * HEADS * HEAD_DIM * g.hidden,
        "k_proj": g.queries * KV_HEADS * HEAD_DIM * g.hidden,
        "v_proj": g.queries * KV_HEADS * HEAD_DIM * g.hidden,
        "qk": HEADS * g.queries * g.keys * HEAD_DIM,
        "pv": HEADS * g.queries * g.keys * HEAD_DIM,
        "o_proj": g.queries * g.hidden * HEADS * HEAD_DIM,
    }


def phase_kind_totals(rows: list[dict]) -> tuple[dict, dict]:
    kinds: dict[str, dict] = {}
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
    return kinds, upload_by_category


ORACLE_COMPONENTS = {
    "mxu0": "independent ordered FP8 FMA library (ctypes), differential vs npu_model fma_bits",
    "mxu1": "independent pure-integer anchored dot (independent_mxu1_attention_oracle.py)",
    "fp8_pack": "atlas_mlir_native pack_bf16_lane, every tile equal to RtlNumerics.to_fp8",
    "xlu_transpose": "numpy transpose",
    "bf16_vpu": "npu_model RtlNumerics (RTL-exhaustive unary tables for exp2/rcp/sqrt; "
    "truncating add/sub, RNE mul, balanced row_sum, ordered row_max); not independent of npu_model numerics",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES), default="expert")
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
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    g = GEOMETRIES[args.geometry]
    receipt, receipt_raw, arrays = check_fixture(args.fixture, args.fixture_receipt, g)
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    if (
        abi.get("schema") != SCHEMA
        or abi.get("layer_type") != g.layer_type
        or abi["source_fixture_sha256"] != receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(receipt_raw)
        or abi["phase_names"] != phase_names(g)
        or abi["vmem_regions"] != Layout(g).regions
    ):
        raise ValueError(f"{g.name} attention layer source or phase ABI differs")
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)
    ctx = OracleContext(args.oracle_lib)
    oracle = build_oracle(g, arrays, ctx, args.oracle_workers)
    names, lay = oracle["names"], oracle["layout"]
    if args.probe:
        probe(args.probe, names, programs, images, operation_counts, oracle["initial"], oracle["specs"], lay.regions)
        return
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
    )
    write_state_manifest(
        args.export_state_dir,
        args.phase_dir,
        args.compiled_dir,
        exported,
        source_fixture_sha256=receipt["fixture_sha256"],
    )
    errors = attention_errors(g, oracle["device"], arrays)
    diagnostics = oracle["diagnostics"]
    p_sum = oracle["device"]["p"][:, : g.queries].sum(-1)
    diagnostics["device_probability_row_sum_range"] = [float(p_sum.min()), float(p_sum.max())]
    useful = useful_macs(g)
    mxu0_useful = sum(value for key, value in useful.items() if key != "pv")
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    kinds, upload_by_category = phase_kind_totals(runs[0])
    initial_sources = {
        "residual_input_bf16": lay.regions["residual_bf16"]["bytes"],
        "rope_tables_bf16": lay.regions["rope_tables_bf16"]["bytes"],
        "mask_bf16": lay.regions["mask_bf16"]["bytes"],
    }
    if g.norm_weight:
        initial_sources["input_norm_weight_bf16"] = g.panels * 2048
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": SCOPES[g.name],
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_sublayer",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(ctx.triples),
        "oracle_components": ORACLE_COMPONENTS,
        "initial_vmem_fill_byte": FILL,
        "initial_marker_byte": MARK,
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "upload_bytes_between_phases_by_category": upload_by_category,
        "initial_image_source_bytes": initial_sources,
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
            b"".join(value for name in names if name.startswith("o_n") for _, value in oracle["writes"][name])
        ),
        "torchao_fp32_error": errors,
        "diagnostics": diagnostics,
        "mxu0_operand_bytes_outside_conservative_set": ctx.admission,
    }
    if g.name != "expert":
        result["source_attention_mask"] = {
            "true_count": int(arrays["attention_mask"].sum()),
            "dense_qk_pv_macs_counted": True,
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


def probe(selection: str, names, programs, images, operation_counts, initial: bytes, specs, regions: dict) -> None:
    """Debug aid: run selected phases from their oracle-chained pre-state and name the first differing region."""
    import layer_phase_replay as lpr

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

    for name in selection.split(","):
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
