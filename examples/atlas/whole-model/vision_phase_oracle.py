#!/usr/bin/env python3
"""Batched exact oracle primitives for the SigLIP vision phase sequences.

* MXU0 contractions: the independent ordered FP8 FMA library (ctypes), checked
  against the pinned model's ``fma_bits`` on 20,000 random triples, run in a
  process pool.
* MXU1 contractions: a vectorized port of the pure-integer anchored dot of
  ``independent_mxu1_attention_oracle.py``, checked against that scalar code
  and against npu_model's ``inner_product_matmul`` on sampled tiles.
* FP8 packs: an independent PyTorch E4M3FN cast with the FP8Pack flush and
  clamp rules, required to equal ``RtlNumerics.to_fp8`` on every packed tile
  and Atlas's lane packer on a sample.
* BF16 VPU arithmetic: npu_model ``RtlNumerics`` on batched tensors (exhaustive
  RTL unary tables, truncating add/sub, RNE mul, balanced row_sum, ordered
  row_max). This part is not independent of npu_model.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import random
from pathlib import Path

import numpy as np
import torch

MXU0_ADMITTED = np.zeros(256, dtype=bool)
MXU0_ADMITTED[[0, *range(8, 120), *range(136, 248)]] = True
ORACLE_COMPONENTS = {
    "mxu0": "independent ordered FP8 FMA library (ctypes), differential vs npu_model fma_bits",
    "mxu1": "vectorized port of the pure-integer anchored dot (independent_mxu1_attention_oracle.py), "
    "checked against the scalar code and npu_model inner_product_matmul on sampled tiles",
    "fp8_pack": "independent PyTorch E4M3FN cast with FP8Pack flush/clamp, equal to RtlNumerics.to_fp8 on every "
    "tile and to atlas_mlir_native pack_bf16_lane on a sample",
    "xlu_transpose": "numpy transpose",
    "bf16_vpu": "npu_model RtlNumerics (RTL-exhaustive unary tables for exp2/rcp/sqrt/tanh/cube; truncating "
    "add/sub, RNE mul, balanced row_sum, ordered row_max/max); not independent of npu_model numerics",
}

_LIBRARY: dict = {}


def words_tensor(words: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(words, dtype=np.uint16).view(np.int16).copy()).view(torch.bfloat16)


def tensor_words(value: torch.Tensor) -> np.ndarray:
    return value.contiguous().view(torch.int16).numpy().view(np.uint16).copy()


def bf16_words_of(values: np.ndarray) -> np.ndarray:
    return tensor_words(torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(torch.bfloat16))


def splat(bits: int) -> torch.Tensor:
    return words_tensor(np.full((32, 32), bits, dtype=np.uint16))


def tiles(matrix: np.ndarray) -> np.ndarray:
    """[R, C] -> [R/32, C/32, 32, 32]."""
    r, c = matrix.shape
    return np.ascontiguousarray(matrix.reshape(r // 32, 32, c // 32, 32).transpose(0, 2, 1, 3))


def broadcast_tiles(vector: np.ndarray) -> np.ndarray:
    """FP32 per-column parameter -> BF16 (RNE) tiles [N/32, 32, 32] whose rows all equal the vector."""
    words = bf16_words_of(vector).reshape(-1, 32)
    return np.ascontiguousarray(np.broadcast_to(words[:, None, :], (words.shape[0], 32, 32)))


def physical(words: np.ndarray) -> bytes:
    """Atlas BF16 register-pair layout of one or more 32x32 tiles (left 16 columns, then right 16)."""
    words = np.ascontiguousarray(words, dtype=np.uint16)
    flat = words.reshape(-1, 32, 32)
    halves = np.concatenate((flat[:, :, :16].reshape(-1, 512), flat[:, :, 16:].reshape(-1, 512)), axis=1)
    return halves.astype("<u2").tobytes()


def _dot_worker(task: tuple[str, np.ndarray, np.ndarray]) -> np.ndarray:
    path, left, right = task
    if path not in _LIBRARY:
        library = ctypes.CDLL(path)
        library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        _LIBRARY[path] = library
    library = _LIBRARY[path]
    out = np.empty((left.shape[0], 32, 32), dtype=np.uint16)
    for i in range(left.shape[0]):
        a, w = np.ascontiguousarray(left[i]), np.ascontiguousarray(right[i])
        library.atlas_ordered_dot(a.ctypes.data, w.ctypes.data, a.shape[0], out[i].ctypes.data)
    return out


def _product_fields(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = a.astype(np.int64), b.astype(np.int64)
    sign = ((a ^ b) >> 7) & 1
    a_exp, b_exp = (a >> 3) & 15, (b >> 3) & 15
    significand = (8 + (a & 7)) * (8 + (b & 7))
    carry = significand >> 7
    exponent = np.where((a_exp == 0) | (b_exp == 0), 0, a_exp + b_exp - 1 + carry)
    fraction = np.where(carry == 1, significand, significand * 2) & 127
    return sign, exponent, fraction


def anchored_step(activation: np.ndarray, weight: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Vectorized ``_anchor_dot``: activation [B,32 rows,32 k], weight [B,32 cols,32 k], previous [B,32,32] BF16."""
    sign, exponent, fraction = _product_fields(activation[:, :, None, :], weight[:, None, :, :])
    previous = previous.astype(np.int64)
    prev_exponent, prev_fraction = (previous >> 7) & 255, previous & 127
    product_exponent = np.where(exponent > 0, exponent - 13, -(10**6))
    partial = np.where(previous & 0x7FFF, prev_exponent - 127, -1024)
    anchor = np.maximum(np.maximum(product_exponent.max(-1), partial), -1024) + 7
    shift = np.clip(anchor[..., None] - product_exponent, 0, 63)
    magnitude = ((128 | fraction) << 24) >> shift
    magnitude = np.where(exponent > 0, magnitude, 0)
    total = np.where(sign == 1, -magnitude, magnitude).sum(-1)
    displacement = anchor - (prev_exponent - 127) - 24
    previous_sig = np.where(prev_exponent > 0, 128, 0) | prev_fraction
    previous_mag = np.where(
        (displacement >= 32) | (displacement < -31),
        0,
        np.where(
            displacement >= 0,
            previous_sig >> np.clip(displacement, 0, 63),
            (previous_sig << np.clip(-displacement, 0, 63)) & 0xFFFFFFFF,
        ),
    )
    total = total + np.where(previous & 0x8000, -previous_mag, previous_mag)
    total = (total + (1 << 31)) % (1 << 32) - (1 << 31)
    out_sign = (total < 0).astype(np.int64)
    magnitude = np.abs(total)
    lead = np.frexp(magnitude.astype(np.float64))[1].astype(np.int64) - 1
    shift = np.maximum(0, lead - 7)
    significand = magnitude >> shift
    remainder = magnitude & ((np.int64(1) << shift) - 1)
    half = np.where(shift > 0, np.int64(1) << np.maximum(shift - 1, 0), 0)
    round_up = (shift > 0) & ((remainder > half) | ((remainder == half) & ((significand & 1) == 1)))
    significand = significand + round_up
    overflow = significand >= 256
    significand = np.where(overflow, significand >> 1, significand)
    lead = lead + overflow
    out_exponent = lead + anchor - 31 + 127
    result = (out_sign << 15) | (np.clip(out_exponent, 0, 255) << 7) | (significand & 127)
    result = np.where(out_exponent >= 255, (out_sign << 15) | 0x7F7F, result)
    result = np.where((out_exponent <= 0) | (total == 0), 0, result)
    return result.astype(np.uint16)


class Oracle:
    def __init__(self, oracle_lib: Path, workers: int) -> None:
        from atlas_mlir_native.pack_lane import pack_bf16_lane
        from npu_model.configs.numerics import RtlNumerics
        from npu_model.configs.rtl_math import fma_bits

        self.R, self._lane = RtlNumerics, pack_bf16_lane
        self.path = str(oracle_lib.resolve(strict=True))
        library = ctypes.CDLL(self.path)
        library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
        library.atlas_ordered_fma.restype = ctypes.c_uint16
        rng = random.Random(317)
        self.triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(20000)]
        if any(library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c) for a, b, c in self.triples):
            raise ValueError("native ordered-FMA oracle differs from pinned model RTL")
        self.workers = workers
        self.admission: dict[str, int] = {}
        self.checks = {"packed_tiles": 0, "lane_sampled_tiles": 0, "mxu1_sampled_tiles": 0}
        self._rng = np.random.default_rng(317)
        self._check_mxu1_port()

    def dots(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Ordered MXU0 contractions from a zero accumulator: [B, P, 32, 32] x [B, P, 32(N), 32(K)] -> [B, 32, 32]."""
        if left.shape != right.shape or left.shape[-2:] != (32, 32):
            raise ValueError("ordered dot geometry differs")
        left = np.ascontiguousarray(left, dtype=np.uint8)
        right = np.ascontiguousarray(right, dtype=np.uint8)
        chunk = max(1, -(-left.shape[0] // (self.workers * 4)))
        tasks = [(self.path, left[i : i + chunk], right[i : i + chunk]) for i in range(0, left.shape[0], chunk)]
        with multiprocessing.get_context("fork").Pool(self.workers) as pool:
            return np.concatenate(pool.map(_dot_worker, tasks, chunksize=1))

    def census(self, name: str, codes: np.ndarray) -> np.ndarray:
        self.admission[name] = self.admission.get(name, 0) + int(np.count_nonzero(~MXU0_ADMITTED[codes]))
        return codes

    def pack(self, value: torch.Tensor, code: int) -> np.ndarray:
        """FP8 bytes of BF16 tiles [..., 32, 32]; independent cast == RtlNumerics.to_fp8 on every tile."""
        flat = value.reshape(-1, 32, 32)
        source = flat.float()
        scaled = source * 2.0 ** (127 - code)
        independent = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
        flush = (scaled.abs() < 0.01513671875) | (source.abs() < 2.0**-126) | torch.isnan(source)
        independent[flush.numpy()] = 0
        independent[independent == 0x80] = 0
        rtl = self.R.to_fp8(flat, code).contiguous().view(torch.uint8).numpy()
        if not np.array_equal(independent, rtl):
            raise ValueError(f"FP8 pack differs from the RTL converter at code {code}")
        words = tensor_words(flat)
        for index in self._rng.choice(flat.shape[0], size=min(2, flat.shape[0]), replace=False):
            lane = np.fromiter((self._lane(int(x), code) for x in words[index].flat), dtype=np.uint8, count=1024)
            if not np.array_equal(lane.reshape(32, 32), independent[index]):
                raise ValueError(f"FP8 pack differs from the Atlas lane packer at code {code}")
            self.checks["lane_sampled_tiles"] += 1
        self.checks["packed_tiles"] += flat.shape[0]
        return independent.reshape(*value.shape[:-2], 32, 32)

    def _check_mxu1_port(self) -> None:
        from independent_mxu1_attention_oracle import _anchor_dot

        a = self._rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
        w = self._rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
        a[:, :, ::7] = 0
        previous = self._rng.integers(0, 65536, (2, 32, 32)).astype(np.uint16)
        previous[0, :4] = 0
        vector = anchored_step(a, w, previous)
        for b in range(2):
            for r in range(32):
                for c in range(32):
                    if _anchor_dot(a[b, r], w[b, c], int(previous[b, r, c])) != vector[b, r, c]:
                        raise ValueError("vectorized anchored dot differs from the scalar integer oracle")

    def mxu1_chain(self, activation: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Ordered MXU1 K32 panels from zero: activation/weight [B, T, 32, 32] -> [B, 32, 32] BF16 words."""
        result = np.zeros((activation.shape[0], 32, 32), dtype=np.uint16)
        for t in range(activation.shape[1]):
            result = anchored_step(activation[:, t], weight[:, t], result)
        sample = int(self._rng.integers(activation.shape[0]))
        cross = torch.zeros(32, 32, dtype=torch.bfloat16)
        for t in range(activation.shape[1]):
            cross = self.R.inner_product_matmul(
                torch.from_numpy(activation[sample, t].copy()).view(torch.float8_e4m3fn),
                torch.from_numpy(np.ascontiguousarray(weight[sample, t].T)).view(torch.float8_e4m3fn),
                cross,
            )
        if not np.array_equal(tensor_words(cross), result[sample]):
            raise ValueError("vectorized MXU1 oracle differs from npu_model inner_product_matmul")
        self.checks["mxu1_sampled_tiles"] += 1
        return result

    def counter_sum(self, values: list[torch.Tensor]) -> torch.Tensor:
        """The emitter's binary-counter truncating add tree."""
        stack: list[tuple[int, torch.Tensor]] = []
        for value in values:
            level = 0
            while stack and stack[-1][0] == level:
                value = self.R.add(stack.pop()[1], value)
                level += 1
            stack.append((level, value))
        total = stack.pop()[1]
        while stack:
            total = self.R.add(stack.pop()[1], total)
        return total

    def row(self, kind: str, value: torch.Tensor) -> torch.Tensor:
        reduced = self.R.row_sum(value) if kind == "row_sum" else self.R.amax(value, -1)
        return reduced.expand_as(value).contiguous()

    def layer_norm(self, h: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, inv: int, eps: int) -> torch.Tensor:
        """h [B, T, 32, 32]; gamma/beta [T, 32, 32]; mirrors ``Emitter.layer_norm``."""
        R, panels = self.R, h.shape[1]
        mean = R.mul(self.counter_sum([self.row("row_sum", h[:, t]) for t in range(panels)]), splat(inv))
        centered = R.sub(h, mean[:, None])
        squares = [self.row("row_sum", R.mul(centered[:, t], centered[:, t])) for t in range(panels)]
        variance = R.mul(self.counter_sum(squares), splat(inv))
        rstd = R.unary("rcp", R.unary("sqrt", R.add(variance, splat(eps))))
        return R.add(R.mul(R.mul(centered, rstd[:, None]), gamma), beta)

    def gelu(self, z: torch.Tensor, half: int, one: int, cubic: int, root: int) -> torch.Tensor:
        """Mirrors ``Emitter.gelu``."""
        R = self.R
        inner = R.mul(R.add(z, R.mul(R.unary("cube", z), splat(cubic))), splat(root))
        return R.mul(R.mul(z, splat(half)), R.add(splat(one), R.unary("tanh", inner)))
