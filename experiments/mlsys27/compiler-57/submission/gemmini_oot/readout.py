"""Accumulator seeding and readout: the one definition of what a store applies, shared by every contraction.

Public surface (used by lower/contraction.py, lower/conv.py and the composition lowerings):
  Seed(at, stride)          i32 words added before the first product (stride 0 = one row for all rows)
  Exit(at, stride, ...)     one store of the finished accumulator block (raw i32, or scaled/saturated i8)
  parse_epilogue(attrs, n)  ABI epilogue stages in listed order -> Readout, or Decline
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from .devir import Aff
from .program import Decline


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


@dataclass(frozen=True)
class Seed:
    """i32 accumulator seed. Row m, column j is read at `at + m*stride + j*4`. stride 0 repeats a [N] row.
    spread: one value per row, stored 16 times over ([M, 16]) and read at `at + m*stride` for every column tile."""
    at: Aff
    stride: int = 0
    spread: bool = False


@dataclass(frozen=True)
class Pool:
    """Max pooling of the [H, W] output points in the store path (pads with zero cells)."""
    dims: tuple      # (H, W) of the un-pooled points
    size: int
    stride: int
    pad: tuple       # (top, left, bottom, right)

    @property
    def out(self):
        (h, w), (t, l, b, r) = self.dims, self.pad
        return (h + t + b - self.size) // self.stride + 1, (w + l + r - self.size) // self.stride + 1


@dataclass(frozen=True)
class Exit:
    """One store of the result. Row m, column j lands at `at + m*stride + j*width`.

    dtype "i32": the raw accumulator; scale/gains/relu must stay at their defaults.
    dtype "i8":  relu (if set, on the accumulator), then sat8(rne(f32(acc) * scale)).
    scale: a float, or an Aff pointing at one live f32.
    gains: per-column multipliers replacing `scale`: a tuple of floats, or an Aff pointing at live f32[N].
    pool:  Pool, or None.
    """
    at: Aff
    stride: int
    dtype: str = "i32"
    scale: object = 1.0
    gains: object = None
    relu: bool = False
    pool: Pool | None = None

    @property
    def width(self) -> int:
        return 4 if self.dtype == "i32" else 1


# ---- ABI epilogue -> readout ---------------------------------------------------------------------

_EXACT_HOST = ("scale_numerator", "scale_denominator", "zero_point", "quant_min", "quant_max", "rounding")
_STAGES = ("bias_add", "bias", "requant", "acc_scale", "relu", "maxpool")


@dataclass(frozen=True)
class Readout:
    """What the store path applies. `at`/`stride` are filled in by `exit`."""
    dtype: str
    scale: float = 1.0
    gains: tuple | None = None
    relu: bool = False
    pool: Pool | None = None
    bias: bool = False

    def exit(self, at: Aff, stride: int) -> Exit:
        return Exit(at, stride, self.dtype, self.scale, self.gains, self.relu, self.pool)


def _pair(v, what):
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(int(x) >= 1 for x in v)):
        raise Decline(f"maxpool needs a positive two-entry {what}", "maxpool")
    return int(v[0]), int(v[1])


def _pool(attrs, relu: bool, m: int) -> Pool:
    for key in ("pool_in_dims", "pool_size", "pool_stride"):
        if key not in attrs:
            raise Decline(f"maxpool without {key}", "maxpool")
    dims = _pair(attrs["pool_in_dims"], "pool_in_dims")
    (ph, pw), (sh, sw) = _pair(attrs["pool_size"], "pool_size"), _pair(attrs["pool_stride"], "pool_stride")
    pad = tuple(int(x) for x in attrs.get("pool_padding", [0, 0, 0, 0]))
    if len(pad) != 4 or min(pad) < 0:
        raise Decline("maxpool padding must be four non-negative extents", "maxpool")
    if m % (dims[0] * dims[1]):
        raise Decline("pool_in_dims do not divide the committed rows", "maxpool")
    if ph != pw or sh != sw:
        raise Decline("the store path pools one square window with one stride", "maxpool")
    if ph > 3 or sh > 3:
        raise Decline("the store path's window and stride registers end at 3", "maxpool")
    p = Pool(dims, ph, sh, pad)
    if min(p.out) < 1:
        raise Decline("maxpool window larger than its padded input", "maxpool")
    if any(pad):
        if pad[0] > 3 or pad[1] > 3:
            raise Decline("the store path's pool padding registers end at 3", "maxpool")
        if "pool_pad_value" not in attrs:
            raise Decline("padded maxpool without pool_pad_value", "maxpool")
        value = int(attrs["pool_pad_value"])
        # The hardware's padded cell is 0. A negative pad value is equal to it exactly when a ReLU makes every
        # real cell >= 0 and every window holds a real cell.
        covered = all(o * sh - lo < n and o * sh - lo + ph > 0
                      for n, lo, out in ((dims[0], pad[0], p.out[0]), (dims[1], pad[1], p.out[1]))
                      for o in range(out))
        if not covered:
            raise Decline("a pooling window consists of padding only", "maxpool")
        if value != 0 and not (value < 0 and relu):
            raise Decline(f"pool pad value {value} is not realized by the store path's zero cells", "maxpool")
    return p


def parse_epilogue(attrs: dict, m: int, n: int) -> Readout:
    """Prove the listed stage order equal to the hardware order (seed, relu, scale, saturate, pool)."""
    stages = list(attrs.get("epilogue", []))
    dtype = attrs.get("output_dtype", "i32")
    for s in stages:
        if s not in _STAGES:
            raise Decline(f"unknown epilogue stage {s!r}", "commit")
    if "requant" in stages:
        raise Decline("no declared readout of this target performs 'requant' (an integer rounding shift)", "requant")
    if len(set(stages)) != len(stages) or {"bias", "bias_add"} <= set(stages):
        raise Decline("an epilogue stage is listed twice", "commit")
    bias = "bias" in stages or "bias_add" in stages
    if bias:
        if stages[0] not in ("bias", "bias_add"):
            raise Decline("a bias after another stage is not an accumulator seed", "bias_add")
        stages = stages[1:]
        if "bias" not in attrs:
            raise Decline("bias stage names no tensor", "bias_add")
    if dtype == "i32":
        if stages:
            raise Decline(f"the raw i32 readout applies no stage, {stages} requested", "commit")
        return Readout("i32", bias=bias)
    if dtype != "i8":
        raise Decline(f"no readout produces {dtype}", "commit")
    if any(key in attrs for key in _EXACT_HOST):
        raise Decline("exact rational requantization is not the binary32 device readout", "acc_scale")
    scale, gains = 1.0, None
    if "acc_scale" in stages:
        if ("acc_scale" in attrs) == ("acc_scale_by_column" in attrs):
            raise Decline("acc_scale needs exactly one of acc_scale / acc_scale_by_column", "acc_scale")
        if "acc_scale" in attrs:
            scale = f32(attrs["acc_scale"])
        else:
            gains = tuple(f32(g) for g in attrs["acc_scale_by_column"])
            if len(gains) != n:
                raise Decline("acc_scale_by_column needs one multiplier per output column", "acc_scale")
            if len(set(gains)) == 1:
                scale, gains = gains[0], None
        every = gains or (scale,)
        if not all(math.isfinite(g) for g in every):
            raise Decline("non-finite readout multiplier", "acc_scale")
        at = stages.index("acc_scale")
        # ReLU and max commute with a non-decreasing map that fixes 0; the hardware applies ReLU first and pools last.
        if min(every) < 0 and ("relu" in stages[at:] or "maxpool" in stages[:at]):
            raise Decline("a negative multiplier does not commute with the listed stage order", "acc_scale")
    relu = "relu" in stages
    pool = _pool(attrs, relu, m) if "maxpool" in stages else None
    return Readout("i8", scale, gains, relu, pool, bias)
