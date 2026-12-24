"""Proofs that one binary32 device readout equals an exact rational requantization.

Device (accumulator readout):  sat8(RNE(f32(f32(relu?(a)) * S))), a = m * gain + bias, S a binary32 word.
Source:                        clamp(RNE(m * num / den) + zero_point, quant_min, quant_max), one exact rational.

Both sides are nondecreasing step functions of the integer m. The source steps are computed in unbounded
integers; the device side is evaluated with binary32 arithmetic at every reachable m. Domains above
`EXHAUSTIVE` points are evaluated at both sides of every source step and at the domain ends, which decides
equality everywhere because of monotonicity.
"""
from __future__ import annotations

import math
from functools import lru_cache
from fractions import Fraction

import numpy as np

EXHAUSTIVE = 1 << 21


def _steps(num: int, den: int, zero_point: int, qmin: int, qmax: int) -> list[int]:
    """t[i] = least integer m whose source output is at least qmin + 1 + i."""
    out = []
    for y in range(qmin + 1, qmax + 1):
        k = y - zero_point  # RNE(m*num/den) >= k  <=>  2*m*num >= (2k-1)*den, strict when k is odd
        lhs, rhs = 2 * num, (2 * k - 1) * den
        out.append(-((-rhs) // lhs) if k % 2 == 0 else rhs // lhs + 1)
    return out


def _points(lo: int, hi: int, steps: list[int]) -> np.ndarray:
    if hi - lo < EXHAUSTIVE:
        return np.arange(lo, hi + 1, dtype=np.int64)
    near = {lo, hi}
    for t in steps:
        near.update(m for m in (t - 1, t) if lo <= m <= hi)
    return np.array(sorted(near), dtype=np.int64)


def source_output(m: np.ndarray, num: int, den: int, zero_point=0, qmin=-128, qmax=127) -> np.ndarray:
    big = 1 << 62
    steps = np.array([max(-big, min(big, t)) for t in _steps(num, den, zero_point, qmin, qmax)], dtype=np.int64)
    return qmin + np.searchsorted(steps, m, side="right")


def device_output(a: np.ndarray, scale: np.float32, relu: bool) -> np.ndarray:
    if relu:
        a = np.maximum(a, 0)
    return np.clip(np.rint(a.astype(np.float32) * np.float32(scale)), -128, 127).astype(np.int64)


def _neighbours(target: Fraction, reach=3) -> list[np.float32]:
    x = np.float32(target.numerator / target.denominator)
    if not np.isfinite(x) or x < np.finfo(np.float32).tiny:
        return []
    up, down, out = x, x, [x]
    for _ in range(reach):
        up, down = np.nextafter(up, np.float32(np.inf)), np.nextafter(down, np.float32(0))
        out += [up, down]
    return [s for s in out if np.isfinite(s) and s >= np.finfo(np.float32).tiny]


@lru_cache(maxsize=4096)
def exact_multiplier(bound: int, num: int, den: int, lo: int | None = None) -> float | None:
    """f32 multiplier whose device readout equals clamp_i8(RNE(m*num/den)) for every integer m in
    [lo, bound] (lo defaults to -bound), or None."""
    r = find_readout((((-bound if lo is None else lo), bound, den),), num, max_gain=1)
    return None if r is None else r[1]


@lru_cache(maxsize=4096)
def find_readout(domains: tuple, num: int, zero_point=0, qmin=-128, qmax=127, max_gain=1):
    """One readout shared by several integer domains.

    domains: ((lo, hi, den), ...); an output m of a domain means clamp(RNE(m * num / den) + zp).
    Returns (L, scale, bias, relu): the accumulator holds m * (L // den) + bias, L a common multiple of
    every den, and one f32 `scale` is exact on all domains; or None.
    """
    if num <= 0 or not -128 <= qmin <= qmax <= 127:
        return None
    base = math.lcm(*(d for _, _, d in domains))
    cases = []
    for lo, hi, den in domains:
        m = _points(lo, hi, _steps(num, den, zero_point, qmin, qmax))
        cases.append((m, source_output(m, num, den, zero_point, qmin, qmax), den))
    for gain in range(1, max_gain + 1):
        L = base * gain
        if any(max(abs(lo), abs(hi)) * (L // den) >= 1 << 30 for lo, hi, den in domains):
            break
        shift = Fraction(zero_point * L, num)
        if abs(shift) >= 1 << 30:
            break
        for bias in sorted({math.floor(shift), math.ceil(shift)}):
            for scale in _neighbours(Fraction(num, L)):
                for relu in (False, True):
                    if all(np.array_equal(device_output(m * (L // den) + bias, scale, relu), want)
                           for m, want, den in cases):
                        return L, float(scale), bias, relu
    return None
