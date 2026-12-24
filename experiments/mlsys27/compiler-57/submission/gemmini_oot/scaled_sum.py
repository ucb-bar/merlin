"""Exact plans for  y = clamp(rne(a*l + b*r + c) + zero_point, lo, hi)  over int8 l, r and rational a, b, c.

Single(W, C, scale, relu)      y = readout(W.x + C), weights up to 24 bits, one f32 readout scale.
Double(coarse, ...)            t = a*l + b*r + c is split as  2^p q + (t - 2^p q): q is a coarse readout (or two), the rest is
                               an exact accumulator value D*(t - 2^p q) read out at 1/D.  2^p q is even, so the half-even
                               rounding of the rest is the half-even rounding of t, whatever q's own error was.
    by_sign                    binary32 cannot hold a rest next to, but not on, a rounding boundary.  With h = rne(2*rest)
                               the exact difference u = D*rest - h*D/2 is small there, and rest rounds as h/2 moved
                               towards sign(u): rne((512 h + sat(u)) / 1024).
Every returned plan was replayed on all codes (or all 65536 pairs) through the store path's true arithmetic:
int32 -> binary32 half-even, binary32 product half-even, half-even to integer, saturation.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import lcm

import numpy as np

ACC = (1 << 31) - (1 << 17)            # leaves room for the balanced low digits of a byte-shifted partial sum
CODES = np.arange(-128, 128, dtype=np.int64)


@dataclass(frozen=True)
class Single:
    weights: tuple
    constant: int
    scale: float
    relu: bool = False


@dataclass(frozen=True)
class Double:
    coarse: tuple          # Single per coarse readout q_i; its weights cover the operands, then q_0 .. q_(i-1)
    shifts: tuple          # p_i
    weights: tuple         # D*a, D*b rounded to integers, then -D*2^p_i
    constant: int
    log_d: int
    offset: int            # added to sum(2^p_i q_i) + rest
    by_sign: bool = False  # the rest is rounded through its nearest half h/2 and the sign of what remains


def readout(v, scale, relu=False):
    v = np.maximum(v, 0) if relu else v
    with np.errstate(all="ignore"):
        p = v.astype(np.float32) * np.float32(scale)
        return np.clip(np.rint(p), -128, 127).astype(np.int64)


def byte_digits(w: int) -> list[int]:
    """Balanced signed bytes, least significant first."""
    out = []
    while w:
        d = ((w + 128) & 255) - 128
        out.append(d)
        w = (w - d) >> 8
    return out


class Target:
    """The definition on every operand code, in exact integers."""

    def __init__(self, gains, c, zp, lo, hi):
        self.gains, self.c, self.zp, self.lo, self.hi = gains, c, zp, lo, hi
        grid = np.meshgrid(*[CODES] * len(gains), indexing="ij")
        self.x = [g.ravel() for g in grid]
        den = lcm(c.denominator, *[g.denominator for g in gains])
        ns, nc = [int(g * den) for g in gains], int(c * den)
        big = sum(abs(n) for n in ns) * 128 + abs(nc)
        kind = np.int64 if big < 1 << 61 and den < 1 << 61 else object
        n = sum(x.astype(kind) * k for x, k in zip(self.x, ns)) + nc
        q, r = n // den, n % den
        up = (2 * r > den) | ((2 * r == den) & (q % 2 == 1))
        q = q + up.astype(np.int64)
        limit = 1 << 40
        if kind is object:
            q = np.minimum(np.maximum(q, -limit), limit)
        self.q = q.astype(np.int64)                                # rne(t)
        self.want = np.clip(self.q + zp, lo, hi)
        # Distance of t from the nearest rounding boundary, and whether that boundary changes y.
        half = np.abs(2 * r - den)
        self.gap = (half / (2 * den)).astype(np.float64) if kind is object else half / (2.0 * den)
        live = (self.q + zp >= lo - 1) & (self.q + zp <= hi + 1)
        order = np.argsort(np.where(live, self.gap, 9.0), kind="stable")
        self.order, self.sorted_gap = order, np.where(live, self.gap, 9.0)[order]
        self.t_max = float(max(abs(int(self.q.max())), abs(int(self.q.min())))) + 1


def _reciprocals(m):
    """binary32 candidates for 1/m around the nearest one."""
    g = (1.0 / np.asarray(m, np.float64)).astype(np.float32)
    return g, np.nextafter(g, np.float32(0)), np.nextafter(g, np.float32(1))


def _single(t: Target, ms, relu: bool, chunk=128):
    """First multiplier of ms whose integer weights and one readout reproduce t everywhere."""
    gains = [float(g) for g in t.gains]
    c = float(t.c + t.zp)
    ms = np.asarray(ms, np.float64)
    for i in range(0, len(ms), chunk):
        m = ms[i:i + chunk]
        W = [np.rint(g * m).astype(np.int64) for g in gains]
        C = np.rint(c * m).astype(np.int64)
        fits = sum(np.abs(w) for w in W) * 128 + np.abs(C) < ACC
        # Boundaries nearer than the weights' and the readout's rounding can move are the only ones at risk.
        slack = (64.0 * len(gains) + 0.5) / m.min() + 2.0 ** -14
        near = t.order[: max(int(np.searchsorted(t.sorted_gap, slack)), 64)]
        x = [v[near] for v in t.x]
        v = sum(w[:, None] * y[None, :] for w, y in zip(W, x)) + C[:, None]
        want = t.want[near][None, :]
        for scales in _reciprocals(m):
            good = fits & (readout(v, scales[:, None], relu) == want).all(1)
            for j in np.flatnonzero(good):
                w = tuple(int(a[j]) for a in W)
                full = sum(k * y for k, y in zip(w, t.x)) + int(C[j])
                if np.array_equal(readout(full, scales[j], relu), t.want):
                    return Single(w, int(C[j]), float(scales[j]), relu)
    return None


def _multipliers(t: Target):
    """Multiplier batches, cheapest device form first."""
    peak = max(float(abs(g)) for g in t.gains)
    c = t.c + t.zp
    den = lcm(c.denominator, *[g.denominator for g in t.gains])
    num = np.gcd.reduce([int(g * den) for g in t.gains if g] + ([int(c * den)] if c else []), dtype=object)
    exact = float(Fraction(den, int(num)))                      # the smallest multiplier with integer weights
    if peak * exact <= 508:
        yield [exact]
    yield [exact * k for k in range(1, 17) if peak * exact * k <= 127]
    yield np.arange(1, 128) / peak                              # one mesh pass per operand
    top = min(ACC / (t.t_max + 1), 8300000 / peak)              # accumulator and three digit levels
    odd = np.arange(1 << 15, 1 << 16, dtype=np.float64)         # few significant bits: exact ties stay exact
    two = odd[(odd % 7 == 0)] / 65536.0 * min(32000 / peak, top)
    yield two[::16]                                             # two digit levels
    p = np.floor(np.log2(top))
    yield 2.0 ** np.arange(p, p - 4, -1)
    few = np.concatenate([odd[::-1][s::37] * 2.0 ** (p - 15 - k) for k in (0, 1) for s in (0, 11)])
    yield few[few <= top]
    yield top * (1 - np.arange(512) / 4096.0)
    yield [exact] if exact < 1 << 40 else []
    wide = ACC / (t.t_max + 1)                                  # a fourth digit level
    if wide > top:
        yield wide * (1 - np.arange(1024) / 4096.0)


def solve_single(t: Target):
    if t.hi != 127 or t.lo not in (-128, 0):
        return None
    for ms in _multipliers(t):
        got = _single(t, ms, t.lo == 0)
        if got:
            return got
    return None


def solve_double(t: Target):
    if t.hi != 127 or t.lo not in (-128, 0):
        return None
    peak = max(float(abs(g)) for g in t.gains)
    value = sum(float(g) * x for g, x in zip(t.gains, t.x)) + float(t.c)
    den = lcm(t.c.denominator, *[g.denominator for g in t.gains])
    exact = den.bit_length() - 1 if den & (den - 1) == 0 else 99     # 2^exact makes every weight an integer
    first = max(1, int(np.ceil(np.log2(t.t_max / 126.0))))

    def rest_at(log_d, qs, ps):
        """Weights, constant and value of D * (t - sum 2^p q), or None where a partial sum leaves its range."""
        D = 1 << log_d
        W, C = tuple(round(g * D) for g in t.gains), round(t.c * D)
        raw = sum(a * x for a, x in zip(W, t.x)) - sum((D << p) * q for q, p in zip(qs, ps))
        if abs(C) >= 1 << 40 or np.abs(raw).max() >= ACC or np.abs(raw + C).max() >= 1 << 31:
            return None
        return W + tuple(-(D << p) for p in ps), C, raw + C

    def room(qs, ps):
        """log2 of the largest D whose rest fits the accumulator."""
        left = value - sum(q << p for q, p in zip(qs, ps))
        return min(30, int(np.floor(np.log2(ACC / (np.abs(left).max() + float(abs(t.c)) + 1e-3)))))

    def close(coarse, qs, ps):
        """(plan, plan by sign) over the few largest D and the smallest exact one."""
        base, high, signed = sum(q << p for q, p in zip(qs, ps)) + t.zp, room(qs, ps), None
        same = lambda rest: np.array_equal(np.clip(rest + base, t.lo, t.hi), t.want)
        for log_d in dict.fromkeys([high, high - 1, high - 2] + ([exact] if exact < high else [])):
            got = rest_at(log_d, qs, ps) if log_d >= 0 else None
            if got is None:
                continue
            w, c, e = got
            if same(readout(e, 2.0 ** -log_d)):
                return Double(coarse, ps, w, c, log_d, t.zp), None
            if signed is None and log_d >= 25:
                h = readout(e, 2.0 ** (1 - log_d))
                u = e - h * (1 << (log_d - 1))
                if int(np.abs(h).max()) << (log_d - 25) <= 127 and np.abs(u).max() < ACC \
                        and same(readout(512 * h + readout(u, 1.0), 2.0 ** -10)):
                    signed = Double(coarse, ps, w, c, log_d, t.zp, True)
        return None, signed

    def coarse_at(p, cm):
        m = cm / peak
        w, k = tuple(int(round(float(g) * m)) for g in t.gains), int(round(float(t.c) * m))
        if abs(k) >= 1 << 30:
            return None
        one = Single(w, k, float(np.float32(1 / (m * 2.0 ** p))))
        return one, readout(sum(a * x for a, x in zip(w, t.x)) + k, one.scale)
    # Preferably q never saturates; a saturated q is still right when 2^p q alone exceeds the int8 range.
    for p in [*range(first, min(first + 4, 16)), *range(min(first - 1, 15), 1, -1)]:
        signed = None
        for cm in (127, 113, 101, 500, 31000):    # one mesh pass, four passes, two digit levels
            q = coarse_at(p, cm)
            if q is None:
                continue
            plan, by_sign = close((q[0],), (q[1],), (p,))
            if plan:
                return plan
            signed = signed or by_sign
        if signed:
            return signed
    signed = None
    for p in range(first, min(first + 2, 16)):    # a second coarse readout leaves a rest near one unit
        q = coarse_at(p, 127)
        if q is None:
            continue
        for log_d in {min(room((q[1],), (p,)), 23)}:
            got = rest_at(log_d, (q[1],), (p,)) if log_d >= 0 else None
            for p2 in (1, 2, 3) if got else ():
                scale = 2.0 ** -(log_d + p2)
                q2 = readout(got[2], scale)
                plan, by_sign = close((q[0], Single(got[0], got[1], scale)), (q[1], q2), (p, p2))
                if plan:
                    return plan
                signed = signed or by_sign
    return signed


@lru_cache(maxsize=4096)
def solve(gains: tuple, c: Fraction, zero_point: int, lo: int, hi: int):
    """A proven plan, or None.  gains: one or two Fractions, not all zero."""
    t = Target(gains, c, zero_point, lo, hi)
    return solve_single(t) or solve_double(t)
