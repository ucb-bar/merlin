"""Circuits over int8 planes: the one arithmetic step of the DMA path, composed.

A node adds scaled int8 planes and a literal in int32 accumulators and reads the sum out once:

    stored = sat8(rne(f32(relu?(bias + sum(sat8(rne(stored_i * load_i))))) * scale))

`Circuit` builds nodes over *logical* values and discharges, per node, that the device computes the stated integer
function: every load is replayed on every code its plane can hold, the accumulator stays below 2**24 (so its binary32
conversion is exact), scales of rounding nodes are powers of two (so the product is exact), and the result fits its
byte.  Three node forms exist: a rounded shift, a flag [sum >= 1], and a table piece whose caller proves it on all codes.

Flags are stored as 0 or 127, so that one load gives any multiple up to 127 of the bit.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Plane:
    """lo <= logical value <= hi; the stored byte is amp * value."""
    id: int
    lo: int
    hi: int
    amp: int = 1


@dataclass(frozen=True)
class Node:
    out: Plane
    loads: tuple          # ((Plane, multiple of its logical value), ...), each one DMA load
    bias: int
    scale: float
    relu: bool


@lru_cache(None)
def load_exact(lo, hi, amp, k) -> bool:
    """One load with scale k / amp turns every stored code of the plane into k * value."""
    v = np.arange(lo, hi + 1)
    if min(k * lo, k * hi) < -128 or max(k * lo, k * hi) > 127 or (k < 0 and amp * lo == -128):
        return False
    with np.errstate(all="ignore"):
        got = np.rint((amp * v).astype(np.float32) * np.float32(k / amp))
    return np.array_equal(got, k * v)


def readout(acc, scale, relu):
    """The store path: int32 -> binary32, relu, one binary32 product, half-even, saturation."""
    a = np.asarray(acc, np.int64).astype(np.float32)
    a = np.maximum(a, 0) if relu else a
    return np.clip(np.rint(a * np.float32(scale)), -128, 127).astype(np.int64)


class Circuit:
    def __init__(self):
        self.inputs: list = []
        self.nodes: list = []
        self._memo: dict = {}

    def input(self, lo=-128, hi=127, amp=1) -> Plane:
        p = Plane(len(self.inputs) + len(self.nodes), lo, hi, amp)
        self.inputs.append(p)
        return p

    # ---- nodes ----------------------------------------------------------------------------------
    @staticmethod
    def _sum(terms, bias):
        """Merged terms ((plane, coefficient), ...) with python integers folded into the bias."""
        t: dict = {}
        for x, k in terms:
            if isinstance(x, int):
                bias += x * k
            else:
                t[x] = t.get(x, 0) + k
        return tuple(sorted(((x, k) for x, k in t.items() if k), key=lambda p: p[0].id)), bias

    def _node(self, terms, bias, scale, relu, lo, hi, amp):
        key = terms, bias, scale, relu, lo, hi, amp
        if key not in self._memo:
            loads = []
            for x, k in terms:
                step = max((c for c in range(1, min(abs(k), 127) + 1) if load_exact(x.lo, x.hi, x.amp, c if k > 0 else -c)))
                while k:
                    c = min(abs(k), step) * (1 if k > 0 else -1)
                    if not load_exact(x.lo, x.hi, x.amp, c):
                        raise ValueError("inexact load")
                    loads.append((x, c))
                    k -= c
            out = Plane(len(self.inputs) + len(self.nodes), lo, hi, amp)
            self.nodes.append(Node(out, tuple(loads), bias, scale, relu))
            self._memo[key] = out
        return self._memo[key]

    @staticmethod
    def _range(terms, bias):
        lo = bias + sum(min(k * x.lo, k * x.hi) for x, k in terms)
        hi = bias + sum(max(k * x.lo, k * x.hi) for x, k in terms)
        if max(-lo, hi) >= 1 << 24:
            raise ValueError("accumulator beyond the exact binary32 integers")
        return lo, hi

    def shift(self, terms, bias=0, by=0, relu=False, known=None):
        """rne((bias + sum) / 2**by), first rectified if `relu`.  known = (lo, hi): bounds the caller has proved,
        tighter than what independent terms allow."""
        terms, bias = self._sum(terms, bias)
        lo, hi = self._range(terms, bias)
        lo, hi = (round_half_even(max(v, 0) if relu else v, by) for v in (lo, hi))
        if known:
            lo, hi = max(lo, known[0]), min(hi, known[1])
        if lo == hi:
            return lo
        if not -128 <= lo <= hi <= 127:
            raise ValueError(f"readout [{lo}, {hi}] leaves the byte")
        if len(terms) == 1 and terms[0][1] == 1 and not bias and not by and terms[0][0].amp == 1 and (terms[0][0].lo >= 0 or not relu):
            return terms[0][0]
        return self._node(terms, bias, 2.0 ** -by, relu, lo, hi, 1)

    def floor(self, terms, bias=0, by=0, known=None):
        """floor(v / 2**by): (2 v + 1) / 2**(by + 1) - 1/2 is never a tie and rounds to it."""
        return self.shift([(x, 2 * k) for x, k in terms], 2 * bias + 1 - (1 << by), by + 1, known=known)

    def flag(self, terms, bias=0):
        """[bias + sum >= 1]"""
        terms, bias = self._sum(terms, bias)
        lo, hi = self._range(terms, bias)
        if lo >= 1 or hi <= 0:
            return int(lo >= 1)
        if len(terms) == 1 and terms[0][0].amp == 127 and terms[0][1] == 1 and not bias:
            return terms[0][0]
        return self._node(terms, bias, 127.0, True, 0, 1, 127)

    def piece(self, terms, bias, scale):
        """sat8(rne((bias + sum) * scale)) for any scale; the caller proves the assembled function on all codes."""
        terms, bias = self._sum(terms, bias)
        self._range(terms, bias)
        return self._node(terms, bias, scale, False, -128, 127, 1) if terms else int(readout(bias, scale, False))

    def pick(self, f, x):
        """f ? x : 0 for 0 <= x <= 127."""
        return self.shift([(x, 1), (f, 127)], -127, relu=True)

    # ---- use ------------------------------------------------------------------------------------
    def live(self, outputs) -> list:
        """Nodes the outputs need, in order."""
        need, keep = {x.id for x in outputs if isinstance(x, Plane)}, []
        for n in reversed(self.nodes):
            if n.out.id in need:
                keep.append(n)
                need |= {x.id for x, _ in n.loads}
        return keep[::-1]

    def run(self, outputs, values) -> list:
        """Stored bytes of the outputs, through the arithmetic of the device; values: one array per input."""
        env = {p.id: np.asarray(v, np.int64) for p, v in zip(self.inputs, values, strict=True)}
        with np.errstate(all="ignore"):
            for n in self.live(outputs):
                acc = n.bias
                for x, k in n.loads:
                    acc = acc + np.clip(np.rint(env[x.id].astype(np.float32) * np.float32(k / x.amp)), -128, 127).astype(np.int64)
                env[n.out.id] = readout(acc, n.scale, n.relu)
        return [np.int64(x) if isinstance(x, int) else env[x.id] for x in outputs]


def round_half_even(v: int, by: int) -> int:
    q, r = v >> by, v - (v >> by << by)
    return q + (2 * r > 1 << by or (2 * r == 1 << by and q & 1))
