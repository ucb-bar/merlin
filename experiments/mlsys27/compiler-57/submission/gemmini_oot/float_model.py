"""The declared numeric model of floating-storage arithmetic, in exact rationals.

software-spec numerical_semantics: floating storage is quantized once at entry to int8 (zero point 0, half-even,
clamped; NaN -> 0, infinities saturate) under the fixed calibration domain [-1, 1], the source expression is
evaluated exactly over the dequantized codes and literals, and the result is quantized once and dequantized to
the destination dtype.  `scale_policy: enclosing_power_of_two` is read as the smallest power of two s with
[-128 s, 127 s] containing the domain; 1/128 misses +1, so s = 1/64.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .program import Decline

DOMAIN = (Fraction(-1), Fraction(1))
# "declared": every tensor, results included, carries the fixed domain's scale.
# "image": a result's scale encloses the image of the domain under the exact map.
OUTPUT_SCALE = "declared"


@dataclass(frozen=True)
class Fmt:
    bits: int
    mant: int            # stored mantissa bits
    bias: int


FMT = {"f32": Fmt(32, 23, 127), "f16": Fmt(16, 10, 15), "bf16": Fmt(16, 7, 127)}


def enclosing_shift(lo: Fraction, hi: Fraction) -> int:
    """Largest F such that scale 2**-F gives a code range [-128, 127] * 2**-F containing [lo, hi]."""
    f = 40
    while f > -120 and not (-128 * Fraction(2) ** -f <= lo and hi <= 127 * Fraction(2) ** -f):
        f -= 1
    return f


ENTRY_SHIFT = enclosing_shift(*DOMAIN)


def rne(x: Fraction) -> int:
    return round(x)      # Fraction.__round__ is exact, ties to even


def sat(v: int) -> int:
    return max(-128, min(127, v))


def decode(word: int, dtype: str):
    """Exact value of a stored word: a Fraction, 'nan', 'inf' or '-inf'."""
    f = FMT[dtype]
    ebits = f.bits - 1 - f.mant
    sign, e, m = word >> (f.bits - 1) & 1, word >> f.mant & ((1 << ebits) - 1), word & ((1 << f.mant) - 1)
    if e == (1 << ebits) - 1:
        return "nan" if m else ("-inf" if sign else "inf")
    v = Fraction(m if e == 0 else m + (1 << f.mant)) * Fraction(2) ** (max(e, 1) - f.bias - f.mant)
    return -v if sign else v


def quantize_word(word: int, dtype: str, shift: int = ENTRY_SHIFT) -> int:
    v = decode(word, dtype)
    if isinstance(v, str):
        return {"nan": 0, "inf": 127, "-inf": -128}[v]
    return sat(rne(v * Fraction(2) ** shift))


def dequantize_word(code: int, dtype: str, shift: int) -> int:
    """Stored bits of code * 2**-shift (exact in every admitted format; code 0 is +0)."""
    f = FMT[dtype]
    if code == 0:
        return 0
    a = abs(code)
    k = a.bit_length() - 1
    return (int(code < 0) << (f.bits - 1)) | ((f.bias + k - shift) << f.mant) | ((a - (1 << k)) << (f.mant - k))


def round_literal(x: float, dtype: str) -> Fraction:
    """The finite value a literal of the source type denotes."""
    if x != x or x in (float("inf"), float("-inf")):
        raise Decline("a nonfinite literal has no rational value", "arith.constant")
    if dtype == "f64":
        return Fraction(x)
    if dtype not in FMT:
        raise Decline(f"literal type {dtype} is not an admitted floating storage", "arith.constant")
    f, v = FMT[dtype], Fraction(x)
    if v == 0:
        return v
    e = 0
    while Fraction(2) ** (e + 1) <= abs(v):
        e += 1
    while Fraction(2) ** e > abs(v):
        e -= 1
    q = Fraction(2) ** (max(e, 1 - f.bias) - f.mant)
    v = rne(v / q) * q
    if abs(v) >= Fraction(2) ** (f.bias + 1):
        raise Decline("a literal overflows its type", "arith.constant")
    return v


# ---- exact expressions: ("x", i) | ("c", Fraction) | (op, a[, b[, c]]) -------------------------------------
_CMP = {1: "eq", 2: "gt", 3: "ge", 4: "lt", 5: "le", 6: "ne", 8: "eq", 9: "gt", 10: "ge", 11: "lt", 12: "le", 13: "ne"}


def evaluate(e, xs):
    op = e[0]
    if op == "x":
        return xs[e[1]]
    if op == "c":
        return e[1]
    if op == "select":
        a, b = evaluate(e[2], xs), evaluate(e[3], xs)
        c = {"eq": a == b, "ne": a != b, "gt": a > b, "ge": a >= b, "lt": a < b, "le": a <= b}[_CMP[e[1]]]
        return evaluate(e[4] if c else e[5], xs)
    a = [evaluate(y, xs) for y in e[1:]]
    if op == "div":
        if a[1] == 0:
            raise Decline("division by a value which can be zero is outside the rational model", "arith.divf")
        return a[0] / a[1]
    return {"add": lambda: a[0] + a[1], "sub": lambda: a[0] - a[1], "mul": lambda: a[0] * a[1], "neg": lambda: -a[0],
            "abs": lambda: abs(a[0]), "max": lambda: max(a), "min": lambda: min(a)}[op]()


def linear(e):
    """({operand: coefficient}, constant) of an exactly linear expression, else None."""
    op = e[0]
    if op == "x":
        return {e[1]: Fraction(1)}, Fraction(0)
    if op == "c":
        return {}, e[1]
    if op == "neg":
        a = linear(e[1])
        return a and ({k: -v for k, v in a[0].items()}, -a[1])
    if op in ("add", "sub", "mul", "div"):
        a, b = linear(e[1]), linear(e[2])
        if a is None or b is None:
            return None
        if op in ("add", "sub"):
            s = 1 if op == "add" else -1
            t = dict(a[0])
            for k, v in b[0].items():
                t[k] = t.get(k, 0) + s * v
            return {k: v for k, v in t.items() if v}, a[1] + s * b[1]
        if op == "mul" and not a[0]:
            a, b = b, a
        if b[0]:
            return None
        if op == "div" and b[1] == 0:
            raise Decline("division by a zero literal is outside the rational model", "arith.divf")
        c = b[1] if op == "mul" else 1 / b[1]
        return {k: v * c for k, v in a[0].items() if v * c}, a[1] * c
    return None


def output_shift(e, n: int) -> int:
    if OUTPUT_SCALE == "declared":
        return ENTRY_SHIFT
    lin = linear(e)
    if lin is None:
        vals = [evaluate(e, [Fraction(q, 1 << ENTRY_SHIFT)] * n) for q in range(-(1 << ENTRY_SHIFT), (1 << ENTRY_SHIFT) + 1)]
        return enclosing_shift(min(vals), max(vals))
    r = sum(abs(c) for c in lin[0].values())
    return enclosing_shift(lin[1] - r, lin[1] + r)


def code_table(e, shift: int) -> list[int]:
    """Output code of every entry code -128..127 of a one-operand expression."""
    return [sat(rne(evaluate(e, [Fraction(q, 1 << ENTRY_SHIFT)]) * Fraction(2) ** shift)) for q in range(-128, 128)]


# ---- device realization ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CodeMap:
    """p = sat(rne(f32(relu?(sum weights_i * q_i + bias + product * q_0 * q_1)) * scale)); relu needs scale > 0."""
    weights: tuple       # small integers, one per operand
    bias: int
    scale: float         # an exact binary32 value
    relu: bool = False
    product: int = 0


@dataclass(frozen=True)
class Piece:
    """rne((w * (z - lo) + b) * scale) on lo <= z <= hi; it is 0 at lo."""
    lo: int
    hi: int
    w: int
    b: int
    scale: float


@dataclass(frozen=True)
class PieceMap:
    """p = first + sum of piece(clip(z, lo, hi)); z is the entry code, or -|code| for an even function."""
    first: int
    pieces: tuple
    even: bool


def readout(acc, scale: float):
    """The store path on int accumulators: one binary32 product, half-even, int8 saturation."""
    with np.errstate(all="ignore"):
        return np.clip(np.rint(np.asarray(acc, np.int64).astype(np.float32) * np.float32(scale)), -128, 127).astype(np.int64)


def apply_codes(m, qs):
    if isinstance(m, PieceMap):
        z = -np.abs(np.asarray(qs[0], np.int64)) if m.even else np.asarray(qs[0], np.int64)
        return np.clip(m.first + sum((readout(c.w * (np.clip(z, c.lo, c.hi) - c.lo) + c.b, c.scale) for c in m.pieces), 0 * z), -128, 127)
    acc = sum(w * np.asarray(q, np.int64) for w, q in zip(m.weights, qs)) + m.bias
    if m.product:
        acc = acc + m.product * np.asarray(qs[0], np.int64) * qs[1]
    return readout(np.maximum(acc, 0) if m.relu else acc, m.scale)


def _near(x: float):
    s = np.float32(x)
    return [float(s), float(np.nextafter(s, np.float32(0))), float(np.nextafter(s, np.float32(np.inf) * np.sign(s)))]


def _fits(coefs, const, shift, n, relu):
    """Candidate one-readout forms of the affine map with these exact coefficients."""
    a = [c * Fraction(2) ** (shift - ENTRY_SHIFT) for c in coefs]
    c = const * Fraction(2) ** shift
    top = max(abs(x) for x in a)
    if top == 0:
        yield CodeMap((0,) * n, max(0, sat(rne(c))) if relu else sat(rne(c)), 1.0)
        return
    sign = -1 if n == 1 and a[0] < 0 and not relu else 1      # one operand: the store may negate
    for w in range(1, 128 if n == 1 else 2048):
        unit = top / w * sign                 # value of one accumulator step
        ws = tuple(rne(x / unit) for x in a)
        b0 = max(-(1 << 20), min(1 << 20, rne(c / unit)))
        for db in (0, 1, -1):
            for sc in _near(float(unit)):
                yield CodeMap(ws, b0 + db, sc, relu)


def _tie_broken(coefs, const, shift):
    """Forms K * (nearby small rational map) + a small integer map with the sign of the remainder.

    Literals such as 0.3 are not the short decimals they stand for: the exact sum then sits just beside a rounding
    tie, on the side the remainder selects."""
    a = [c * Fraction(2) ** (shift - ENTRY_SHIFT) for c in coefs] + [const * Fraction(2) ** shift]
    for limit in (16, 64):
        base = [x.limit_denominator(limit) for x in a]
        den = math.lcm(*(x.denominator for x in base))
        rest = [x - y for x, y in zip(a, base)]
        big = max(abs(x) for x in rest)
        if den > 512 or not big:
            continue
        for fine in (1, 2, 3, 4, 5, 8, 16):
            e = [rne(x / big * fine) for x in rest]
            k = 128 * (abs(e[0]) + abs(e[1])) + abs(e[2]) + 2         # the small map never crosses a base step
            ws = [int(x * den) * k + y for x, y in zip(base, e)]
            if max(map(abs, ws[:2])) < 32768:
                for sc in _near(1 / (den * k)):
                    yield CodeMap(tuple(ws[:2]), ws[2], sc)


def _beside(a, c):
    """The same idea for one operand, a q + c in code units: K * (nearby small rational map) + (+-q + d) or + (+-1)."""
    for limit in (16, 64):
        base = [x.limit_denominator(limit) for x in (a, c)]
        den, da, dc = math.lcm(*(x.denominator for x in base)), a - base[0], c - base[1]
        small = [(1 if da > 0 else -1, rne(dc / abs(da)))] * bool(da) + [(0, 1 if dc > 0 else -1)] * bool(dc)
        for k in (3, 8, 16, 32, 64, 96, 130, 192, 256, 384):
            for e in small:
                w, b = (int(x * den) * k + y for x, y in zip(base, e))
                if abs(w) <= 127 * 16 and abs(b) < 1 << 21:                # one mesh pass over 16 copies of q
                    for sc in _near(1 / (den * k)):
                        yield CodeMap((w,), b, sc)


def _poly(e):
    """{(degree in x0, degree in x1): coefficient} of a polynomial expression in at most two operands, else None."""
    if e[0] == "x":
        return {(int(e[1] == 0), int(e[1] == 1)): Fraction(1)}
    if e[0] == "c":
        return {(0, 0): e[1]}
    if e[0] not in ("neg", "add", "sub", "mul", "div"):
        return None
    ps = [_poly(x) for x in e[1:]]
    if None in ps:
        return None
    if e[0] == "neg":
        return {k: -v for k, v in ps[0].items()}
    if e[0] == "div":
        if set(ps[1]) != {(0, 0)} or not ps[1][0, 0]:
            return None
        return {k: v / ps[1][0, 0] for k, v in ps[0].items()}
    out = dict(ps[0]) if e[0] != "mul" else {}
    if e[0] == "mul":
        for (a, b), v in ps[0].items():
            for (c, d), w in ps[1].items():
                out[a + c, b + d] = out.get((a + c, b + d), 0) + v * w
    else:
        for k, v in ps[1].items():
            out[k] = out.get(k, 0) + (v if e[0] == "add" else -v)
    return {k: v for k, v in out.items() if v}


def _segment(t, lo, limit):
    """Longest piece from index lo of the table t: (last index, Piece without its z offset)."""
    amin, amax, best, hi = -1e9, 1e9, None, lo
    while hi < limit:
        hi += 1
        for i in range(lo, hi):               # |alpha z + beta - t| < 1/2 at every point bounds the slope
            amin, amax = max(amin, (t[hi] - t[i] - 1) / (hi - i)), min(amax, (t[hi] - t[i] + 1) / (hi - i))
        if amin >= amax:
            break
        alpha, z = (amin + amax) / 2, np.arange(hi - lo + 1)
        want = np.array(t[lo:hi + 1]) - t[lo]
        if not want.any():
            best = (hi, None)
            continue
        if not alpha:
            alpha = (amin + 3 * amax) / 4
        found = None
        for al in (alpha, (3 * amin + amax) / 4, (amin + 3 * amax) / 4):
            beta = ((want - al * z).max() - 0.5 + (want - al * z).min() + 0.5) / 2
            for w in (1, 2, 3, 4):
                if al and found is None:
                    b = round(beta * w / al)
                    if abs(b) < 100 and np.array_equal(readout(w * z + b, al / w), want):
                        found = (hi, (w, b, float(np.float32(al / w))))
        if found:
            best = found
    return best


def pieces(table) -> PieceMap:
    """Any map of one entry code as a telescoping sum of clipped one-readout affine pieces."""
    table = [int(v) for v in table]
    even = all(table[128 + q] == table[128 - q] for q in range(1, 128))
    t = table[:129] if even else table        # z = -128 .. 0 or -128 .. 127
    at, out = 0, []
    while at < len(t) - 1:
        s = _segment(t, at, len(t) - 1)
        if s is None:
            jump = t[at + 1] - t[at]          # a step beyond one signed byte: three parts
            out += [Piece(at - 128, at - 127, 1, 0, float(d)) for d in (jump // 3, jump // 3, jump - 2 * (jump // 3))]
            at += 1
            continue
        if s[1] is not None:
            out.append(Piece(at - 128, s[0] - 128, *s[1]))
        at = s[0]
    m = PieceMap(t[0], tuple(out), even)
    if not np.array_equal(apply_codes(m, [np.arange(-128, 128)]), np.array(table)):
        raise Decline("the piecewise form does not reproduce the exact map", "linalg.generic")
    return m


def _pair_table(cs, codes):
    """sat(rne(c0 a + c1 b + c2 a b + c3)) over all code pairs in exact integers, and the pairs nearest a tie."""
    den = math.lcm(*(c.denominator for c in cs))
    a, b = codes[:, None].astype(object), codes[None, :].astype(object)
    ci = [int(c * den) for c in cs]
    v = (a * ci[0] + b * ci[1] + a * b * ci[2] + ci[3]).ravel() * 2 + den
    fl, tie = v // (2 * den), v % (2 * den) == 0
    gap = np.minimum(v % (2 * den), 2 * den - v % (2 * den))
    live = np.abs(v) < 260 * den              # saturated results have no useful ties
    near = np.argsort((np.where(live, gap, 2 * den) / den).astype(np.float64), kind="stable")[:3000]
    return np.clip(np.where(tie & (fl % 2 == 1), fl - 1, fl), -128, 127).astype(np.int64), near


def fit(e, n: int, shift: int):
    """An integer device form of the expression, proven equal to the model on every operand code (pair)."""
    codes = np.arange(-128, 128)
    if n == 1:
        want, qs = np.array(code_table(e, shift)), [codes]
        inner, relu = e, False
        if e[0] == "max" and ("c", Fraction(0)) in e[1:]:
            inner, relu = (e[2] if e[1] == ("c", Fraction(0)) else e[1]), True
        lin = linear(inner)
        a, c = (lin[0].get(0, Fraction(0)), lin[1]) if lin else (None, None)
        forms = _fits([a], c, shift, 1, relu) if lin else ()
        if lin and not relu:
            forms = itertools.chain(forms, _beside(a * Fraction(2) ** (shift - ENTRY_SHIFT), c * Fraction(2) ** shift))
        for m in forms:
            if np.array_equal(apply_codes(m, qs), want):
                return m
        return pieces(want)
    p = _poly(e)
    if p is None or not set(p) <= {(0, 0), (1, 0), (0, 1), (1, 1)}:
        raise Decline(f"floating expression {e} of two live operands is neither affine nor their product"[:600], "linalg.generic")
    x, y, xy, c = (p.get(k, Fraction(0)) for k in ((1, 0), (0, 1), (1, 1), (0, 0)))
    if xy and (x or y):
        raise Decline("a product of live operands with further live terms", "linalg.generic")
    out, inp = Fraction(2) ** shift, Fraction(1, 1 << ENTRY_SHIFT)
    (want, near), qs = _pair_table([x * inp * out, y * inp * out, xy * inp * inp * out, c * out], codes), [np.repeat(codes, 256), np.tile(codes, 256)]
    if xy:
        unit = xy * inp * inp * out
        forms = (CodeMap((0, 0), rne(c * out / unit) + db, sc, False, 1) for db in (0, 1, -1) for sc in _near(float(unit)))
    else:
        forms = itertools.chain(_fits([x, y], c, shift, 2, False), _tie_broken([x, y], c, shift))
    few = [q[near] for q in qs]
    for m in forms:
        if not np.array_equal(apply_codes(m, few), want[near]):
            continue
        if abs(m.bias) < 1 << 21 and np.array_equal(apply_codes(m, qs), want):
            return m
    raise Decline("no single accumulator readout reproduces the exact rational map on every code pair", "linalg.generic")


def prove_narrow(alpha: Fraction, beta: Fraction, lo: int, hi: int):
    """(gain, bias, scale) with sat(rne(f32(gain * m + bias) * scale)) == sat(rne(alpha * m + beta)) for every
    integer lo <= m <= hi, or None.

    Both sides are monotone step functions of m, so agreement on both sides of every source step and at the ends
    of the domain decides equality everywhere."""
    if not alpha:
        return None
    up = alpha > 0
    a, b = (alpha, beta) if up else (-alpha, beta)        # in n = m or -m the source is nondecreasing
    first, last = (lo, hi) if up else (-hi, -lo)
    points, steps = {first, last}, []
    for y in range(-127, 128):                # least n with a n + b past y - 1/2; the tie itself rounds to even
        t = (Fraction(2 * y - 1, 2) - b) / a
        n = math.ceil(t) if y % 2 == 0 else math.floor(t) + 1
        points |= {q for q in (n - 1, n) if first <= q <= last}
        steps += [(y - 0.5, q, side) for q, side in ((n, 1), (n - 1, -1)) if first <= q <= last]
    ns = sorted(points)
    want = np.array([sat(rne(a * n + b)) for n in ns])
    ms = np.array(ns, np.int64) * (1 if up else -1)
    level, at, side = (np.array([x[i] for x in steps] or [0]) for i in range(3))
    sign = 1 if up else -1
    for gain in (*range(1, 17), *range(32, 257, 16)):       # above 16 the store stage accumulates in two rounds
        near = rne(beta * gain / alpha)
        for bias in (near, near + 1, near - 1, near + 2, near - 2):
            acc = ms * gain + bias
            if abs(bias) >= 1 << 30 or np.abs(acc).max() >= 1 << 31:
                continue
            # Each step bounds the multiplier r > 0:  r A >= level at the step, r A <= level just below it.
            A = (at * gain * 1.0 + sign * bias) * side
            c = level * side                  # r A >= c
            with np.errstate(all="ignore"):
                low, high = (c / A)[A > 0], (c / A)[A < 0]
            lower, upper = low.max(initial=0.0), high.min(initial=np.inf)
            tries = _near(sign * float(abs(alpha) / gain))
            if steps and 0 < lower <= upper < np.inf:
                tries += _near(sign * (lower + upper) / 2)
            for scale in tries:
                if np.abs(acc).max() * abs(scale) < 2.0 ** 31 and np.array_equal(readout(acc, scale), want):
                    return gain, bias, scale
    return None


def reference(e, words, dtypes, out_dtype: str, shift: int) -> list[int]:
    """Output words by definition (independent of the device realization); words: one sequence per operand."""
    out = []
    for ws in zip(*words):
        xs = [Fraction(quantize_word(int(w), d), 1 << ENTRY_SHIFT) for w, d in zip(ws, dtypes)]
        out.append(dequantize_word(sat(rne(evaluate(e, xs) * Fraction(2) ** shift)), out_dtype, shift))
    return out
