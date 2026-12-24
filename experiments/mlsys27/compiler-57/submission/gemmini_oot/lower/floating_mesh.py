"""Floating maps of at most 128 f32 elements as a network of saturating mesh passes.

One element is one scratchpad row.  A pass multiplies the rows by an int8 matrix and clamps every lane to [0, 127],
so a layer is a set of ramps; int32 sums are only needed where a value is rounded.  The unit interlocks passes which
depend on each other, so the map needs one DMA round trip (the readout which rounds) instead of one per step.

Notation: b3 .. b0 are the signed storage bytes, x = 2**(e - 7) * (1 + m / 128) in magnitude with e = exponent - 120
and h = e >> 1, both from b3 and b2; the bytes b1, b0 only matter as "not zero".
  Entry.  F = 256 * 64 |x| = 2**e (128 + m) is a sum of ramps r_k = clip(128 (e - k) + m + 1, 0, 127), of weight 2**k:
    the ramps below binade e contribute 127 (2**e - 2), their +1 repairs the missing steps, and `base` + r_0 the
    remaining 254.  Below e = 1 only r_0 decides whether |code| is 1.  s1, s0 add less than one step of m for nonzero low
    bytes, `top` lifts -127.5 to -128, and `nan` cancels the whole sum.  Each sign has its own ramps; code = rne(F / 256).
  Exit.  For a = |p| with a in binade j, t_j = clip(2**(7 - j) (a - 2**j) + 1 + j % 2, 0, 127) and i_j = 127 [a >= 2**j].
    Byte 3 is 60 + i_1 + i_3 + i_5 + i_7 in units of 127 (and the sign), byte 2 a combination of t and i in units of 64;
    the two readouts of one accumulator row write byte 3 first and then the bytes below it.
"""
from __future__ import annotations

import re
import struct

import numpy as np

from ..devir import DIM, GARBAGE, acc, sp
from ..float_model import CodeMap, apply_codes, readout

LIMIT = 128                  # elements; larger maps are faster in the tiles of floating.py
# Scratchpad regions.  A pass reads its operand, its weights and its bias at once: they sit in different banks.
WORDS, SECOND, SUMMANDS, FIRST, HIDDEN, BIAS, OPEN = 0, 1024, 2048, 4096, 5120, 6144, 6176
MIDDLE, CODES, SUMS, RAMPS = 8192, 9216, 12288, 12544

_LOW = {"hp": "127 b1", "hn": "-127 b1", "lp": "127 b0", "ln": "-127 b0", "m": "b2", "y": "-b2 -1", "odd": "-127 b2",
        "zero": "-b2 -127"}
_IN = ({**_LOW, "p": "b3", "p2": "2 b3 -118", "p3": "2 b3 -128", "low": "-b3 +61", "on": "127 b3"},
       {**_LOW, "n": "-b3 -64", "n2": "-2 b3 -120", "low": "-b3 -67", "x": "-b3", "x2": "-2 b3", "on": "-127 b3"})
_STICKY = "+hp +hn +lp +ln"


def _form(text) -> dict:
    """'2 a -b +3' as {name: coefficient}, the constant under ''."""
    out: dict = {}
    for sign, number, name in re.findall(r"([+-]?)(\d*) ?([a-z]\w*|)", text):
        if number or name:
            out[name] = out.get(name, 0) + (-1 if sign == "-" else 1) * int(number or 1)
    return out


def _matrix(lanes, outputs):
    """Weights of one pass: column j is outputs[j], a form over the named lanes.  Lanes of one name share a large weight;
    the constant uses the lanes "one" (1) and "c" (127)."""
    w = np.zeros((DIM, DIM), np.int64)
    for j, text in enumerate(outputs):
        form = _form(text)
        const = form.pop("", 0)
        form["c"] = form.get("c", 0) + round(const / 127)
        form["one"] = form.get("one", 0) + const - 127 * round(const / 127)
        for name, left in form.items():
            for i in (i for i, x in enumerate(lanes) if x == name):
                w[i, j] = max(-128, min(127, left))
                left -= w[i, j]
            assert not left, (text, name)
    return w


def _entry_tables():
    """Per sign: bias row and weights of the first layer, weights of the second, weights of the signed sum F."""
    out = []
    for neg, first in enumerate(_IN):
        lanes = [*first, "one"] + ["c"] * (DIM - 1 - len(first))
        forms = [_form(x) for x in first.values()] + [{"": 1}] + [{"": 127}] * (DIM - 1 - len(first))
        w1 = np.zeros((4, DIM), np.int64)
        for j, f in enumerate(forms):
            for b in range(4):
                w1[b, j] = f.get(f"b{b}", 0)
        bias = np.array([f.get("", 0) for f in forms])
        gate = lambda z: f" +{z} on -{127 * z}" if neg else ""           # the lanes n.. vanish on the other sign too
        line = " +m -y +2 odd" + (" -126 n2 -4 n +16 on" + gate(3) if neg else " +126 p2 +4 p -492")
        zeroth = " -127 low +2 m +odd" + _STICKY + (" -127 n -127 n2 +21 on" + gate(4) if neg else " +127 p +127 p2 -7747")
        nan = " +3 odd -127 zero" + _STICKY + (" -127 x -127 x2 +127" + gate(6) if neg else " +127 p +127 p3 -32385")
        second = [("base", "on"), ("r0", zeroth)] + [(f"r{k}", line + f" -{128 * k - 1 - k % 2}") for k in range(1, 8)]
        second += [("s1", "hp +hn -127 low -126" + gate(1)), ("s0", "lp +ln -127 low -126" + gate(1))]
        second += [("top", " -2 y +odd -127 n -127 n2 +11 on -125" + gate(1))] if neg else [("r7", second[8][1])]
        second += [("nan", nan)] * 3
        total = "base +r0 +s1 +s0" + "".join(f" +{1 << k} r{k}" for k in range(1, 8)) + (" +64 top -320 nan" if neg else " -256 nan")
        total = re.sub("[+-]|^", lambda s: "+" if s[0] == "-" else "-", total) if neg else total
        out.append((bias, w1, _matrix(lanes, [f for _, f in second]), _matrix([n for n, _ in second], [total] * DIM)))
    return out


def _exit_tables(sign, shift):
    """Per sign of p = sign * lane 0 + shift: weights of the ramps, weights of the two high bytes.  Lanes: p, one, c.."""
    out = []
    for side in (1, -1):
        def ramp(slope, at, value):           # slope * (side * p - at) + value
            return f"{side * sign * slope} p +{slope * (side * shift - at) + value}".replace("+-", "-")
        steps = range(8 if side < 0 else 7)
        names = [f"t{j}" for j in range(7)] + [f"i{j}" for j in steps]
        forms = [ramp(min(127, 128 >> j), 1 << j, 1 + j % 2) for j in range(7)] + [ramp(127, 1 << j, 127) for j in steps]
        high = f"{60 if side > 0 else -68} i0" + "".join(f" +i{j}" for j in steps if j % 2)
        low = "-65 i0 -128 i2 -128 i4 -128 i6" + "".join(f" +64 t{j}" for j in range(7)) + " +i7" * (side < 0)
        out.append((_matrix(["p", "one"] + ["c"] * 14, forms), _matrix(names, ["", "", low, high])))
    return out


def _direct(m):
    """(sign, scale, shift) with map(q) = clip(sign * readout(q, scale) + shift) on every code, or None."""
    if len(m.weights) > 1 or m.relu:
        return None
    q = np.arange(-128, 128)
    want, factor = apply_codes(m, [q]), m.weights[0] * m.scale
    near, sign = np.float32(abs(factor)), -1 if factor < 0 else 1        # a load must not negate -128
    middle = max(-255, min(255, round(m.bias * m.scale)))                # 255 already saturates every code
    for scale in (near, np.nextafter(near, np.float32(0)), np.nextafter(near, np.float32(np.inf))):
        for shift in (middle, middle - 1, middle + 1):
            if abs(shift) < 256 and np.array_equal(np.clip(sign * readout(q, scale) + shift, -128, 127), want):
                return sign, float(scale), shift
    return None


def admits(m) -> bool:
    """One readout of a weighted sum; a code fills its row, so a pass can weigh it by up to 127 per lane."""
    return isinstance(m, CodeMap) and not m.product and max(map(abs, m.weights)) <= 127 * DIM and abs(m.bias) < 1 << 30


def emit_map(k, dst, srcs, m: CodeMap, n):
    """dst[i] = word(map(code of srcs[0][i], ..)) for n <= LIMIT f32 words; dst and srcs are addresses."""
    direct = _direct(m)
    sign, scale, shift = direct or (1, 1.0, 0)
    (bias_p, *entry_p), (bias_n, *entry_n) = _entry_tables()
    (ramps_p, bytes_p), (ramps_n, bytes_n) = _exit_tables(sign, shift)
    used = int(max(np.nonzero(ramps_p | ramps_n)[0])) + 1
    gains = [_matrix(["q"] * DIM, [f"{w} q"] * DIM) for w in (*m.weights, 0)[:2]]
    codes = [k.temp(DIM * n, "fl_q") for _ in srcs]
    result = codes[0] if direct else k.temp(DIM * n, "fl_p")
    blocks = [(r, min(DIM, n - r)) for r in range(0, n, DIM)]

    def table(row, *pair, id=2):
        data = np.hstack(pair).astype(np.int8).tobytes()
        k.mvin(k.const(data).at(), sp(row), 2 * DIM, len(data) // (2 * DIM) if id == 2 else min(n, DIM), id=id)

    def move(buffer, row, lanes=4):
        for r, count in blocks:
            k.mvin(buffer + lanes * r, sp(row + r), lanes, count, id=0)

    def store(row, buffer, lanes, stride, **readout):
        k.config_st(stride, **readout)
        for r, count in blocks:
            k.mvout(buffer + stride * r, acc(row + r), lanes, count)

    def apply(a, lanes, w, height, c, width=DIM, bias=None):
        """Rows at c <- clip(rows at a * weights + bias); accumulator rows take the exact sum."""
        for r, count in blocks:
            k.preload(GARBAGE if r else sp(w), c + r, width, height, width, count)
            k.compute(sp(a + r), lanes, count, GARBAGE if bias is None else sp(bias), DIM, count, reuse=r > 0)

    k.config_ld(0, id=1)
    table(BIAS, bias_p, bias_n, id=1)                   # one row, repeated by the zero stride
    k.config_ld(4, id=0)
    move(srcs[0], WORDS)
    k.config_ld(2 * DIM, id=2)
    k.config_ex(act=1)
    table(OPEN, entry_p[0], entry_n[0])
    table(MIDDLE, entry_p[1], entry_n[1])
    table(SUMS, entry_p[2], entry_n[2])
    for at in range(len(srcs)):
        if at:
            move(srcs[at], WORDS)
        for s in range(2):
            apply(WORDS, 4, OPEN + DIM * s, 4, sp(FIRST + LIMIT * s), bias=BIAS + DIM * s)
        for s in range(2):
            apply(FIRST + LIMIT * s, DIM, MIDDLE + DIM * s, DIM, sp(SECOND + LIMIT * s))
        for s in range(2):
            apply(SECOND + LIMIT * s, DIM, SUMS + DIM * s, DIM, acc(LIMIT * at, s > 0), DIM)
        store(LIMIT * at, codes[at].at(), DIM, DIM, scale=1 / 256)
    table(RAMPS, ramps_p[:used], ramps_n[:used])        # the later tables arrive while the entry computes
    table(SUMS + 2 * DIM, bytes_p, bytes_n)
    if not direct:
        table(SUMS + 4 * DIM, *gains)
    constants = k.const(bytes([0, 1] + [127] * 14))
    for r, count in blocks:
        k.mvin(constants.at(), sp(CODES + r), DIM, count, id=1)
    k.fence()
    if not direct:
        k.config_ld(DIM, id=0)
        seed = k.const(struct.pack("<i", m.bias) * DIM)
        for r, count in blocks:
            k.mvin(seed.at(), acc(2 * LIMIT + r), DIM, count, id=1)
        for at, src in enumerate(codes):
            move(src.at(), SUMMANDS + LIMIT * at, DIM)
            apply(SUMMANDS + LIMIT * at, DIM, SUMS + DIM * (4 + at), DIM, acc(2 * LIMIT, True), DIM)
        store(2 * LIMIT, result.at(), DIM, DIM, act=int(m.relu), scale=m.scale)
        k.fence()
    k.config_ld(DIM, scale=scale, id=2)
    for r, count in blocks:                             # lane 0 only: the constant lanes stay
        k.mvin(result.at(DIM * r), sp(CODES + r), 1, count, id=2)
    for s in range(2):
        apply(CODES, used, RAMPS + DIM * s, used, sp(HIDDEN + LIMIT * s))
    for s in range(2):
        apply(HIDDEN + LIMIT * s, DIM, SUMS + DIM * (2 + s), DIM, acc(3 * LIMIT, s > 0), 4)
    store(3 * LIMIT, dst, 4, 4, scale=1 / 127)
    store(3 * LIMIT, dst, 3, 4, scale=1 / 64)
    k.config_ex()
