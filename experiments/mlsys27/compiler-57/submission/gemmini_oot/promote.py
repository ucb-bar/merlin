"""Circuits for binary32 arithmetic of one integer: four byte planes of the result word.

table_circuit(words)     any function of an int8 operand, from its 256 result words; proved by replay on all codes.
chain_circuit(stages)    the i32 conversion followed by exact scalings and rounded additions (linalg/native_float.Chain).

A chain is evaluated on sign and magnitude, the magnitude in base 128 digits (little endian) over 2**-point.  Every
digit and carry is an exact integer function of earlier ones, so each stage equals its rational definition for every
operand:
  read      x = B - 2**31 [x < 0] with 0 <= B < 2**31, and |x| = (2**31 - 1 - B) + 1 for a negative x.
  round24   With 2**k <= a < 2**(k+1) and t = k - 23 >= 1, the RNE binary32 value is 2**t rne(a / 2**t).  Below the
            digit holding bit t - 1 everything enters only as a sticky bit; ties look at the parity of the kept unit.
  add       (-1)**s a + c in two's complement of one more digit than the sum needs, then its magnitude.
  encode    The digits are moved until the leading one is on top, then by 4, 2, 1 bits until it is at least 64.  The
            first 24 bits, rounded with guard and sticky, and the count of the moves are the word.
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil

import numpy as np

from .float_model import pieces
from .planes import Circuit, Plane

DIGITS = 16              # magnitudes up to 112 bits


# ---- any function of one byte ------------------------------------------------------------------------------
def table_circuit(words):
    """(circuit, [plane or byte] * 4, little endian) of the function q -> words[q + 128], or None."""
    words = np.asarray(words, np.int64)
    c, codes = Circuit(), np.arange(-128, 128)
    q, out = c.input(), []
    for i in range(4):
        table = ((words >> 8 * i & 255) ^ 128) - 128
        out.append(int(table[0]) if (table == table[0]).all() else _pieces(c, q, pieces(table)))
    for got, i in zip(c.run(out, [codes]), range(4)):
        if not np.array_equal(np.broadcast_to(got, 256), ((words >> 8 * i & 255) ^ 128) - 128):
            return None
    return c, out


def _pieces(c: Circuit, q: Plane, m):
    """first + sum of rne((w (clip(z, lo, hi) - lo) + b) scale), each clip by saturation of a shifted readout."""
    z, top = q, 127
    if m.even:                                    # z = -|q|
        z, top = c.shift([(q, 1), (c.shift([(q, 1)], relu=True), -2)], known=(-128, 0)), 0
    parts = []
    for p in m.pieces:
        x, off = z, 0
        for at, active in ((127 - p.hi, p.hi < top), (-128 - p.lo, p.lo > -128)):
            if active:
                x, off = c.piece([(x, 1)], at - off, 1.0), at
        parts.append(c.piece([(x, p.w)], p.b - p.w * (off + p.lo), p.scale))
    return c.piece([(x, 1) for x in parts], m.first, 1.0)


# ---- chains over i32 ---------------------------------------------------------------------------------------
class _Digits:
    """Magnitude sum(d[j] 128**j) 2**-point < 2**bits 2**-point with sign flag `sign`."""

    def __init__(self, sign, d, point, bits):
        self.sign, self.point, self.bits = sign, point, bits
        self.d = d[:max(1, ceil(bits / 7))]


def _read(c: Circuit) -> _Digits:
    b = [c.input() for _ in range(4)]             # signed bytes of x, little endian
    n = [c.floor([(x, 1)], by=7) for x in b]      # -[top bit]
    low = [c.shift([(x, 1), (m, -128)], known=(0, 127)) for x, m in zip(b, n)]
    q, r = [0], [low[0]]
    for j in (1, 2, 3):                           # low[j] = q 2**(7-j) + r
        q.append(c.floor([(low[j], 1)], by=7 - j))
        r.append(c.shift([(low[j], 1), (q[j], -(128 >> j))], known=(0, (128 >> j) - 1)))
    d = [low[0]] + [c.shift([(q[j - 1], 1), (n[j - 1], -(1 << j - 1)), (r[j], 1 << j)], known=(0, 127)) for j in (1, 2, 3)]
    sign = c.flag([(n[3], -1)])
    return _Digits(sign, _negate(c, d + [q[3]], sign, [127] * 4 + [7]), 0, 32)


def _negate(c: Circuit, d, s, tops=None):
    """s ? (sum of tops) + 1 - d : d.  The complement of a digit needs no borrow; the unit ripples."""
    return _carry(c, _complement(c, d, s, tops), s)


def _complement(c: Circuit, d, s, tops=None):
    """Digit sums of  s ? top - x : x  for every digit x <= top: x - top s and its negative, rectified."""
    return [[(c.shift([(x, 1), (s, -t)], relu=True), 1), (c.shift([(s, t), (x, -1)], relu=True), 1)]
            for x, t in zip(d, tops or [127] * len(d))]


def _carry(c: Circuit, sums, carry=0):
    """Base 128 digits of digit sums of at most 255 with the carry; what leaves the last digit is dropped."""
    out = []
    for terms in sums:
        terms = terms + [(carry, 1)]
        carry = c.flag(terms, -127)
        out.append(c.shift(terms + [(carry, -128)], known=(0, 127)))
    return out


def _nonzero_above(c: Circuit, d):
    """Flags [some digit above j is nonzero]."""
    out, f = [], 0
    for x in reversed(d):
        out.append(f)
        f = c.flag([(x, 1), (f, 1)])
    return out[::-1]


def _nonzero_below(c: Circuit, d):
    out, f = [], 0
    for x in d:
        out.append(f)
        f = c.flag([(x, 1), (f, 1)])
    return out + [f]


def _round24(c: Circuit, v: _Digits) -> _Digits:
    if v.bits <= 24:
        return v
    d, above, below = v.d, _nonzero_above(c, v.d), _nonzero_below(c, v.d)
    n, last = len(d), v.bits - 24                 # t = 1 .. last
    # reach[t] = [t low bits or more are dropped] = [a >= 2**(t + 23)]
    reach = {t: c.flag([(d[(t + 23) // 7], 1), (above[(t + 23) // 7], 128)], 1 - (1 << (t + 23) % 7)) for t in range(1, last + 1)}
    reach[last + 1] = 0
    here = {t: c.flag([(reach[t], 1), (reach[t + 1], -1)]) for t in range(1, last + 1)}
    sums, up = [], 0
    for j in range(n):
        first = 7 * j + 1                         # for t = 7 j + u, 1 <= u <= 7, the guard bit is in digit j
        kept = c.shift([(d[j], 1), (reach[first], -127)], relu=True) if first <= last else d[j]
        parts, carry = [], 0
        for u in range(1, 8):
            t = 7 * j + u
            if t > last:
                break
            if u < 7:                             # rne(d / 2**u), below the digit only a sticky half
                rounded = c.shift([(d[j], 2), (below[j], 1)], by=u + 1)
                parts.append((c.pick(here[t], rounded), 1 << u - 1))
            else:                                 # one unit of the next digit: above a half, or a tie with it odd
                odd = c.shift([(d[j + 1], 1), (c.floor([(d[j + 1], 1)], by=1), -2)], known=(0, 1)) if j + 1 < n else 0
                carry = c.flag([(d[j], 2), (below[j], 1), (odd, 1), (here[t], 256)], -128 - 256)
        half = c.shift(parts, known=(0, 64)) if parts else 0
        sums.append([(kept, 1), (half, 2), (up, 1)])        # at most one of kept, half is nonzero: <= 128
        up = carry
    out = _carry(c, sums + [[(up, 1)]])
    return _Digits(v.sign, out, v.point, v.bits + 1)


def _scale_up(c: Circuit, v: _Digits, by: int) -> _Digits:
    """The same value over 2**-(point + by)."""
    whole, r = divmod(by, 7)
    d = v.d
    if r:
        hi = [c.floor([(x, 1)], by=7 - r) for x in d]
        lo = [c.shift([(x, 1), (h, -(128 >> r))], known=(0, (128 >> r) - 1)) for x, h in zip(d, hi)]
        d = [c.shift([(l, 1 << r), (h, 1)], known=(0, 127)) for l, h in zip(lo + [0], [0] + hi)]
    return _Digits(v.sign, [0] * whole + d, v.point + by, v.bits + by)


def _add(c: Circuit, v: _Digits, k: Fraction) -> _Digits:
    point = max(v.point, k.denominator.bit_length() - 1)
    v = _scale_up(c, v, point - v.point)
    add = int(k * 2 ** point)
    bits = max(v.bits, abs(add).bit_length()) + 1
    n = bits // 7 + 1                             # one spare bit at least: the top digit's high bit is the sign
    d = v.d + [0] * (n - len(v.d))
    add %= 1 << 7 * n
    total = _carry(c, [t + [(add >> 7 * j & 127, 1)] for j, t in enumerate(_complement(c, d, v.sign))], v.sign)
    sign = c.flag([(total[-1], 1)], -63)
    return _Digits(sign, _negate(c, total, sign), point, bits)


def _encode(c: Circuit, v: _Digits):
    d, n = v.d, len(v.d)
    above, below = _nonzero_above(c, d), _nonzero_below(c, d)
    lead = [c.flag([(x, 1), (f, -127)]) for x, f in zip(d, above)]                 # one-hot; all zero for 0
    # r[m]: digit m below the leading one; five hold the 24 bits, the guard bit and what the bit moves bring in
    r = [c.shift([(c.pick(lead[j], d[j - m]), 1) for j in range(m, n)], known=(0, 127)) for m in range(5)]
    sticky = c.flag([(c.flag([(lead[j], 1), (below[j - 4], 1)], -1), 1) for j in range(5, n)])
    moves = []
    for s in (4, 2, 1):
        f = c.flag([(r[0], -1)], 128 >> s)        # the top s bits are clear
        hi = [c.floor([(x, 1)], by=7 - s) for x in r]
        lo = [c.shift([(x, 1), (h, -(128 >> s))], known=(0, (128 >> s) - 1)) for x, h in zip(r, hi)]
        r = [c.shift([(c.shift([(lo[m], 1 << s), (hi[m + 1] if m < 4 else 0, 1), (f, 127)], -127, relu=True), 1),
                      (c.shift([(r[m], 1), (f, -127)], relu=True), 1)], known=(0, 127)) for m in range(5)]
        moves.append((f, -s))
    rest = c.flag([(r[4], 1), (sticky, 1)])
    tail = c.shift([(r[3], 2), (rest, 1)], by=5)  # the last 3 of 24 bits, rounded: 0 .. 8
    up = c.flag([(tail, 1)], -7)
    tail = c.shift([(tail, 1), (up, -8)], known=(0, 7))
    low = _carry(c, [[(r[2], 1)], [(r[1], 1)]], up)
    up = c.flag([(r[2], 1), (up, 1)], -127)
    up = c.flag([(r[1], 1), (up, 1)], -127)
    over = c.flag([(r[0], 1), (up, 1)], -127)     # rounded to the next power of two
    top = c.shift([(r[0], 1), (up, 1), (over, -64)], -64, relu=True, known=(0, 63))
    # exponent field; the moves of a zero magnitude leave it negative, which the readouts rectify
    e = [(f, 127 + 6 + 7 * j - v.point) for j, f in enumerate(lead)] + moves + [(over, 1)]
    half = c.shift([(x, 2 * k) for x, k in e], -1, 2, relu=True, known=(0, 127))
    odd = c.shift(e + [(half, -2)], relu=True, known=(0, 1))

    def split(x, at):
        """x = 2**(at + 1) high + 2**at bit + low"""
        high = c.floor([(x, 1)], by=at + 1)
        bit = c.flag([(x, 1), (high, -(2 << at))], 1 - (1 << at))
        return high, bit, c.shift([(x, 1), (high, -(2 << at)), (bit, -(1 << at))], known=(0, (1 << at) - 1))
    h2, b2, l2 = split(low[0], 4)
    h1, b1, l1 = split(low[1], 5)
    return [c.shift([(tail, 1), (l2, 8), (b2, -128)], known=(-128, 127)),
            c.shift([(h2, 1), (l1, 4), (b1, -128)], known=(-128, 127)),
            c.shift([(h1, 1), (top, 2), (odd, -128)], known=(-128, 127)),
            c.shift([(half, 1), (v.sign, -128)], known=(-128, 127))]


def chain_circuit(stages):
    """(circuit over the four signed bytes of x, [plane or byte] * 4), or None beyond the digit limit."""
    c = Circuit()
    v = _read(c)
    for i, s in enumerate(stages):
        if s[0] == "mul":
            v = _Digits(_flip(c, v.sign, s[1]), v.d, v.point - s[2], v.bits)
        elif s[0] == "zero":
            v = _Digits(_flip(c, v.sign, s[1]), [0], 0, 1)
        elif s[0] == "+0":                        # only -0 changes
            v = _Digits(c.flag([(v.sign, 1), (_nonzero_below(c, v.d)[-1], 1)], -1), v.d, v.point, v.bits)
        else:
            v = _round24(c, v)
            grown = max(v.bits + max(0, s[1].denominator.bit_length() - 1 - v.point),
                        abs(s[1]).numerator.bit_length() + max(0, v.point)) + 8
            if grown > 7 * DIGITS:
                return None
            v = _add(c, v, s[1])
        if not (v.point <= 126 and v.bits - v.point <= 127):    # a subnormal or infinite intermediate value
            return None
    return c, _encode(c, v)


def _flip(c, s, negative):
    return c.flag([(s, -1)], 1) if negative else s
