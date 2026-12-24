"""Circuits for binary32 arithmetic of one integer: the result word as four bytes, little endian, each a plane or an int.

table(c, words)          any function of an int8 operand, from its 256 result words; proved by replay on all codes.
chain(c, v)              a x + b in i32, its conversion, exact scalings and sums, and roundings (native_float.Chain).
by_position(c, arms)     one of several words, chosen for each element by literal flags.

The inputs of the circuit c are the signed bytes of the operand, little endian.

A chain is evaluated on sign and magnitude, the magnitude in base 128 digits (little endian) over 2**-point.  Every
digit and carry is an exact integer function of earlier ones, so each stage equals its rational definition for every
operand.  An infinity is a flag; the digits beside it mean nothing.
  read      x = B - 2**31 [x < 0] with 0 <= B < 2**31, so a x + b is taken on the digits of x mod 2**32.
  round     With 2**k <= a < 2**(k+1), t = max(k - 23, point - 149) low bits are dropped: 2**t rne(a / 2**t), which is
            the RNE binary32 value, subnormal or not.  Below the digit holding bit t - 1 everything enters only as a
            sticky bit; ties look at the parity of the kept unit.  From 2**128 on the value is infinite.
  times     sum(bit_i(a) (K 2**i)), the literals K 2**i in digits -63 .. 64, so that carries stay small.
  over      See _over: a product with a rounded-up reciprocal which every later rounding takes for the quotient.
  add       (-1)**s a + c in two's complement of one more digit than the sum needs, then its magnitude.
  encode    The digits are moved until the leading one is on top, then by 4, 2, 1 bits until it is at least 64.  The
            first 24 bits, rounded with guard and sticky, and the count of the moves are the word.  A magnitude below
            2**-126 gets 2**-126 added first and one taken from its exponent field: both are the subnormal's word.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .float_model import pieces
from .planes import Circuit, Plane, round_half_even


# ---- any function of one byte ------------------------------------------------------------------------------
def table(c: Circuit, words):
    """The function q -> words[q + 128], or None."""
    words, codes = np.asarray(words, np.int64), np.arange(-128, 128)
    (q,), out = c.inputs, []
    for i in range(4):
        table = ((words >> 8 * i & 255) ^ 128) - 128
        out.append(int(table[0]) if (table == table[0]).all() else _pieces(c, q, pieces(table)))
    for got, i in zip(c.run(out, [codes]), range(4)):
        if not np.array_equal(np.broadcast_to(got, 256), ((words >> 8 * i & 255) ^ 128) - 128):
            return None
    return out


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
    """Magnitude sum(d[j] 128**j) 2**-point with sign flag `sign`, or infinite if `inf`.  The sum is 0 or low .. top.
    `short`: it is a power of two times less than 2**24."""

    def __init__(self, sign, d, point, top, low=1, inf=0, short=False):
        self.sign, self.point, self.top, self.low, self.inf = sign, point, top, low, inf
        self.bits = top.bit_length()
        self.short = short or self.bits <= 24
        self.d = (d + [0] * (-(-self.bits // 7) - len(d)))[:max(1, -(-self.bits // 7))]


def _read(c: Circuit, source) -> _Digits:
    b = c.inputs
    n = [c.floor([(x, 1)], by=7) for x in b]      # -[top bit]
    low = [c.shift([(x, 1), (m, -128)], known=(0, 127)) for x, m in zip(b, n)]
    q, r = [0], [low[0]]
    for j in (1, 2, 3):                           # low[j] = q 2**(7-j) + r
        q.append(c.floor([(low[j], 1)], by=7 - j))
        r.append(c.shift([(low[j], 1), (q[j], -(128 >> j))], known=(0, (128 >> j) - 1)))
    d = [low[0]] + [c.shift([(q[j - 1], 1), (n[j - 1], -(1 << j - 1)), (r[j], 1 << j)], known=(0, 127)) for j in (1, 2, 3)]
    sign, high = c.flag([(n[3], -1)]), q[3]       # x mod 2**32 = d + 2**28 (high + 8 sign)
    if (source.a, source.b) != (1, 0):
        d = _product(c, d + [c.shift([(high, 1), (sign, 8)])], source.a, 5, source.b % 2**32)
        sign = c.flag([(c.shift([(d[4], 1), (c.floor([(d[4], 1)], by=4), -16)], known=(0, 15)), 1)], -7)
        high = c.shift([(d[4], 1), (c.floor([(d[4], 1)], by=3), -8)], known=(0, 7))
    return _Digits(sign, _negate(c, d[:4] + [high], sign, [127] * 4 + [7]), 0, 1 << 31)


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


def _product(c: Circuit, d, k: int, n, plus=0):
    """The first n digits of k sum(d[i] 128**i) + plus."""
    columns = [[(plus >> 7 * j & 127, 1)] for j in range(n)]
    for i, x in enumerate(d):
        bits = []
        for b in range(6, -1, -1):
            bits.append((c.flag([(x, 1)] + [(f, -m) for f, m in bits], 1 - (1 << b)), 1 << b))
        for f, m in bits:
            rest, j = k * m, i
            while rest and j < n:
                digit = (rest + 63) % 128 - 63
                columns[j].append((f, digit))
                rest, j = (rest - digit) >> 7, j + 1
    out, carry = [], 0
    for terms in columns:
        terms = terms + [(carry, 1)]
        carry = c.floor(terms, by=7)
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


def _any(c: Circuit, d, above, bit):
    """[sum(d[j] 128**j) >= 2**bit]"""
    return c.flag([(d[bit // 7], 1), (above[bit // 7], 128)], 1 - (1 << bit % 7)) if bit < 7 * len(d) else 0


def _round(c: Circuit, v: _Digits) -> _Digits:
    least = max(v.point - 149, 0)                 # bits below the least subnormal
    if v.short and not least and v.bits - v.point <= 128:
        return v
    if least > v.bits:                            # below half of it
        return _Digits(v.sign, [0], 0, 0, inf=v.inf)
    least = max(least, v.low.bit_length() - 24)
    last = max(v.bits - 24, least)                # t = least .. last bits are dropped
    d = v.d + [0]
    above, below, n = _nonzero_above(c, d), _nonzero_below(c, d), len(d)
    # reach[t] = [t bits or more are dropped]
    reach = {t: 1 if t <= least else _any(c, d, above, t + 23) for t in range(1, last + 1)}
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
    d, point = _carry(c, sums), v.point
    drop = max(v.bits - 24, least)
    top = round_half_even(v.top, drop) << drop
    inf, bound = v.inf, max(128 + point, 0)
    if top >> bound:
        inf = c.flag([(inf, 1), (_any(c, d, _nonzero_above(c, d), bound), 1)])
        top = (1 << bound) - 1
    low = max(round_half_even(v.low, least), 1) << least
    zero = least // 7                             # these digits are clear
    return _Digits(v.sign, d[zero:], point - 7 * zero, top >> 7 * zero, low >> 7 * zero, inf, True)


def _times(c: Circuit, v: _Digits, f: Fraction) -> _Digits:
    k = f.numerator
    e = (k & -k).bit_length() - 1
    point, k = v.point + f.denominator.bit_length() - 1 - e, k >> e
    if k == 1:
        return _Digits(v.sign, v.d, point, v.top, v.low, v.inf, v.short)
    top = v.top * k
    return _Digits(v.sign, _product(c, v.d, k, -(-top.bit_length() // 7)), point, top, v.low * k, v.inf)


def _over(c: Circuit, v: _Digits, f: Fraction) -> _Digits:
    """A value which every rounding takes for the quotient q = a / f of a binary32 value a = M 2**i.

    With f = C 2**e, C < 2**24, and K = ceil(2**s / C), s >= 74, the product p = a K 2**-(s + e) has
    q <= p < q (1 + 2**-50).  Every binary32 value and every midpoint of two is h = N 2**k with N < 2**25, k >= -150.
      Were q < h <= p: h / q = N C 2**z / M is a ratio of integers above 1 whose denominator is below 2**49, so
    h / q >= 1 + 2**-49.  Hence p lies on the same side of every h as q, unless q is some h itself.
      q = h, a midpoint: N C 2**z = M < 2**24 leaves an odd N below 2**24, which only subnormal midpoints have.  There
    p - q < 2**-126 2**-50, so cutting p below 2**-176 gives q.
      h < q: q - h >= 2**k / C or 2**k / 2**24, so at least 2**-174, and the cut keeps p above h."""
    e = f.numerator.bit_length() - 24 - (f.denominator.bit_length() - 1)
    C = int(f / Fraction(2) ** e)
    s = 74 + (176 - v.point - 74 - e) % 7         # the cut falls between two digits
    k, point = -(-(1 << s) // C), v.point + s + e
    top, cut = v.top * k, max(point - 176, 0) // 7
    d = _product(c, v.d, k, -(-top.bit_length() // 7))[cut:]
    return _Digits(v.sign, d, point - 7 * cut, top >> 7 * cut, max(v.low * k >> 7 * cut, 1), v.inf)


def _scale_up(c: Circuit, v: _Digits, by: int) -> _Digits:
    """The same value over 2**-(point + by)."""
    whole, r = divmod(by, 7)
    d = v.d
    if r:
        hi = [c.floor([(x, 1)], by=7 - r) for x in d]
        lo = [c.shift([(x, 1), (h, -(128 >> r))], known=(0, (128 >> r) - 1)) for x, h in zip(d, hi)]
        d = [c.shift([(l, 1 << r), (h, 1)], known=(0, 127)) for l, h in zip(lo + [0], [0] + hi)]
    return _Digits(v.sign, [0] * whole + d, v.point + by, v.top << by, v.low << by, v.inf, v.short)


def _add(c: Circuit, v: _Digits, k: Fraction) -> _Digits:
    point = max(v.point, k.denominator.bit_length() - 1)
    v = _scale_up(c, v, point - v.point)
    add = int(k * 2 ** point)
    top = v.top + abs(add)
    n = top.bit_length() // 7 + 1                 # one spare bit at least: the top digit's high bit is the sign
    d = v.d + [0] * (n - len(v.d))
    add %= 1 << 7 * n
    total = _carry(c, [t + [(add >> 7 * j & 127, 1)] for j, t in enumerate(_complement(c, d, v.sign))], v.sign)
    sign = c.flag([(total[-1], 1)], -63)
    d = _negate(c, total, sign)
    if v.inf:                                     # it keeps its own sign
        sign = c.flag([(c.flag([(v.sign, 1), (v.inf, 1)], -1), 1), (c.flag([(sign, 1), (v.inf, -1)]), 1)])
    return _Digits(sign, d, point, top, inf=v.inf)


def _encode(c: Circuit, v: _Digits):
    d, e, least = v.d, [], v.low
    if v.point > 126:
        bit = v.point - 126
        d = d + [0] * (bit // 7 + 1 - len(d))
        small = c.flag([(_any(c, d, _nonzero_above(c, d), bit), -1)], 1)
        d[bit // 7] = c.shift([(d[bit // 7], 1), (small, 1 << bit % 7)], known=(0, 127))
        e, least = [(small, -1)], 1 << bit
    n = len(d)
    above, below = _nonzero_above(c, d), _nonzero_below(c, d)
    # lead: one-hot, all zero for 0
    lead = [0 if least >> 7 * j + 7 else c.flag([(x, 1), (f, -127)]) for j, (x, f) in enumerate(zip(d, above))]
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
    low.append(top)
    # exponent field; the moves of a zero magnitude leave it negative, which the readouts rectify
    e += [(f, 127 + 6 + 7 * j - v.point) for j, f in enumerate(lead)] + moves + [(over, 1)]
    if v.inf or 7 * n - v.point > 128:            # 255 and no fraction
        inf = c.flag([(v.inf, 1), (c.flag(e, -254), 1)])
        e.append((inf, 1024))
        tail, *low = (c.shift([(x, 1), (inf, -127)], relu=True) for x in (tail, *low))
    half = c.shift([(x, 2 * k) for x, k in e], -1, 2, relu=True, known=(0, 127))
    odd = c.flag(e + [(half, -2)])

    def split(x, at):
        """x = 2**(at + 1) high + 2**at bit + low"""
        high = c.floor([(x, 1)], by=at + 1)
        bit = c.flag([(x, 1), (high, -(2 << at))], 1 - (1 << at))
        return high, bit, c.shift([(x, 1), (high, -(2 << at)), (bit, -(1 << at))], known=(0, (1 << at) - 1))
    h2, b2, l2 = split(low[0], 4)
    h1, b1, l1 = split(low[1], 5)
    return [c.shift([(tail, 1), (l2, 8), (b2, -128)], known=(-128, 127)),
            c.shift([(h2, 1), (l1, 4), (b1, -128)], known=(-128, 127)),
            c.shift([(h1, 1), (low[2], 2), (odd, -128)], known=(-128, 127)),
            c.shift([(half, 1), (v.sign, -128)], known=(-128, 127))]


def _commutes(v: _Digits, s) -> bool:
    """Stage s and a pending rounding of v may change places: a sign or exponent changes, within the normal range."""
    f = Fraction(s[2] if s[0] == "mul" else 1) / Fraction(2) ** v.point
    power = f.numerator & (f.numerator - 1) == 0 and s[0] in ("mul", "+0")
    return s[0] == "zero" or power and v.top * f < 2**126 and v.low * f * 2**126 >= 1


def chain(c: Circuit, value):
    v, pending = _read(c, value.source), False
    for s in value.stages:
        if s[0] == "round":
            pending = True
            continue
        if pending and not _commutes(v, s):
            v, pending = _round(c, v), False
        if s[0] == "add":
            v = _add(c, v, s[1])
        elif s[0] == "+0":                        # only -0 changes
            some = c.flag([(_nonzero_below(c, v.d)[-1], 1), (v.inf, 1)])
            v.sign = c.flag([(v.sign, 1), (some, 1)], -1)
        else:
            v = _Digits(v.sign, [0], 0, 0) if s[0] == "zero" else (_times if s[0] == "mul" else _over)(c, v, s[2])
            v.sign = c.flag([(v.sign, -1)], 1) if s[1] else v.sign
    return _encode(c, v)                          # which rounds


# ---- a choice by position ----------------------------------------------------------------------------------
def by_position(c: Circuit, arms):
    """(flags, bytes): the bytes of the arm whose flag is set.  Exactly one flag of an element is."""
    flags, out = [c.input(0, 1, 127) for _ in arms], []
    for xs in zip(*arms):
        terms = []
        for f, x in zip(flags, xs):
            top = c.flag([(x, 1), (f, 128)], -127)                                 # [x >= 0] of the chosen arm
            low = c.shift([(x, 1), (top, -128), (f, 255)], -127, relu=True, known=(0, 127))         # its x mod 128
            terms += [(low, 1), (f, -128), (top, 128)]
        out.append(xs[0] if len(set(xs)) == 1 else c.shift(terms, known=(-128, 127)))
    return flags, out
