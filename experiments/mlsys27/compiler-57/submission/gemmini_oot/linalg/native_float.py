"""Native binary32 arithmetic of one integer element, evaluated over the whole operand domain.

A scalar body whose only live leaf is one integer operand is a function of that integer.  Values are
  Known(type, data)   int64 array: signed integers, or binary32 words for f32.  `vague` marks NaNs made by arithmetic,
                      whose sign and payload IEEE 754 and LLVM leave open.
  Chain(stages)       a finite binary32 value: the RNE conversion of a live i32, then rounding stages in order
                      ("mul", negative, e)   times +-2**e, exact        ("zero", negative)  times +-0
                      ("add", c)             plus a nonzero dyadic c, one RNE rounding   ("+0",)  plus +0.0
  LiveInt             the live i32 itself
  POSITION            depends on the element's index
  UNUSABLE            outside the model; harmless in an arm which is never selected
An int8 operand is Known over its 256 codes, so every operation below is evaluated exhaustively for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import scalar as S

POSITION, UNUSABLE = "position", "unusable"
QNAN = 0x7FC00000
MAX_EXPONENT = 64          # total |e| of a chain, and log2 of an addend or its denominator; promote.py checks the range


@dataclass(frozen=True)
class LiveInt:
    pass


@dataclass(frozen=True)
class Chain:
    stages: tuple = ()


class Known:
    def __init__(self, type_, data, vague=False):
        self.type, self.data = type_, np.asarray(data, np.int64)
        self.vague = np.broadcast_to(np.asarray(vague, bool), self.data.shape)

    def same(self, o) -> bool:
        a, b = np.broadcast_arrays(self.data, o.data)
        return self.type == o.type and np.array_equal(a, b) and not self.vague.any() and not o.vague.any()


def floats(v: Known) -> np.ndarray:
    return v.data.astype(np.uint32).view(np.float32) if v.data.ndim else np.uint32(v.data).view(np.float32)


def words(x) -> np.ndarray:
    return np.asarray(x, np.float32).view(np.uint32).astype(np.int64)


def round_f32(v: Fraction) -> int:
    """Word of the RNE binary32 value of a nonzero rational."""
    a, sign = abs(v), int(v < 0) << 31
    e = a.numerator.bit_length() - a.denominator.bit_length()
    e -= a < Fraction(2) ** e
    q = max(e, -126) - 23
    m = round(a / Fraction(2) ** q)               # Fraction rounds exactly, ties to even
    w = m if q == -149 else ((q + 149) << 23) + m           # a carry moves into the exponent by itself
    return sign | min(w, 0x7F800000)


def value(word: int) -> Fraction:
    """Exact value of a finite binary32 word."""
    e, m = word >> 23 & 255, word & 0x7FFFFF
    v = Fraction(m | (1 << 23 if e else 0)) * Fraction(2) ** (max(e, 1) - 150)
    return -v if word >> 31 & 1 else v


def finite(word: int) -> bool:
    return word >> 23 & 255 != 255


def _fma(a: int, b: int, c: int) -> int:
    """a * b + c with one rounding, on words; -1 for a NaN."""
    if finite(a) and finite(b) and finite(c):
        exact = value(a) * value(b) + value(c)
        if exact:
            return round_f32(exact)
        product = (a ^ b) & 1 << 31
        return 1 << 31 if product and c == 1 << 31 else 0          # -0 only as -0 + -0; exact cancellation is +0
    with np.errstate(all="ignore"):               # some operand is infinite or NaN: no rounding is involved
        x, y, z = (np.float64(np.uint32(w).view(np.float32)) for w in (a, b, c))
        r = x * y + z if not (finite(a) and finite(b)) else z
    return -1 if np.isnan(r) else int(words(np.float32(r)))


def _known_float(op, args) -> Known:
    if op == "math.fma":
        d = np.broadcast_arrays(*(a.data for a in args))
        r = np.array([_fma(int(a), int(b), int(c)) for a, b, c in zip(*(x.ravel() for x in d))], np.int64).reshape(d[0].shape)
        return Known("f32", np.where(r < 0, QNAN, r), r < 0)
    if op == "arith.negf":
        return Known("f32", args[0].data ^ 1 << 31, args[0].vague)
    if op == "math.absf":
        return Known("f32", args[0].data & ~(1 << 31), args[0].vague)
    a, b = floats(args[0]), floats(args[1])
    with np.errstate(all="ignore"):
        r = {"arith.addf": np.add, "arith.subf": np.subtract, "arith.mulf": np.multiply, "arith.divf": np.divide}[op](a, b)
    return Known("f32", words(r), np.isnan(r))


_FLOAT_OPS = {"arith.addf": 2, "arith.subf": 2, "arith.mulf": 2, "arith.divf": 2, "math.fma": 3, "arith.negf": 1, "math.absf": 1}


def _compare(p: int, a: Known, b: Known) -> Known:
    """arith.cmpf: bit 0 of the predicate accepts equal, bit 1 greater, bit 2 less, bit 3 unordered."""
    x, y = floats(a), floats(b)
    r = (p & 1 != 0) & (x == y) | (p & 2 != 0) & (x > y) | (p & 4 != 0) & (x < y) | (p & 8 != 0) & (np.isnan(x) | np.isnan(y))
    return Known("i1", np.asarray(r).astype(np.int64))


def _literal(v):
    """Word of a finite scalar literal, else None."""
    ok = isinstance(v, Known) and v.type == "f32" and v.data.ndim == 0 and not v.vague.any() and finite(int(v.data))
    return int(v.data) if ok else None


def _negated(word):
    return None if word is None else word ^ 1 << 31


def _add(x, word):
    if not isinstance(x, Chain) or word is None:
        return UNUSABLE
    if word == 1 << 31:                           # x + -0 is x for every finite x, zeros included
        return x
    return _offset(x, value(word))


def _offset(x: Chain, c: Fraction):
    if not c:
        return Chain(x.stages + (("+0",),))
    if abs(c) >= Fraction(2) ** MAX_EXPONENT or c.denominator > 1 << MAX_EXPONENT:
        return UNUSABLE
    return Chain(x.stages + (("add", c),))


def _scale(x, factor, negative):
    """x * factor for an exact factor: zero or a power of two."""
    if not isinstance(x, Chain) or factor is None:
        return UNUSABLE
    if not factor:
        return Chain(x.stages + (("zero", negative),))
    n, d = abs(factor).numerator, factor.denominator
    if n & (n - 1) or d & (d - 1):                # another factor rounds the product
        return UNUSABLE
    e, stages = n.bit_length() - d.bit_length(), x.stages
    if stages and stages[-1][0] == "mul":
        negative, e, stages = negative ^ stages[-1][1], e + stages[-1][2], stages[:-1]
    if sum(abs(s[2]) for s in stages if s[0] == "mul") + abs(e) > MAX_EXPONENT:
        return UNUSABLE
    return Chain(stages + (("mul", negative, e),)) if e or negative else Chain(stages)


def _chain(op, args):
    """One operation with a live finite operand."""
    if op in ("arith.negf", "arith.subf", "arith.addf", "arith.mulf", "arith.divf"):
        a, b = (args + [None])[:2]
        w = _literal(b)
        if op == "arith.negf":
            return _scale(a, Fraction(1), True)
        if op == "arith.divf":
            return _scale(a, 1 / value(w), bool(w >> 31)) if w is not None and value(w) else UNUSABLE
        if op == "arith.subf":                    # a - b is a + (-b) in every bit
            return _add(a, _negated(w)) if isinstance(a, Chain) else _add(_scale(b, Fraction(1), True), _literal(a))
        if not isinstance(a, Chain):
            a, w = b, _literal(a)
        return _add(a, w) if op == "arith.addf" else _scale(a, None if w is None else value(w), bool(w and w >> 31))
    if op == "math.fma":
        a, b, c = args
        if isinstance(a, Chain) or isinstance(b, Chain):
            return _chain("arith.addf", [_chain("arith.mulf", [a, b]), c])       # the product is exact
        x, y = _literal(a), _literal(b)
        if x is None or y is None:
            return UNUSABLE
        product = value(x) * value(y)             # exact: only the sum rounds
        return _offset(c, product) if product else _add(c, (x ^ y) & 1 << 31)
    return UNUSABLE


def _agree(a, b):
    """The common value of two arms, else UNUSABLE."""
    if isinstance(a, Known) and isinstance(b, Known):
        return a if a.same(b) else UNUSABLE
    return a if type(a) is type(b) and a == b else UNUSABLE


def _select(c, a, b):
    if c == POSITION:
        return _agree(a, b)
    if not isinstance(c, Known) or c.vague.any():
        return UNUSABLE
    if c.data.ndim == 0:
        return a if c.data & 1 else b
    t = c.data != 0
    if t.all() or not t.any():
        return a if t.all() else b
    if not isinstance(a, Known) or not isinstance(b, Known) or a.type != b.type:
        return UNUSABLE
    return Known(a.type, np.where(t, a.data, b.data), np.where(t, a.vague, b.vague))


def apply(e: S.E, args: list):
    """Value of one scalar operation of the source body."""
    op, t = e.op, e.type
    if op == "arith.select":
        return _select(*args)
    if UNUSABLE in [a for a in args if isinstance(a, str)]:
        return UNUSABLE
    if POSITION in [a for a in args if isinstance(a, str)]:
        return POSITION if S.width(t) else UNUSABLE
    if op == "arith.sitofp" and t == "f32" and isinstance(args[0], LiveInt):
        return Chain()
    if op == "arith.cmpf" and isinstance(args[0], Chain) and args[0] == args[1]:
        return Known("i1", int(e.value) & 1)      # a finite value equals itself
    if any(isinstance(a, Chain) for a in args):
        return _chain(op, args) if t == "f32" else UNUSABLE
    if not all(isinstance(a, Known) for a in args):
        return UNUSABLE
    if op in ("arith.sitofp", "arith.uitofp") and t == "f32":
        w = S.width(args[0].type)
        if op == "arith.uitofp" and w >= 64:
            return UNUSABLE
        d = args[0].data & (1 << w) - 1 if op == "arith.uitofp" else -args[0].data if w == 1 else args[0].data
        return Known(t, words(d.astype(np.float32)), args[0].vague)
    if op == "arith.bitcast" and {t, args[0].type} == {"f32", "i32"}:
        d = args[0].data & 0xFFFFFFFF
        return Known(t, d if t == "f32" else (d ^ 1 << 31) - (1 << 31), args[0].vague)
    if op == "arith.cmpf" and args[0].type == "f32":
        return _compare(int(e.value), *args)      # any NaN compares alike
    if op in _FLOAT_OPS and t == "f32":
        return _known_float(op, args)
    if S.width(t) and all(S.width(a.type) for a in args) and not any(a.vague.any() for a in args):
        leaves = tuple(S.E("arg", a.type, value=i) for i, a in enumerate(args))
        try:
            return Known(t, S.evaluate(S.E(op, t, leaves, e.value), {i: a.data for i, a in enumerate(args)}, {}))
        except S.Unsupported:
            return UNUSABLE
    return UNUSABLE


def evaluate(e: S.E, leaves: dict):
    """Value of a body expression; leaves: operand position -> value."""
    memo: dict = {}
    stack = [e]
    while stack:
        x = stack[-1]
        todo = [a for a in x.args if id(a) not in memo]
        if todo:
            stack += todo
            continue
        stack.pop()
        if id(x) in memo:
            continue
        if x.op == "const":
            r = (Known(x.type, x.value) if S.width(x.type) else
                 Known("f32", words(x.value), x.value != x.value) if x.type == "f32" else UNUSABLE)
        elif x.op == "arg":
            r = leaves.get(x.value, UNUSABLE) if isinstance(x.value, int) else UNUSABLE
        elif x.op == "index":
            r = POSITION
        else:
            r = apply(x, [memo[id(a)] for a in x.args])
        memo[id(x)] = r
    return memo[id(e)]


def reference(stages: tuple, x: int) -> int:
    """Word of a chain at one integer, by definition: exact rationals and one rounding per rounding stage."""
    def rnd(v, negative_zero):
        return round_f32(v) if v else int(negative_zero) << 31
    w = rnd(Fraction(x), False)
    for s in stages:
        if s[0] == "mul":
            w = rnd(value(w) * Fraction(2) ** s[2], w >> 31) ^ int(s[1]) << 31
        elif s[0] == "zero":
            w = (w >> 31 ^ int(s[1])) << 31
        elif s[0] == "+0":
            w = 0 if w == 1 << 31 else w
        else:
            w = rnd(value(w) + s[1], False)
    return w
