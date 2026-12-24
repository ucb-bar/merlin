"""Native binary32 arithmetic of one integer element, evaluated over the whole operand domain.

A scalar body whose only live leaf is one integer operand is a function of that integer.  Values are
  Known(type, data)   int64 array: signed integers, or binary32 words for f32.  `vague` marks NaNs made by arithmetic,
                      whose sign and payload IEEE 754 and LLVM leave open.
  LiveInt(a, b)       a x + b modulo 2**32 for the live i32 x
  Chain(source, stages)  a LiveInt followed by stages, in order; never a NaN
                      ("round",)             the RNE binary32 value, with subnormals and infinities
                      ("mul", negative, f)   times +-f for a dyadic f > 0, exact       ("zero", negative)  times +-0
                      ("div", negative, f)   by +-f where 1 / f is not dyadic, exact   ("+0",)             plus +0.0
                      ("add", c)             plus a nonzero dyadic c, exact
  At                  an integer function of the element's index, for every element
  ByPosition          one of two values, chosen by the element's index
  UNUSABLE            outside the model; harmless in an arm which is never selected
An int8 operand is Known over its 256 codes, so every operation below is evaluated exhaustively for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import scalar as S

UNUSABLE = "unusable"
QNAN, SIGN = 0x7FC00000, 1 << 31
INFINITY = float("inf")
ROUND, NEGATE = ("round",), ("mul", True, Fraction(1))


@dataclass(frozen=True)
class LiveInt:
    a: int = 1
    b: int = 0


@dataclass(frozen=True)
class Chain:
    source: LiveInt
    stages: tuple = (ROUND,)

    def then(self, *stages):
        return Chain(self.source, self.stages + stages)

    def ends(self) -> tuple:
        """Bounds of its value: every stage is monotone."""
        return tuple(replay(self.stages, x)[1] for x in (-2**31, 2**31 - 1))


class Known:
    def __init__(self, type_, data, vague=False):
        self.type, self.data = type_, np.asarray(data, np.int64)
        self.vague = np.broadcast_to(np.asarray(vague, bool), self.data.shape)

    def same(self, o) -> bool:
        a, b = np.broadcast_arrays(self.data, o.data)
        return self.type == o.type and np.array_equal(a, b) and not self.vague.any() and not o.vague.any()


class At(Known):
    """`data` broadcasts to the loop extents."""


@dataclass(frozen=True, eq=False)
class ByPosition:
    mask: np.ndarray         # a flag per element, row major
    a: object                # the value where it is set
    b: object


def by_position(mask, a, b):
    if mask.all() or not mask.any():
        return a if mask.all() else b
    v = _agree(a, b)
    return ByPosition(mask, a, b) if v == UNUSABLE else v


def cases(v) -> list:
    """[(mask, value)] of a value; mask None: every element."""
    if not isinstance(v, ByPosition):
        return [(None, v)]
    out = []
    for mask, arm in ((v.mask, v.a), (~v.mask, v.b)):
        both = [(mask if m is None else mask & m, x) for m, x in cases(arm)]
        out += [(m, x) for m, x in both if m.any()]
    return out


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


def accepts(predicate: int) -> int:
    """What an arith.cmpf predicate accepts: bit 0 equal, bit 1 greater, bit 2 less, bit 3 unordered."""
    return predicate if predicate < 8 or predicate == 15 else 8 if predicate == 14 else predicate + 1


def _compare(p: int, a: Known, b: Known) -> Known:
    x, y = floats(a), floats(b)
    r = (p & 1 != 0) & (x == y) | (p & 2 != 0) & (x > y) | (p & 4 != 0) & (x < y) | (p & 8 != 0) & (np.isnan(x) | np.isnan(y))
    return Known("i1", np.asarray(r).astype(np.int64))


def _literal(v):
    """Word of a scalar literal which is not a NaN, else None."""
    ok = isinstance(v, Known) and v.type == "f32" and v.data.ndim == 0 and not np.isnan(floats(v))
    return int(v.data) if ok else None


def _rounded(x):
    """The binary32 value of an exact chain."""
    last = [s for s in x.stages if s[0] != "+0" and s != NEGATE][-1] if isinstance(x, Chain) else ROUND
    return x.then(ROUND) if last[0] in ("mul", "div", "add") else x


def _plus(x, w: int):
    if not isinstance(x, Chain):
        return x
    if not finite(w):                             # only the opposite infinity makes a NaN
        return UNUSABLE if -float(floats(Known("f32", w))) in x.ends() else Known("f32", w)
    if w == SIGN:                                 # x + -0 is x for every x, zeros included
        return x
    return x.then(("add", value(w)) if value(w) else ("+0",))


def _times(x, w: int, over=False):
    f, negative = abs(value(w)), w >= SIGN
    if over and not finite(w):                    # a finite value over an infinity is a zero
        f, over = Fraction(0), False
    elif not finite(w) or over and not f:
        return UNUSABLE
    if not f:                                     # an infinity times zero is a NaN
        return UNUSABLE if INFINITY in map(abs, x.ends()) else x.then(("zero", negative))
    if over and f.numerator & (f.numerator - 1):
        return x.then(("div", negative, f))
    return x.then(("mul", negative, 1 / f if over else f)) if f != 1 or negative else x


def _chain(op, args):
    """One operation with a live operand.  UNUSABLE where a NaN may arise: its payload is open."""
    if op == "arith.negf":
        return args[0].then(NEGATE)
    if op == "arith.subf":                        # a - b is a + (-b) in every bit
        b = args[1]
        op, args = "arith.addf", [args[0], b.then(NEGATE) if isinstance(b, Chain) else _known_float("arith.negf", [b])]
    at = [isinstance(a, Chain) for a in args].index(True)
    x, rest = args[at], [_literal(a) for i, a in enumerate(args) if i != at]
    if op not in _FLOAT_OPS or None in rest or op == "arith.divf" and at:
        return UNUSABLE
    if op != "math.fma":
        return _rounded(_plus(x, *rest) if op == "arith.addf" else _times(x, *rest, over=op == "arith.divf"))
    if at < 2:                                    # the product is exact: only the sum rounds
        return _rounded(_plus(_times(x, rest[0]), rest[1]))
    a, b = rest
    product = value(a) * value(b)
    if not product or not finite(a) or not finite(b):                               # no rounding is involved
        w = _literal(_known_float("arith.mulf", [Known("f32", a), Known("f32", b)]))
        return UNUSABLE if w is None else _plus(x, w)
    return _rounded(x.then(("add", product)))


def _linear(op, args):
    """Wrapping i32 arithmetic of the live integer with literals."""
    forms = [(v.a, v.b) if isinstance(v, LiveInt) else (0, int(v.data)) for v in args
             if isinstance(v, LiveInt) or isinstance(v, Known) and v.type == "i32" and not v.data.ndim]
    if len(forms) != 2:
        return UNUSABLE
    (a, b), (c, d) = forms
    if op == "arith.shli" and not c and 0 <= d < 32:
        op, d = "arith.muli", 1 << d
    if op in ("arith.addi", "arith.subi"):
        s = 1 if op == "arith.addi" else -1
        a, b = a + s * c, b + s * d
    elif op == "arith.muli" and not a * c:
        a, b = a * d + b * c, b * d
    else:
        return UNUSABLE
    b = S.signed(b % 2**32, 32)
    return LiveInt(a % 2**32, b) if a % 2**32 else Known("i32", b)


def _agree(a, b):
    """The common value of two arms, else UNUSABLE."""
    if isinstance(a, Known) and isinstance(b, Known):
        return a if a.same(b) else UNUSABLE
    return a if type(a) is type(b) and a == b else UNUSABLE


def _select(c, a, b):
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


def apply(e: S.E, args: list, extents):
    """Value of one scalar operation of the source body."""
    op, t = e.op, e.type
    split = next((a for a in args if isinstance(a, ByPosition)), None)
    if split is not None:
        same = [isinstance(a, ByPosition) and np.array_equal(a.mask, split.mask) for a in args]
        arms = [[a.a if s else a for a, s in zip(args, same)], [a.b if s else a for a, s in zip(args, same)]]
        return by_position(split.mask, *(apply(e, arm, extents) for arm in arms))
    if op == "arith.select":
        if isinstance(args[0], At):
            return by_position(np.broadcast_to(args[0].data != 0, extents).ravel(), *args[1:])
        return _select(*args)
    if UNUSABLE in [a for a in args if isinstance(a, str)]:
        return UNUSABLE
    at = any(isinstance(a, At) for a in args)
    if at and not all(isinstance(a, At) or isinstance(a, Known) and not a.data.ndim for a in args):
        return UNUSABLE
    if op == "arith.sitofp" and t == "f32" and isinstance(args[0], LiveInt):
        return Chain(args[0])
    if any(isinstance(a, LiveInt) for a in args):
        return _linear(op, args) if t == "i32" else UNUSABLE
    if op == "arith.cmpf" and isinstance(args[0], Chain) and args[0] == args[1]:
        return Known("i1", accepts(int(e.value)) & 1)      # it equals itself
    if any(isinstance(a, Chain) for a in args):
        return _chain(op, args) if t == "f32" else UNUSABLE
    if not all(isinstance(a, Known) for a in args) or at and not S.width(t):      # no payload is made of indices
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
        return _compare(accepts(int(e.value)), *args)      # any NaN compares alike
    if op in _FLOAT_OPS and t == "f32":
        return _known_float(op, args)
    if S.width(t) and all(S.width(a.type) for a in args) and not any(a.vague.any() for a in args):
        leaves = tuple(S.E("arg", a.type, value=i) for i, a in enumerate(args))
        try:
            return (At if at else Known)(t, S.evaluate(S.E(op, t, leaves, e.value), {i: a.data for i, a in enumerate(args)}, {}))
        except S.Unsupported:
            return UNUSABLE
    return UNUSABLE


def evaluate(e: S.E, leaves: dict, extents=()):
    """Value of a body expression; leaves: operand position -> value; extents: loop bounds."""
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
            r = At("index", np.arange(extents[x.value]).reshape([-1 if d == x.value else 1 for d in range(len(extents))]))
        else:
            r = apply(x, [memo[id(a)] for a in x.args], extents)
        memo[id(x)] = r
    return memo[id(e)]


def replay(stages: tuple, x: int) -> tuple:
    """(sign, value) of a chain at one integer by definition: exact rationals, one rounding per rounding stage."""
    negative, v = x < 0, Fraction(x)
    for s in stages:
        if s[0] == "round" and v and abs(v) != INFINITY:
            w = round_f32(v)
            v = value(w) if finite(w) else -INFINITY if negative else INFINITY
        elif s[0] in ("mul", "div"):
            negative, v = negative ^ s[1], (-v if s[1] else v) * (s[2] if s[0] == "mul" else 1 / s[2])
        elif s[0] == "zero":
            negative, v = negative ^ s[1], Fraction(0)
        elif s[0] in ("add", "+0"):               # an exact zero sum is +0
            v = v + s[1] if s[0] == "add" else v
            negative = v < 0
    return negative, v


def reference(c: Chain, x: int) -> int:
    """Word of a rounded chain at the operand x."""
    negative, v = replay(c.stages, S.signed((c.source.a * x + c.source.b) % 2**32, 32))
    return int(negative) << 31 | (0x7F800000 if abs(v) == INFINITY else round_f32(abs(v)) if v else 0)
