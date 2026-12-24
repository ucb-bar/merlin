"""Arithmetic of one floating tensor with literals, as captured programs spell it -> `float_map` (see float_model.py).

linalg/floating.py reads plain expressions.  Here a body may also fuse its product and sum, replace NaNs, and choose by
position between a vector body and a scalar tail.  In the declared model values are finite and arithmetic is exact, so
a value equals itself, both arms are one rational function, and every result is a x + b.
"""
from __future__ import annotations

from fractions import Fraction

from .. import float_model as fm
from . import ir, promoted
from . import scalar as S
from .native_float import UNUSABLE, accepts

PRIORITY = 21            # after floating.py, which also keeps the exact identities x * 1 and x / 1


def _evaluate(e: S.E, leaves: dict, _extents):
    """(a, b) of a body expression, or UNUSABLE."""
    memo: dict = {}

    def ev(x):
        if id(x) not in memo:
            memo[id(x)] = _apply(x, leaves, ev)
        return memo[id(x)]
    return ev(e)


def _apply(e, leaves, ev):
    op, literal = e.op, e.args[0] if e.op == "arith.sitofp" else e
    if literal.op == "const" and e.type in fm.FMT:
        v = literal.value
        return (Fraction(0), fm.round_literal(v, e.type)) if abs(v) < float("inf") else UNUSABLE
    if op == "arg":
        return leaves.get(e.value, UNUSABLE)
    if op == "arith.select":
        c = e.args[0]
        if c.op == "arith.cmpf":
            a, b = map(ev, c.args)
            return ev(e.args[1] if accepts(int(c.value)) & 1 else e.args[2]) if a == b != UNUSABLE else UNUSABLE
        a, b = map(ev, e.args[1:])
        return a if a == b else UNUSABLE
    if op not in ("arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.negf", "math.fma"):
        return UNUSABLE
    args = list(map(ev, e.args))
    if UNUSABLE in args:
        return UNUSABLE
    (a, b), (c, d) = (args + [(0, 0)])[:2]
    if op == "arith.negf":
        return -a, -b
    if op in ("arith.addf", "arith.subf"):
        s = 1 if op == "arith.addf" else -1
        return a + s * c, b + s * d
    if a and c or op == "arith.divf" and (c or not d):
        return UNUSABLE
    if op != "math.fma" and (c, d) == (0, 1):
        return args[0]
    if op == "arith.divf":
        return a / d, b / d
    p, q = args[2] if op == "math.fma" else (0, 0)
    return a * d + b * c + p, b * d + q


def match(func, text):
    rets = ir.returned(func)
    if len(rets) != 1 or ir.dtype(rets[0].type) not in fm.FMT:
        return None
    live, leaf = [], (Fraction(1), Fraction(0))
    value = promoted.element(rets[0], func, live, dict.fromkeys(fm.FMT, leaf), _evaluate)
    if not live or value == UNUSABLE or value is leaf:            # the exact identity is movement
        return None
    e = ("add", ("mul", ("x", 0), ("c", value[0])), ("c", value[1]))
    shift = fm.output_shift(e, 1)
    return promoted.program(func, text, live, "float_map", "x0",
                            {"n": 1, "expr": e, "shift": shift, "codes": fm.fit(e, 1, shift), "access": [None]})
