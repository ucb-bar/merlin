"""Inline elementary functions for host islands: no libm is linked with the kernel.

Every function is evaluated in f64 (argument reduction plus a Taylor or Chebyshev-fitted polynomial, relative
error below about 1e-14) and rounded once to the source type, so an f32 result is within one unit in the last
place and almost always correctly rounded.  Special values follow IEEE/C99.
"""
from __future__ import annotations

import math

import numpy as np

_FM = "<{fastmathFlags = #llvm.fastmath<none>}>"
_LN2 = math.log(2.0)
_LN2_HI = 0.693147180369123816490
_LN2_LO = 1.90821492927058770002e-10
_ERF_EDGE = 6.0
_TWO_OVER_PI_200 = 0xa2f9836e4e441529fc2757d1f534ddc0db6295993c439041fe  # floor(2/pi * 2**200)


def _erf_segments():
    """Power-basis fits of erf on [0, 6] in unit-width segments (centred argument), from math.erf."""
    out = []
    for i in range(6):
        c = i + 0.5
        x = np.cos((np.arange(40) + 0.5) * np.pi / 40) * 0.5
        y = np.array([math.erf(c + v) for v in x])
        p = np.polynomial.chebyshev.Chebyshev.fit(x, y, 18, domain=[-0.5, 0.5]).convert(kind=np.polynomial.Polynomial)
        out.append([float(v) for v in p.coef])
    return out


class HostMath:
    def __init__(self, h, f32_data=True):
        self.h, self.f32_data = h, f32_data

    # ---- f64 primitives
    def k(self, v: float) -> str:
        from xdsl.dialects.builtin import Float64Type, FloatAttr
        return self.h.const(FloatAttr(float(v), Float64Type()))

    def i(self, v: int) -> str:
        return self.h.e.const(v)

    def f(self, name, *a) -> str:
        return self.h.g(name, list(a), ["f64"] * len(a), "f64", _FM)

    def fma(self, a, b, c):
        return self.f("intr.fma", a, b, c)

    def cmp(self, p: str, a, b) -> str:
        n = ["false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno"].index(p)
        return self.h.g("fcmp", [a, b], ["f64", "f64"], "i1", f"<{{predicate = {n} : i64, fastmathFlags = #llvm.fastmath<none>}}>")

    def sel(self, c, a, b, t="f64") -> str:
        return self.h.g("select", [c, a, b], ["i1", t, t], t, _FM)

    def int(self, name, a, b) -> str:
        props = "<{overflowFlags = #llvm.overflow<none>}>" if name in ("add", "sub", "mul", "shl") else ""
        return self.h.g(name, [a, b], ["i64", "i64"], "i64", props)

    def bits(self, a) -> str:
        return self.h.g("bitcast", [a], ["f64"], "i64")

    def real(self, a) -> str:
        return self.h.g("bitcast", [a], ["i64"], "f64")

    def horner(self, x, coef) -> str:
        r = self.k(coef[-1])
        for c in reversed(coef[:-1]):
            r = self.fma(r, x, self.k(c))
        return r

    # ---- functions on f64 values
    def exp(self, x, scale=None) -> str:
        """exp(x), or 2**x when scale is 1."""
        lo, hi = (-746.0, 710.0) if scale is None else (-1076.0, 1025.0)
        y = self.f("intr.minnum", self.f("intr.maxnum", x, self.k(lo)), self.k(hi))
        if scale is None:
            n = self.f("intr.roundeven", self.f("fmul", y, self.k(1 / _LN2)))
            r = self.fma(n, self.k(-_LN2_LO), self.fma(n, self.k(-_LN2_HI), y))
        else:
            n = self.f("intr.roundeven", y)
            r = self.f("fmul", self.f("fsub", y, n), self.k(_LN2))
        p = self.horner(r, [1 / math.factorial(j) for j in range(14)])
        q = self.h.g("fptosi", [n], ["f64"], "i64")
        # scale in two steps so that overflow and gradual underflow round once, in the last product
        q1 = self.h.g("ashr", [q, self.i(1)], ["i64", "i64"], "i64")
        two = lambda e: self.real(self.int("shl", self.int("add", e, self.i(1023)), self.i(52)))
        v = self.f("fmul", self.f("fmul", p, two(q1)), two(self.int("sub", q, q1)))
        return self.sel(self.cmp("uno", x, x), x, v)

    def log(self, x) -> str:
        """Natural logarithm of an f64 obtained from f32/f64 data (subnormal f64 inputs are rescaled)."""
        tiny = self.cmp("olt", x, self.k(2.0 ** -1022))
        y = self.sel(tiny, self.f("fmul", x, self.k(2.0 ** 54)), x)
        b = self.bits(y)
        # m in [sqrt(1/2), sqrt(2)): shift the exponent split point
        t = self.int("sub", b, self.i(0x3FE6A09E667F3BCD))
        e = self.h.g("ashr", [t, self.i(52)], ["i64", "i64"], "i64")
        m = self.real(self.int("sub", b, self.int("shl", e, self.i(52))))
        ef = self.f("fsub", self.h.g("sitofp", [e], ["i64"], "f64"), self.sel(tiny, self.k(54.0), self.k(0.0)))
        f = self.f("fsub", m, self.k(1.0))
        s = self.f("fdiv", f, self.f("fadd", m, self.k(1.0)))
        z = self.f("fmul", s, s)
        p = self.horner(z, [2.0 / (2 * j + 1) for j in range(1, 12)])
        v = self.fma(self.f("fmul", s, z), p, self.f("fmul", self.k(2.0), s))
        v = self.fma(ef, self.k(_LN2_HI), self.fma(ef, self.k(_LN2_LO), v))
        v = self.sel(self.cmp("oeq", x, self.k(math.inf)), x, v)
        v = self.sel(self.cmp("oeq", x, self.k(0.0)), self.k(-math.inf), v)
        return self.sel(self.cmp("ult", x, self.k(0.0)), self.k(math.nan), v)

    def expm1(self, x) -> str:
        small = self.cmp("olt", self.f("intr.fabs", x), self.k(0.35))
        s = self.f("fmul", x, self.horner(x, [1 / math.factorial(j) for j in range(1, 15)]))
        return self.sel(small, s, self.f("fsub", self.exp(x), self.k(1.0)))

    def log1p(self, x) -> str:
        small = self.cmp("olt", self.f("intr.fabs", x), self.k(0.1))
        s = self.f("fdiv", x, self.f("fadd", self.k(2.0), x))
        z = self.f("fmul", s, s)
        v = self.fma(self.f("fmul", s, z), self.horner(z, [2.0 / (2 * j + 1) for j in range(1, 9)]), self.f("fmul", self.k(2.0), s))
        return self.sel(small, v, self.log(self.f("fadd", self.k(1.0), x)))

    def tanh(self, x) -> str:
        a = self.f("intr.minnum", self.f("intr.fabs", x), self.k(25.0))
        e = self.expm1(self.f("fmul", a, self.k(2.0)))
        v = self.f("intr.copysign", self.f("fdiv", e, self.f("fadd", e, self.k(2.0))), x)
        return self.sel(self.cmp("uno", x, x), x, v)

    def erf(self, x) -> str:
        a = self.f("intr.minnum", self.f("intr.fabs", x), self.k(_ERF_EDGE))
        n = self.f("intr.minnum", self.f("intr.floor", a), self.k(5.0))
        t = self.f("fsub", self.f("fsub", a, n), self.k(0.5))
        segs = _erf_segments()
        pick = []
        for j in range(1, 6):
            pick.append(self.cmp("oge", n, self.k(float(j))))

        def coef(d):
            c = self.k(segs[0][d])
            for j in range(1, 6):
                c = self.sel(pick[j - 1], self.k(segs[j][d]), c)
            return c
        r = coef(18)
        for d in range(17, -1, -1):
            r = self.fma(r, t, coef(d))
        # odd Taylor series near zero keeps the relative error small
        z = self.f("fmul", a, a)
        s = self.f("fmul", a, self.horner(z, [2 / math.sqrt(math.pi) * (-1) ** j / (math.factorial(j) * (2 * j + 1)) for j in range(14)]))
        v = self.sel(self.cmp("olt", a, self.k(0.5)), s, r)
        return self.sel(self.cmp("uno", x, x), x, self.f("intr.copysign", v, x))

    def sincos(self, x, cosine: bool) -> str:
        """Three-part pi/2 reduction, and an exact integer reduction from 2**23 up (f32 data: x is an integer there)."""
        n = self.f("intr.roundeven", self.f("fmul", x, self.k(2 / math.pi)))
        r = self.fma(n, self.k(-1.57079632673412561417), x)
        r = self.fma(n, self.k(-6.07710050630396597660e-11), r)
        r = self.fma(n, self.k(-2.02226624879595063154e-21), r)
        safe = self.sel(self.cmp("olt", self.f("intr.fabs", n), self.k(2.0 ** 62)), n, self.k(0.0))
        q = self.h.g("fptosi", [safe], ["f64"], "i64")
        if self.f32_data:
            big = self.cmp("oge", self.f("intr.fabs", x), self.k(2.0 ** 23))
            qb, rb = self.reduce_big(x)
            q, r = self.sel(big, qb, q, "i64"), self.sel(big, rb, r)
        z = self.f("fmul", r, r)
        sn = self.f("fmul", r, self.horner(z, [(-1) ** j / math.factorial(2 * j + 1) for j in range(9)]))
        cs = self.horner(z, [(-1) ** j / math.factorial(2 * j) for j in range(10)])
        if cosine:
            q = self.int("add", q, self.i(1))
        bit = lambda v, b: self.h.g("icmp", [self.int("and", v, self.i(b)), self.i(0)], ["i64", "i64"], "i1", "<{predicate = 1 : i64}>")
        v = self.sel(bit(q, 1), cs, sn)
        v = self.sel(bit(q, 2), self.f("fneg", v), v)
        inf = self.cmp("oeq", self.f("intr.fabs", x), self.k(math.inf))
        zero = self.cmp("oeq", x, self.k(0.0))
        v = self.sel(zero, self.k(1.0) if cosine else x, v)
        return self.sel(inf, self.k(math.nan), v)

    def reduce_big(self, x):
        """x = M * 2**E with a 24-bit M and 0 <= E <= 104:  x * 2/pi mod 4 from M * (2/pi * 2**200) << E, whose
        truncation error is below 2**-70.  Returns (quadrant, signed remainder in radians)."""
        from xdsl.dialects.builtin import IntegerAttr, IntegerType
        g, W = self.h.g, "i256"
        wide = lambda v: self.h.const(IntegerAttr(v, IntegerType(256)))
        b = self.bits(self.f("intr.fabs", x))
        e = self.int("sub", g("lshr", [b, self.i(52)], ["i64", "i64"], "i64"), self.i(1023 + 23))
        e = g("intr.smin", [g("intr.smax", [e, self.i(0)], ["i64", "i64"], "i64"), self.i(104)], ["i64", "i64"], "i64")
        m = self.int("or", self.int("and", g("lshr", [b, self.i(29)], ["i64", "i64"], "i64"), self.i((1 << 23) - 1)), self.i(1 << 23))
        ov = "<{overflowFlags = #llvm.overflow<none>}>"
        t = g("mul", [g("zext", [m], ["i64"], W), wide(_TWO_OVER_PI_200)], [W, W], W, ov)
        t = g("shl", [t, g("zext", [e], ["i64"], W)], [W, W], W, ov)
        # keep quadrant (2 bits) and 60 fraction bits, rounded to the nearest quadrant
        top = g("trunc", [g("lshr", [t, wide(140)], [W, W], W)], [W], "i64")
        top = self.int("and", top, self.i((1 << 62) - 1))
        q = g("lshr", [self.int("add", top, self.i(1 << 59)), self.i(60)], ["i64", "i64"], "i64")
        frac = self.int("sub", top, self.int("shl", q, self.i(60)))
        r = self.f("fmul", g("sitofp", [frac], ["i64"], "f64"), self.k(math.pi / 2 * 2.0 ** -60))
        neg = self.cmp("olt", x, self.k(0.0))
        return self.sel(neg, self.int("sub", self.i(0), q), q, "i64"), self.sel(neg, self.f("fneg", r), r)

    def pow(self, x, y) -> str:
        """x**y with an integer-aware sign; y*log|x| is accurate enough for f32 results."""
        a = self.f("intr.fabs", x)
        v = self.exp(self.f("fmul", y, self.log(a)))
        whole = self.cmp("oeq", self.f("intr.trunc", y), y)
        half = self.f("fmul", y, self.k(0.5))
        odd = self.h.g("and", [whole, self.cmp("une", self.f("intr.trunc", half), half)], ["i1", "i1"], "i1")
        neg = self.cmp("olt", x, self.k(0.0))
        v = self.sel(neg, self.sel(whole, self.sel(odd, self.f("fneg", v), v), self.k(math.nan)), v)
        v = self.sel(self.cmp("oeq", x, self.k(0.0)),
                     self.sel(self.cmp("ogt", y, self.k(0.0)), self.sel(odd, x, self.k(0.0)), self.sel(odd, self.f("intr.copysign", self.k(math.inf), x), self.k(math.inf))), v)
        v = self.sel(self.cmp("uno", x, y), self.k(math.nan), v)
        one = self.h.g("or", [self.cmp("oeq", y, self.k(0.0)), self.cmp("oeq", x, self.k(1.0))], ["i1", "i1"], "i1")
        return self.sel(one, self.k(1.0), v)


FUNCTIONS = {
    "math.exp": lambda m, x: m.exp(x), "math.exp2": lambda m, x: m.exp(x, 1), "math.expm1": lambda m, x: m.expm1(x),
    "math.log": lambda m, x: m.log(x), "math.log1p": lambda m, x: m.log1p(x),
    "math.log2": lambda m, x: m.f("fmul", m.log(x), m.k(1 / _LN2)),
    "math.log10": lambda m, x: m.f("fmul", m.log(x), m.k(1 / math.log(10))),
    "math.tanh": lambda m, x: m.tanh(x), "math.erf": lambda m, x: m.erf(x),
    "math.sin": lambda m, x: m.sincos(x, False), "math.cos": lambda m, x: m.sincos(x, True),
    "math.rsqrt": lambda m, x: m.f("fdiv", m.k(1.0), m.f("intr.sqrt", x)),
    "math.powf": lambda m, x, y: m.pow(x, y),
}


def emit(h, name: str, args, src: str) -> str:
    """Evaluate `name` on scalars of type `src` (f32 or f64); the result has the same type."""
    m = HostMath(h, src == "f32")
    if src == "f32":
        args = [h.g("fpext", [a], ["f32"], "f64") for a in args]
    r = FUNCTIONS[name](m, *args)
    return h.g("fptrunc", [r], ["f64"], "f32") if src == "f32" else r
