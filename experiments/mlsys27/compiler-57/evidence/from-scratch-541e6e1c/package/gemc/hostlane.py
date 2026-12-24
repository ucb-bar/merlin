"""Explicit host tasks: scalar loop nests in the LLVM dialect.

Used only for operations placed on the host: the floating-point islands and 64-bit integer work of a mixed program
(`emit`, one structured operation) and its quantization boundaries (`emit_quantize`, `emit_dequantize`, `emit_readout`,
exact for every input). Each call appends one node to the kernel; the node prints itself, `instructions` is the number of scalar
operations in its text, and `refs` lists the buffers it touches as (Expr.base, "r" or "w"). The arithmetic is the
source's: the same operations in the same order, each with its own rounding, no fast-math and no contraction (math.fma
is one fused operation).

The kernel links without libraries, so no operation may become a library call: fma and sqrt are rv64gc instructions,
and minima, rounding, narrowing and float-to-integer conversion are spelled out. Every printed operation is one that
the public LLVM reader knows. The functions in APPROXIMATED are not exact: they are evaluated in f64 with a relative
error far below half an f32 ulp and rounded once, for every f32 input (sin and cos reduce any finite argument exactly
enough), so the result is within one ulp of the correctly rounded one.
"""
from __future__ import annotations

import math
import struct
from collections import defaultdict
from fractions import Fraction
from itertools import count

import numpy as np

from .ctx import BYTES
from .errors import Decline
from .kir import Expr, _Printer

INTS = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64, "index": 64}
LLVM = {**{t: t for t in INTS if t != "index"}, "index": "i64", "f32": "f32", "f64": "f64"}
FAST = "fastmathFlags = #llvm.fastmath<none>"
_FLOAT2 = {"arith.addf": "fadd", "arith.subf": "fsub", "arith.mulf": "fmul", "arith.divf": "fdiv"}
_INT2 = {"arith.addi": "add", "arith.subi": "sub", "arith.muli": "mul", "arith.andi": "and", "arith.ori": "or",
         "arith.xori": "xor", "arith.shli": "shl", "arith.shrsi": "ashr", "arith.shrui": "lshr", "arith.divsi": "sdiv",
         "arith.divui": "udiv", "arith.remsi": "srem", "arith.remui": "urem"}
_PICK = {"arith.maxsi": 4, "arith.minsi": 2, "arith.maxui": 8, "arith.minui": 6}
APPROXIMATED = ("math.exp", "math.exp2", "math.log", "math.log2", "math.tanh", "math.erf", "math.sin", "math.cos",
                "math.rsqrt", "math.powf", "math.fpowi")
_IDS = count()


def _type(t):
    s = str(t)
    if s not in LLVM:
        raise Decline(f"no host lowering for the scalar type {s}")
    return s


def _typed(op):
    return f"{op.name} : ({', '.join(str(o.type) for o in op.operands)}) -> ({', '.join(str(r.type) for r in op.results)})"


class _Code:
    """Typed scalar instructions over a kir._Printer. Values are (SSA name, type)."""

    def __init__(self, printer):
        self.p, self.lits, self.size = printer, {}, 0

    def op(self, name, args, result, props=""):
        r = self.p.v() if result else None
        self.size += 1
        self.p.line(f'{r + " = " if r else ""}"llvm.{name}"({", ".join(a[0] for a in args)})'
                    f'{" <{" + props + "}>" if props else ""}{self.p.tag} : ({", ".join(LLVM.get(a[1], a[1]) for a in args)}) -> '
                    f'{LLVM.get(result, result) if result else "()"}')
        return (r, result)

    def literal(self, value, t):
        """A constant; literals are printed once, at the head of the task."""
        if t in INTS:
            w = INTS[t]
            v = int(value) & ((1 << w) - 1)
            text = ("true" if v else "false") if w == 1 else f"{v - (1 << w) if v >> w - 1 else v} : {LLVM[t]}"
        elif isinstance(value, np.uint32) and t == "f32":
            text = f"0x{int(value):08X} : f32"
        elif t == "f32":
            with np.errstate(over="ignore"):
                text = f"0x{int(np.float32(value).view(np.uint32)):08X} : f32"
        else:
            text = f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016X} : f64"
        if (text, t) not in self.lits:
            self.lits[text, t] = self.p.v()
        return (self.lits[text, t], t)

    def literal_lines(self):
        return [f'    {r} = "llvm.mlir.constant"() <{{value = {text}}}>{self.p.tag} : () -> {LLVM[t]}'
                for (text, t), r in self.lits.items()]

    # ---- instructions
    def f(self, name, *a):
        return self.op(name, a, a[0][1], FAST)

    def i(self, name, *a):
        return self.op(name, a, a[0][1])

    def fcmp(self, p, a, b):
        return self.op("fcmp", (a, b), "i1", f"{FAST}, predicate = {p} : i64")

    def icmp(self, p, a, b):
        return self.op("icmp", (a, b), "i1", f"predicate = {p} : i64")

    def select(self, c, a, b):
        return self.op("select", (c, a, b), a[1], FAST if a[1] in ("f32", "f64") else "")

    def cast(self, name, a, t):
        return (a[0], t) if LLVM[a[1]] == LLVM[t] else self.op(name, (a,), t)

    def load(self, address, t):
        ptr = self.op("inttoptr", (address,), "!llvm.ptr")
        if t == "i1":  # stored as a byte 0 / 1
            b = self.op("load", (ptr,), "i8", "alignment = 1 : i64, ordering = 0 : i64")
            return self.icmp(1, b, self.literal(0, "i8"))
        return self.op("load", (ptr,), t, f"alignment = {BYTES.get(t, 8)} : i64, ordering = 0 : i64")

    def store(self, v, address):
        ptr = self.op("inttoptr", (address,), "!llvm.ptr")
        if v[1] == "i1":
            v = self.op("zext", (v,), "i8")
        self.op("store", (v, ptr), None, f"alignment = {BYTES.get(v[1], 8)} : i64, ordering = 0 : i64")

    # ---- control flow. The loop header dominates everything after the loop, so its arguments are the results.
    def label(self, name, args=()):
        self.p.out.append(f"  {name}" + (f"({', '.join(f'{r}: {LLVM[t]}' for r, t in args)})" if args else "") + ":")

    def branch(self, target, args=()):
        self.op("br", args, None)
        self.p.out[-1] = self.p.out[-1].replace(")" + self.p.tag + " :", f") [{target}]{self.p.tag} :", 1)

    def cond_branch(self, c, yes, no):
        self.op("cond_br", (c,), None, "operandSegmentSizes = array<i32: 1, 0, 0>")
        self.p.out[-1] = self.p.out[-1].replace(" <{", f" [{yes}, {no}] <{{", 1)

    def loop(self, low, high, step, inits, body):
        """for (i = low; i < high; i += step) carried = body(i, carried); returns the final values."""
        self.p.nb += 1
        n = self.p.nb
        head, inside, after = f"^head{n}", f"^body{n}", f"^exit{n}"
        iv, carried = (f"%iv{n}", "i64"), [(self.p.v(), t) for _, t in inits]
        self.branch(head, (low, *inits))
        self.label(head, (iv, *carried))
        self.cond_branch(self.icmp(2, iv, high), inside, after)
        self.label(inside)
        out = body(iv, carried)
        self.branch(head, (self.i("add", iv, step), *out))
        self.label(after)
        return carried

    # ---- spelled-out operations
    def bits(self, v):
        return self.op("bitcast", (v,), {"f32": "i32", "f64": "i64"}[v[1]])

    def unbits(self, v):
        return self.op("bitcast", (v,), {"i32": "f32", "i64": "f64"}[v[1]])

    def copysign(self, magnitude, sign):
        """The result of a rounding with the sign of its argument (which it can only have lost on a zero)."""
        t = {"f32": "i32", "f64": "i64"}[sign[1]]
        top = self.literal(1 << INTS[t] - 1, t)
        s = self.i("and", self.bits(sign), top)
        return self.unbits(self.i("or", self.i("and", self.bits(magnitude), self.i("xor", top, self.literal(-1, t))), s))

    def rounded(self, x, how):
        """roundeven, floor, ceil, trunc or round (half away) of a float, exact for every input."""
        big = self.literal(2.0 ** (23 if x[1] == "f32" else 52), x[1])
        one, a = self.literal(1.0, x[1]), self.f("intr.fabs", x)
        r = self.f("fsub", self.f("fadd", a, big), big)               # RNE(|x|) for |x| < big
        if how == "trunc":
            r = self.select(self.fcmp(2, r, a), self.f("fsub", r, one), r)
        elif how == "round":                                          # a tie that went down goes up
            half = self.literal(0.5, x[1])
            r = self.select(self.fcmp(1, self.f("fsub", a, r), half), self.f("fadd", r, one), r)
        r = self.copysign(r, x)
        if how == "floor":
            r = self.copysign(self.select(self.fcmp(2, r, x), self.f("fsub", r, one), r), x)
        elif how == "ceil":
            r = self.copysign(self.select(self.fcmp(4, r, x), self.f("fadd", r, one), r), x)
        return self.select(self.fcmp(4, a, big), r, x)                # large, infinite and NaN values are unchanged

    def extremum(self, a, b, largest, propagate):
        """maximumf / minimumf (NaN propagates) and maxnumf / minnumf (NaN is ignored); -0 orders below +0."""
        zero = self.unbits(self.i("and" if largest else "or", self.bits(a), self.bits(b)))   # equal values
        r = self.select(self.fcmp(2 if largest else 4, a, b), a, self.select(self.fcmp(1, a, b), zero, b))
        if propagate:
            return self.select(self.fcmp(14, a, b), self.f("fadd", a, b), r)
        return self.select(self.fcmp(14, a, a), b, self.select(self.fcmp(14, b, b), a, r))

    def narrow(self, v):
        """f64 -> f32, to nearest even, by integer arithmetic."""
        lit = lambda c: self.literal(c, "i64")
        b = self.bits(v)
        sign = self.i("and", self.i("lshr", b, lit(32)), lit(1 << 31))
        e = self.i("and", self.i("lshr", b, lit(52)), lit(2047))
        m = self.i("or", self.i("and", b, lit((1 << 52) - 1)), lit(1 << 52))
        low = self.i("sub", lit(897), e)                              # > 0: below the normal range of f32
        tiny = self.icmp(4, low, lit(0))
        extra = self.select(tiny, low, lit(0))
        s = self.i("add", self.select(self.icmp(2, extra, lit(30)), extra, lit(30)), lit(29))
        q = self.i("lshr", m, s)
        rest = self.i("sub", m, self.i("shl", q, s))
        half = self.i("shl", lit(1), self.i("sub", s, lit(1)))
        odd = self.i("and", q, lit(1))
        up = self.icmp(8, self.i("add", rest, odd), half)             # rest > half, or a tie on an odd quotient
        q = self.i("add", q, self.op("zext", (up,), "i64"))
        r = self.i("add", q, self.select(tiny, lit(0), self.i("shl", self.i("sub", e, lit(897)), lit(23))))
        r = self.select(self.icmp(6, r, lit(0x7F800000)), r, lit(0x7F800000))
        nan = self.i("or", lit(0x7FC00000), self.i("and", self.i("lshr", b, lit(29)), lit(0x3FFFFF)))
        r = self.i("or", self.select(self.fcmp(14, v, v), nan, r), sign)
        return self.unbits(self.op("trunc", (r,), "i32"))

    def to_int(self, v, t):
        """Truncation toward zero for every value in the range of t (anything else is poison in the source)."""
        lit, mant, bias, wide = (lambda c: self.literal(c, "i64")), *((23, 127, "f32") if v[1] == "f32" else (52, 1023, "f64"))
        b = self.bits(v)
        if wide == "f32":
            b = self.op("zext", (b,), "i64")
        e = self.i("sub", self.i("and", self.i("lshr", b, lit(mant)), lit(2 * bias + 1)), lit(bias + mant))
        m = self.i("or", self.i("and", b, lit((1 << mant) - 1)), lit(1 << mant))
        at = lambda n: self.select(self.icmp(6, n, lit(63)), n, lit(63))
        r = self.select(self.icmp(5, e, lit(0)), self.i("shl", m, at(e)), self.i("lshr", m, at(self.i("sub", lit(0), e))))
        r = self.select(self.fcmp(4, v, self.literal(0.0, v[1])), self.i("sub", lit(0), r), r)
        return self.cast("trunc", r, t)

    def poly(self, x, coefficients):
        """Horner evaluation in f64, highest coefficient last."""
        r = self.literal(coefficients[-1], "f64")
        for c in reversed(coefficients[:-1]):
            r = self.f("fadd", self.f("fmul", r, x), self.literal(c, "f64"))
        return r

    def exp64(self, x):
        """e^x for |x| <= 150: x = n ln 2 + r, |r| <= 0.35, truncation error below 1e-14."""
        lit = lambda c: self.literal(c, "f64")
        shift = lit(1.5 * 2.0 ** 52)
        k = self.f("fadd", self.f("fmul", x, lit(1 / math.log(2))), shift)
        n = self.f("fsub", k, shift)
        r = self.f("fsub", self.f("fsub", x, self.f("fmul", n, lit(_LN2_HIGH))), self.f("fmul", n, lit(_LN2 - Fraction(_LN2_HIGH))))
        return self.scaled(r, k)

    def scaled(self, r, k):
        """e^r 2^n for |r| <= 0.35; the low bits of k = n + 1.5 * 2^52 are the integer n."""
        p = self.poly(r, [1 / math.factorial(i) for i in range(13)])
        i = self.i("shl", self.i("add", self.bits(k), self.literal(1023, "i64")), self.literal(52, "i64"))
        return self.f("fmul", p, self.unbits(i))

    def log64(self, d):
        """(e, l) with ln d = e ln 2 + l, for positive finite d; l keeps full relative accuracy near d = 1."""
        lit = lambda c: self.literal(c, "f64")
        b = self.i("sub", self.bits(d), self.literal(0x3FE6A09E667F3BCD, "i64"))                 # sqrt(1/2)
        e = self.i("ashr", b, self.literal(52, "i64"))
        m = self.unbits(self.i("sub", self.bits(d), self.i("shl", e, self.literal(52, "i64"))))
        s = self.f("fdiv", self.f("fsub", m, lit(1.0)), self.f("fadd", m, lit(1.0)))             # |s| <= 0.172
        p = self.f("fmul", s, self.poly(self.f("fmul", s, s), [2 / (2 * i + 1) for i in range(12)]))
        return self.op("sitofp", (e,), "f64"), p

    def clamp(self, v, bound):
        lo, hi = self.literal(-bound, "f64"), self.literal(bound, "f64")
        return self.select(self.fcmp(2, v, hi), hi, self.select(self.fcmp(4, v, lo), lo, v))

    def circular(self, x, a, d, quarter):
        """sin(|x| + quarter pi / 2) in f64 for finite x; a = |d|, d the f64 value of x.

        From pi / 4 on, |x| = m 2^(E - 150) and P = floor(|x| 2 / pi 2^62) mod 2^64 come from the 96 bits of 2 / pi
        that matter (bits further up only add whole turns): two bits of quadrant and 62 of fraction. No such f32
        value is closer than 2^-29.9 quarter turns to a multiple of pi / 2 (checked for all of them) and P is off by at
        most 2 units, so the reduced argument has a relative error below 2^-31.
        """
        lit = lambda c: self.literal(c, "i64")
        b = self.op("zext", (self.bits(x),), "i64")
        s = self.i("sub", self.i("and", self.i("lshr", b, lit(23)), lit(255)), lit(88))
        s = self.select(self.icmp(4, s, lit(0)), s, lit(0))           # small arguments do not use this path
        m = self.i("or", self.i("and", b, lit((1 << 23) - 1)), lit(1 << 23))
        k, by = self.i("lshr", s, lit(6)), self.i("and", s, lit(63))
        back = self.i("sub", lit(63), by)
        first, second = self.icmp(0, k, lit(0)), self.icmp(0, k, lit(1))
        word = [self.select(first, lit(_TWO_OVER_PI[i]), self.select(second, lit(_TWO_OVER_PI[i + 1]), lit(_TWO_OVER_PI[i + 2])))
                for i in range(3)]
        high, low = (self.i("or", self.i("shl", p, by), self.i("lshr", self.i("lshr", q, lit(1)), back))
                     for p, q in zip(word, word[1:]))
        p = self.i("add", self.i("mul", m, high), self.i("lshr", self.i("mul", m, self.i("lshr", low, lit(32))), lit(32)))
        n = self.i("lshr", self.i("add", p, lit(1 << 61)), lit(62))
        rest = self.op("sitofp", (self.i("sub", p, self.i("shl", n, lit(62))),), "f64")
        near = self.fcmp(4, a, self.literal(0.78, "f64"))
        r = self.select(near, a, self.f("fmul", rest, self.literal(math.pi * 2.0 ** -63, "f64")))
        n = self.i("add", self.select(near, lit(0), n), lit(quarter))
        y = self.f("fmul", r, r)
        sine = self.f("fmul", r, self.poly(y, [(-1) ** i / math.factorial(2 * i + 1) for i in range(9)]))
        cosine = self.poly(y, [(-1) ** i / math.factorial(2 * i) for i in range(10)])
        v = self.select(self.icmp(1, self.i("and", n, lit(1)), lit(0)), cosine, sine)
        return self.select(self.icmp(1, self.i("and", n, lit(2)), lit(0)), self.f("fneg", v), v)

    def unsigned(self, v, t):
        """uitofp of a 64-bit integer with one rounding: from 2^63 on, half of it with a sticky bit, doubled."""
        one = self.literal(1, v[1])
        top = self.icmp(2, v, self.literal(0, v[1]))
        half = self.i("or", self.i("lshr", v, one), self.i("and", v, one))
        r = self.op("sitofp", (self.select(top, half, v),), t)
        return self.select(top, self.f("fadd", r, r), r)

    def quotient(self, n, a, b):
        """floordivsi, ceildivsi and ceildivui from the truncated quotient and its remainder."""
        u, zero = "u" if n.endswith("ui") else "s", self.literal(0, a[1])
        q, r = self.i(u + "div", a, b), self.i(u + "rem", a, b)
        off = self.icmp(1, r, zero)
        if u == "s":                                                  # the remainder has the sign of a
            off = self.i("and", off, self.icmp(2 if "floor" in n else 5, self.i("xor", a, b), zero))
        off = self.op("zext", (off,), a[1]) if a[1] != "i1" else off
        return self.i("sub" if "floor" in n else "add", q, off)

    def power(self, x, y):
        """x^y with the special cases of C's pow, for an f32 x and an f32 or signed integer y."""
        lit = lambda c: self.literal(c, "f64")
        if x[1] != "f32" or y[1] != "f32" and y[1] not in INTS:
            raise Decline(f"no host lowering for a power : ({x[1]}, {y[1]})")
        d, e = self.op("fpext", (x,), "f64"), self.op("fpext" if y[1] == "f32" else "sitofp", (y,), "f64")
        a, inf, zero, one = self.f("intr.fabs", d), lit(math.inf), lit(0.0), lit(1.0)
        k, l = self.log64(a)
        l = self.f("fadd", self.f("fmul", k, lit(math.log(2))), l)
        l = self.select(self.fcmp(1, a, inf), inf, self.select(self.fcmp(1, a, zero), lit(-math.inf), l))
        t = self.f("fmul", e, l)
        r = self.exp64(self.clamp(self.select(self.fcmp(14, t, t), zero, t), 200.0))     # 0 * inf only for |x| = 1 or y = 0
        if y[1] == "f32":
            half = self.f("fmul", e, lit(0.5))
            whole = self.fcmp(1, self.rounded(e, "trunc"), e)
            odd = self.i("and", whole, self.fcmp(6, self.rounded(half, "trunc"), half))
        else:                                                         # e may have lost the low bit of a wide y
            odd = self.cast("trunc", y, "i1")
        r = self.select(odd, self.copysign(r, d), r)
        finite = self.i("and", self.fcmp(4, d, zero), self.fcmp(4, a, inf))              # -inf acts like a large even base
        r = self.select(self.i("and", finite, self.fcmp(13, self.rounded(e, "trunc"), e)), lit(math.nan), r)
        r = self.select(self.fcmp(14, d, e), self.f("fadd", d, e), r)
        r = self.select(self.i("or", self.fcmp(1, d, one), self.fcmp(1, e, zero)), one, r)
        return self.narrow(r)

    def transcendental(self, name, x):
        lit = lambda c: self.literal(c, "f64")
        if x[1] != "f32":
            raise Decline(f"no host lowering for {name} : {x[1]}")
        d = self.op("fpext", (x,), "f64")
        nan = self.fcmp(14, d, d)
        a = self.f("intr.fabs", d)
        if name == "exp":
            c = self.select(self.fcmp(2, d, lit(100.0)), lit(100.0), self.select(self.fcmp(4, d, lit(-120.0)), lit(-120.0), d))
            r = self.exp64(self.select(nan, lit(0.0), c))             # beyond the clamps f32 gives inf and 0
        elif name == "exp2":
            c, shift = self.clamp(self.select(nan, lit(0.0), d), 200.0), lit(1.5 * 2.0 ** 52)
            k = self.f("fadd", c, shift)
            r = self.scaled(self.f("fmul", self.f("fsub", c, self.f("fsub", k, shift)), lit(math.log(2))), k)
        elif name == "rsqrt":                                         # -0 gives -inf and a negative value NaN
            r = self.f("fdiv", lit(1.0), self.f("intr.sqrt", d))
        elif name in ("sin", "cos"):
            r = self.circular(x, a, d, int(name == "cos"))
            if name == "sin":
                flip = self.i("and", self.bits(d), self.literal(1 << 63, "i64"))
                r = self.unbits(self.i("xor", self.bits(r), flip))
            r = self.select(self.fcmp(1, a, lit(math.inf)), lit(math.nan), r)
        elif name in ("log", "log2"):
            e, p = self.log64(d)
            r = self.f("fadd", e, self.f("fmul", p, lit(1 / math.log(2)))) if name == "log2" \
                else self.f("fadd", self.f("fmul", e, lit(math.log(2))), p)
            r = self.select(self.fcmp(1, d, lit(math.inf)), d, r)
            r = self.select(self.fcmp(1, d, lit(0.0)), lit(-math.inf), r)
            r = self.select(self.fcmp(4, d, lit(0.0)), lit(math.nan), r)
        elif name == "tanh":
            y, q = self.f("fmul", d, d), lit(15.0)
            for c in (13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0):           # Lambert's continued fraction, |x| <= 1/2
                q = self.f("fadd", lit(c), self.f("fdiv", y, q))
            c = self.select(self.fcmp(4, a, lit(20.0)), a, lit(20.0))
            t = self.exp64(self.f("fmul", lit(-2.0), c))
            t = self.f("fdiv", self.f("fsub", lit(1.0), t), self.f("fadd", lit(1.0), t))
            r = self.select(self.fcmp(4, a, lit(0.5)), self.f("fdiv", d, q), self.copysign(t, d))
        elif name == "erf":                                           # Maclaurin series for |x| <= 4
            c = self.select(self.fcmp(4, a, lit(4.0)), a, lit(4.0))   # erf(4) rounds to 1 in f32
            y = self.f("fmul", c, c)
            r = self.poly(y, [2 / math.sqrt(math.pi) * (-1) ** i / math.factorial(i) / (2 * i + 1) for i in range(68)])
            r = self.copysign(self.f("fmul", c, r), d)
        return self.narrow(self.select(nan, d, r))




def _two_over_pi(bits):
    """floor(2 / pi 2^bits), with pi from Machin's formula in integers."""
    one = 1 << bits + 64

    def arctan(q):
        term, total, k = one // q, 0, 0
        while term:
            total += (-1) ** k * (term // (2 * k + 1))
            term, k = term // (q * q), k + 1
        return total
    pi = 4 * (4 * arctan(5) - arctan(239))
    return (one << bits + 1) // pi


_BITS = _two_over_pi(256)
_LN2 = Fraction("0.693147180559945309417232121458176568075500134360255254120680009")
# 2 / pi behind 64 zero bits, as five 64-bit words
_TWO_OVER_PI = [0] + [_BITS >> 64 * i & (1 << 64) - 1 for i in (3, 2, 1, 0)]
_LN2_HIGH = round(_LN2 * 2 ** 32) / 2.0 ** 32      # 32 bits: n * _LN2_HIGH is exact for |n| < 2^20


class _Body:
    """Translation of one scalar region."""

    def __init__(self, code, env, dims, captured, ivs):
        self.c, self.env, self.dims, self.captured, self.ivs = code, env, dims, captured, ivs

    def value(self, v):
        if v not in self.env:
            t = _type(v.type) if v in self.captured or getattr(v.owner, "name", "") == "arith.constant" else None
            if t is None:
                raise Decline(f"no host lowering for a body reading an outer value of type {v.type}")
            held = self.captured.get(v)
            if held is not None and not hasattr(held, "value"):       # a scalar in memory
                tensor, offset, _ = _place(held)
                return self.c.load((self.c.p.expr(tensor.base + offset * tensor.esize, self.ivs), "i64"), t)
            x = None if held is None else held.value
            self.env[v] = self.c.literal(v.owner.properties["value"].value.data if held is None else x, t)
        return self.env[v]

    def run(self, block):
        """Translate the operations of a block; returns the values its terminator yields."""
        for op in block.ops:
            if op.name in ("linalg.yield", "scf.yield"):
                return [self.value(o) for o in op.operands]
            r = self.step(op)
            if r is not None:
                self.env.update(zip(op.results, r if isinstance(r, list) else [r]))
        return []

    def step(self, op):
        c, n = self.c, op.name
        get = lambda key: op.properties.get(key, op.attributes.get(key))
        if n == "scf.for":
            low, high, step, *inits = [self.value(o) for o in op.operands]

            def body(iv, carried):
                block = op.regions[0].block
                self.env.update(zip(block.args, (iv, *carried)))
                return self.run(block)
            return c.loop(low, high, step, inits, body)
        if n == "scf.if":
            return self.branches(op)
        if n == "tensor.extract":
            return self.extract(op)
        if len(op.results) != 1:
            raise Decline(f"no host lowering for {_typed(op)}")
        t = _type(op.results[0].type)
        if n == "arith.constant":
            return c.literal(get("value").value.data, t)
        if n == "linalg.index":
            return self.dims[get("dim").value.data]
        a = [self.value(o) for o in op.operands]
        s = a[0][1] if a else None
        if n in _FLOAT2:
            return c.f(_FLOAT2[n], *a)
        if n in _INT2:
            return c.i(_INT2[n], *a)
        if n in ("arith.floordivsi", "arith.ceildivsi", "arith.ceildivui"):
            return c.quotient(n, *a)
        if n == "math.absi":
            zero = c.literal(0, s)
            return c.select(c.icmp(2, a[0], zero), c.i("sub", zero, a[0]), a[0])
        if n in _PICK:
            return c.select(c.icmp(_PICK[n], *a), *a)
        if n == "arith.cmpf":
            return c.fcmp(get("predicate").value.data, *a)
        if n == "arith.cmpi":
            return c.icmp(get("predicate").value.data, *a)
        if n == "arith.select":
            return c.select(*a)
        if n == "arith.bitcast":
            return a[0] if LLVM[s] == LLVM[t] else c.op("bitcast", a, t)
        if n == "arith.negf":
            return c.f("fneg", *a)
        if n in ("math.fma", "math.sqrt", "math.absf"):
            return c.f({"math.fma": "intr.fma", "math.sqrt": "intr.sqrt", "math.absf": "intr.fabs"}[n], *a)
        if n in ("arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf"):
            return c.extremum(*a, "max" in n, n.endswith("imumf"))
        if n in ("math.roundeven", "math.floor", "math.ceil", "math.trunc", "math.round"):
            return c.rounded(a[0], n[5:])
        if n == "arith.sitofp":
            return c.op("sitofp", a, t)
        if n == "arith.uitofp" and INTS[s] < 64:                      # exact in i64, then one rounding
            return c.op("sitofp", (c.op("zext", a, "i64"),), t)
        if n == "arith.uitofp":
            return c.unsigned(a[0], t)
        if n in ("arith.fptosi", "arith.fptoui"):
            return c.to_int(a[0], t)
        if n == "arith.extf" and (s, t) == ("f32", "f64"):
            return c.op("fpext", a, t)
        if n == "arith.truncf" and (s, t) == ("f64", "f32"):
            return c.narrow(a[0])
        if n in ("arith.extsi", "arith.extui", "arith.trunci"):
            return c.cast({"arith.extsi": "sext", "arith.extui": "zext", "arith.trunci": "trunc"}[n], a[0], t)
        if n in ("arith.index_cast", "arith.index_castui"):
            return c.cast("trunc" if INTS[t] < INTS[s] else "zext" if n.endswith("ui") else "sext", a[0], t)
        if n in ("math.powf", "math.fpowi"):
            return c.power(*a)
        if n in APPROXIMATED:
            return c.transcendental(n[5:], a[0])
        raise Decline(f"no host lowering for {_typed(op)}")

    def branches(self, op):
        c, p = self.c, self.c.p
        p.nb += 1
        n, out = p.nb, [(p.v(), _type(r.type)) for r in op.results]
        yes, no, after = f"^then{n}", f"^else{n}", f"^join{n}"
        other = len(op.regions) > 1 and bool(op.regions[1].blocks)
        c.cond_branch(self.value(op.operands[0]), yes, no if other else after)
        for label, region in ((yes, op.regions[0]), (no, op.regions[1]))[:2 if other else 1]:
            c.label(label)
            c.branch(after, self.run(region.block))
        c.label(after, out)
        return out

    def extract(self, op):
        c, held, t = self.c, self.captured.get(op.operands[0]), _type(op.results[0].type)
        if held is None:
            raise Decline(f"no host lowering for {_typed(op)} of a tensor that is not captured")
        if hasattr(held, "value"):
            return c.literal(held.value, t)
        tensor, offset, strides = _place(held)
        at = (c.p.expr(tensor.base + offset * tensor.esize, self.ivs), "i64")
        for o, stride in zip(op.operands[1:], strides):
            if stride:
                at = c.i("add", at, c.i("mul", self.value(o), (c.p.const(stride * tensor.esize), "i64")))
        return c.load(at, t)


def _place(x):
    """(tensor, element offset, element strides) of a dense Tensor or an Access."""
    if hasattr(x, "tensor"):
        return x.tensor, x.offset, x.strides
    strides, s = [], 1
    for d in reversed(x.shape):
        strides.append(s)
        s *= d
    return x, 0, tuple(reversed(strides))


class _Nest:
    """A loop nest over the extents `ext`; subclasses print the loops in `body`."""

    def __init__(self, ext, refs):
        self.key, self.ext, self.instructions = next(_IDS), tuple(ext), 1
        self.refs = list(dict.fromkeys((_place(x)[0].base.base, how) for x, how in refs
                                       if hasattr(x, "base") or hasattr(x, "tensor")))

    # ---- addresses
    def address(self, code, x, m, ivs):
        """The byte address of x[m(i)] as an i64."""
        tensor, offset, strides = _place(x)
        e = tensor.base + offset * tensor.esize
        for (c, terms), s in zip(m, strides):
            e = e + Expr(c * s * tensor.esize, {(self.key, d): q * s * tensor.esize for d, q in terms.items() if q * s and self.ext[d] > 1})
        return (code.p.expr(e, ivs), "i64")

    def read(self, code, x, m, t, ivs):
        if hasattr(x, "value"):
            return code.literal(x.value, t)
        return code.load(self.address(code, x, m, ivs), t)

    def nest(self, code, dims, ivs, carried, body):
        """Loops over `dims` around body(ivs, carried), which returns the carried values."""
        if not dims:
            return body(ivs, carried)
        d, rest = dims[0], dims[1:]
        if self.ext[d] == 1:
            return self.nest(code, rest, {**ivs, (self.key, d): code.p.const(0)}, carried, body)
        const = lambda v: (code.p.const(v), "i64")
        return code.loop(const(0), const(self.ext[d]), const(1), carried,
                         lambda iv, c: self.nest(code, rest, {**ivs, (self.key, d): iv[0]}, c, body))

    def print_llvm(self, printer, ivs):
        code, start = _Code(printer), len(printer.out)
        self.body(code, ivs)
        printer.out[start:start] = code.literal_lines()
        self.instructions = max(code.size, 1)


class HostNest(_Nest):
    """One structured operation: a scalar body under indexing maps."""

    def __init__(self, op, maps, iterators, extents, inputs, inits, outs, captured):
        self.reads = [bool(list(a.uses)) for a in op.regions[0].block.args]
        self.op, self.maps, self.its = op, maps, iterators
        self.inputs, self.inits, self.outs, self.captured = inputs, inits, outs, captured
        self.block, self.nin = op.regions[0].block, len(inputs)
        parallel = {d for d, i in enumerate(iterators) if i == "parallel"}
        # Each parallel dimension indexes every result on its own: one element is one run of the reduction loops,
        # so it can be carried in registers. Otherwise the results live in memory and the loops keep the source order.
        self.carried = all(sorted(d for _, t in m for d in t) == sorted(parallel) and all(c == 0 and set(t.values()) <= {1}
                                                                                          for c, t in m) for m in maps[self.nin:])
        self.order = sorted(parallel) + [d for d in range(len(iterators)) if d not in parallel] if self.carried \
            else list(range(len(iterators)))
        for i, (x, r) in enumerate(zip(inits, self.reads[self.nin:])):
            if not hasattr(x, "tensor") and not hasattr(x, "value") and (r or len(parallel) < len(iterators)):
                raise Decline(f"no host lowering for {op.name} accumulating into the undefined result {i}")
        seeded = not self.carried or len(parallel) < len(iterators)
        used = [x for x, r in zip(inputs, self.reads) if r] + [x for x, r in zip(inits, self.reads[self.nin:]) if r or seeded]
        super().__init__(extents, [(x, "r") for x in [*used, *captured.values()]] + [(x, "w") for x in outs])

    def body(self, code, ivs):
        if 0 not in self.ext or self.carried and 0 not in [self.ext[d] for d in self.order if self.its[d] == "parallel"]:
            self.carried_nest(code, ivs) if self.carried else self.memory_nest(code, ivs)
        elif not self.carried:
            self.initialize(code, ivs)

    def scalars(self, code, ivs, accumulators):
        """One evaluation of the body; accumulators: a value per result, or None where the body does not read it."""
        args = self.block.args
        env = {a: self.read(code, x, m, _type(a.type), ivs)
               for a, x, m, r in zip(args, self.inputs, self.maps, self.reads) if r}
        env.update((a, v) for a, v in zip(args[self.nin:], accumulators) if v is not None)
        dims = {d: (ivs[self.key, d], "index") for d in range(len(self.ext))}
        return _Body(code, env, dims, self.captured, ivs).run(self.block)

    def carried_nest(self, code, ivs):
        inner = [d for d in self.order if self.its[d] != "parallel"]
        outs, types = list(zip(self.outs, self.maps[self.nin:])), [_type(a.type) for a in self.block.args[self.nin:]]

        def element(ivs, _):
            first = [self.read(code, x, m, t, ivs) if r or inner else None
                     for x, m, t, r in zip(self.inits, self.maps[self.nin:], types, self.reads[self.nin:])]
            last = self.nest(code, inner, ivs, first, lambda ivs, acc: self.scalars(code, ivs, acc))
            for v, (x, m) in zip(last, outs):
                code.store(v, self.address(code, x, m, ivs))
            return []
        self.nest(code, [d for d in self.order if self.its[d] == "parallel"], ivs, [], element)

    def initialize(self, code, ivs):
        """outs = inits, elementwise over each result's own shape."""
        for x, out, a in zip(self.inits, self.outs, self.block.args[self.nin:]):
            if not hasattr(x, "tensor") and not hasattr(x, "value"):
                continue
            keep, self.ext = self.ext, tuple(out.shape)
            same = [(0, {d: 1}) for d in range(len(out.shape))]
            t = _type(a.type)

            def copy(ivs, _):
                code.store(self.read(code, x, same, t, ivs), self.address(code, out, same, ivs))
                return []
            if 0 not in self.ext:
                self.nest(code, list(range(len(self.ext))), ivs, [], copy)
            self.ext = keep

    def memory_nest(self, code, ivs):
        self.initialize(code, ivs)
        maps, types = self.maps[self.nin:], [_type(a.type) for a in self.block.args[self.nin:]]

        def element(ivs, _):
            acc = [self.read(code, x, m, t, ivs) if r else None for x, m, t, r in zip(self.outs, maps, types, self.reads[self.nin:])]
            for v, x, m in zip(self.scalars(code, ivs, acc), self.outs, maps):
                code.store(v, self.address(code, x, m, ivs))
            return []
        self.nest(code, self.order, ivs, [], element)


def _shape(op, operands, maps, rank):
    ext = [None] * rank
    for o, m in zip(operands, maps):
        for size, (c, t) in zip(o.type.get_shape(), m):
            if c == 0 and len(t) == 1 and set(t.values()) == {1} and size >= 0:
                ext[next(iter(t))] = size
    if None in ext or any(s < 0 for o in operands for s in o.type.get_shape()):
        raise Decline(f"no host lowering for {op.name} with a loop bound that no operand extent gives: "
                      f"{', '.join(str(o.type) for o in operands)}")
    return tuple(ext)


def emit(ctx, op, inputs, inits, outs, captured, maps=None, its=None):
    """Append one HostNest computing `op` to the kernel; raises Decline (typed) before anything is appended.

    inputs: per `ins` operand a Splat or Access, before its indexing map. inits: per result a Splat, Access or
    Undefined. outs: per result a dense Tensor, written completely; it may alias no operand. captured: {SSA value:
    Tensor, Access or Splat} for tensors the body extracts from and scalars defined outside it. maps, its: the
    indexing maps (as lower_linalg._maps gives them) and iterator types of a named operation.
    """
    name = op.op_name.data if op.name == "builtin.unregistered" else op.name
    operands = [o for o in op.operands if hasattr(o.type, "get_shape")]
    if maps is not None:
        pass
    elif op.name == "linalg.generic":
        from .lower_linalg import _maps
        maps = _maps(op)
        its = [str(getattr(i.data, "value", i.data)) for i in op.iterator_types.data]
    elif op.name == "linalg.reduce":
        rank, drop = len(operands[0].type.get_shape()), set(op.dimensions.get_values())
        full = [(0, {d: 1}) for d in range(rank)]
        maps = [full] * len(inputs) + [[full[d] for d in range(rank) if d not in drop]] * len(outs)
        its = ["reduction" if d in drop else "parallel" for d in range(rank)]
    else:
        raise Decline(f"no host lowering for {name}")
    if len(operands) != len(op.operands) or len(operands) != len(inputs) + len(inits) or len(outs) != len(inits) \
            or any(i not in ("parallel", "reduction") for i in its) or len(op.regions) != 1 \
            or len(op.regions[0].blocks) != 1 or len(op.regions[0].block.args) != len(operands):
        raise Decline(f"no host lowering for {name} : ({', '.join(str(o.type) for o in op.operands)})")
    return _append(ctx, HostNest(op, maps, its, _shape(op, operands, maps, len(its)), list(inputs), list(inits), list(outs),
                                 dict(captured)))


def _append(ctx, node):
    """Print the node once for its typed declines and its size, then schedule it."""
    trial = _Printer(ctx.k, 0)
    trial.bases = defaultdict(lambda: "%base")
    node.print_llvm(trial, defaultdict(lambda: "%outer"))
    ctx.k._cur.append(node)
    return node


# ---- quantization boundaries ----------------------------------------------------------------------------------------
class ElementNest(_Nest):
    """out[i] = work(code, src[i], column) for every element; `work` returns the stored value.

    column: None, or a function (code, address of the entry's index) -> values, evaluated once per entry of the last
    dimension, whose loop is then the outermost one.
    """

    def __init__(self, out, src, work, column=None, table=None):
        tensor, offset, strides = _place(src)
        shape = list(out.shape)
        if tuple(getattr(src, "shape", ())) != tuple(shape):
            raise Decline(f"no host lowering for {src.dtype}{list(src.shape)} -> {out.dtype}{list(shape)}")
        # neighbouring loops over consecutive elements of both operands are one loop (the column loop stays apart)
        ext, pitch, unit = [], [], []
        for d, (e, s, u) in enumerate(zip(shape, strides, _place(out)[2])):
            if e == 1 and not (column and d == len(shape) - 1):
                continue
            if ext and pitch[-1] == s * e and unit[-1] == u * e and not (column and d == len(shape) - 1):
                ext[-1], pitch[-1], unit[-1] = ext[-1] * e, s, u
            else:
                ext.append(e), pitch.append(s), unit.append(u)
        super().__init__(ext, [(src, "r")] + ([(table, "r")] if table is not None else []) + [(out, "w")])
        self.src, self.out, self.work, self.column = (tensor, offset, pitch), (out, unit), work, column

    def element(self, tensor, offset, strides):
        e = tensor.base + offset * tensor.esize
        return e + Expr(0, {(self.key, d): s * tensor.esize for d, s in enumerate(strides) if s and self.ext[d] > 1})

    def body(self, code, ivs):
        dims, last = list(range(len(self.ext))), len(self.ext) - 1
        (tensor, offset, pitch), (out, unit) = self.src, self.out

        def element(ivs, held):
            v = code.load((code.p.expr(self.element(tensor, offset, pitch), ivs), "i64"), tensor.dtype)
            code.store(self.work(code, v, held), (code.p.expr(self.element(out, 0, unit), ivs), "i64"))
            return []

        def per_column(ivs, _):
            held = self.column(code, lambda e: (code.p.expr(e, ivs), "i64"), Expr(0, {(self.key, last): 1} if self.ext[last] > 1 else {}))
            return self.nest(code, dims[:-1], ivs, [], lambda ivs, _: element(ivs, held))
        if 0 in self.ext:
            return
        if self.column:
            self.nest(code, [last], ivs, [], per_column)
        else:
            self.nest(code, dims, ivs, [], lambda ivs, _: element(ivs, None))


def _dyadic(q):
    """(odd integer part, exponent) of a dyadic rational, or None."""
    if q.denominator & q.denominator - 1:
        return None
    if q == 0:
        return 0, 0
    n, low = q.numerator, (q.numerator & -q.numerator).bit_length() - 1
    return n >> low, low - q.denominator.bit_length() + 1


def _storage(name, out, src, sources, result):
    if src.dtype not in sources or out.dtype != result:
        raise Decline(f"no host lowering for {name} : {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)}")


def emit_quantize(ctx, out, src, scale, zero_point=0, qmin=-128, qmax=127):
    """out = clamp(RNE(src / scale) + zero_point, qmin, qmax), f32 -> i8, exact for every word; NaN gives 0.

    With scale = N / D and D odd, x / scale < m + 1/2 iff x D < (m + 1/2) N, and both sides are exact in f64: x D has at
    most 24 + 29 bits and (m + 1/2) N at most 10 + 43. m = RNE(x D (1 / N) - 1/2), with a relative error of 2^-51, is
    floor(x / scale) except next to an integer, where it may be one less; there the comparison is far from a tie and
    gives the same result. x is first clamped to the values of the end codes, which bounds m and saturates infinities.
    """
    _storage("quantize_per_tensor", out, src, ("f32",), "i8")
    scale = Fraction(scale)
    if not -128 <= qmin <= qmax <= 127 or not -128 <= zero_point <= 127 or scale <= 0:
        raise Decline(f"no host lowering for quantize_per_tensor by {scale}, zero point {zero_point}, range [{qmin}, {qmax}]")
    odd = scale.denominator // (scale.denominator & -scale.denominator)
    n, e = _dyadic(scale * odd)
    if odd.bit_length() > 29 or n.bit_length() > 43 or not -800 < e < 800:
        raise Decline(f"no host lowering for quantize_per_tensor by the scale {scale}: beyond exact f64 comparison")
    unit = math.ldexp(n, e)

    def work(c, x, _):
        lit, whole = (lambda v: c.literal(v, "f64")), (lambda v: c.literal(v, "i64"))
        d = c.op("fpext", (x,), "f64")
        nan = c.fcmp(14, d, d)
        if odd > 1:
            d = c.f("fmul", d, lit(odd))
        low, high = lit((qmin - zero_point) * unit), lit((qmax - zero_point) * unit)
        d = c.select(c.fcmp(4, d, low), low, d)
        d = c.select(c.fcmp(2, d, high), high, d)
        shift, half = lit(1.5 * 2.0 ** 52), lit(0.5)
        k = c.f("fadd", c.f("fsub", c.f("fmul", d, lit(1 / unit)), half), shift)      # the low bits of k are m
        tie = c.f("fmul", c.f("fadd", c.f("fsub", k, shift), half), lit(unit))
        m = c.i("sub", c.bits(k), whole(int(np.float64(1.5 * 2.0 ** 52).view(np.int64)) - zero_point))   # m + zero point
        above = c.op("zext", (c.fcmp(2, d, tie),), "i64")
        on = c.op("zext", (c.fcmp(1, d, tie),), "i64")
        parity = m if zero_point % 2 == 0 else c.i("add", m, whole(1))
        q = c.i("add", c.i("add", m, above), c.i("and", on, parity))                  # a tie goes to the even neighbour
        return c.op("trunc", (c.select(nan, whole(0), q),), "i8")
    return _append(ctx, ElementNest(out, src, work))


def emit_dequantize(ctx, out, src, scale, zero_point=0):
    """out = RN32(RN32(scale) * (src - zero_point)), i8 or i32 -> f32, one rounding."""
    from .scalarfn import f32_value, round_f32
    _storage("dequantize_per_tensor", out, src, ("i8", "i32"), "f32")
    s = f32_value(round_f32(Fraction(scale)))
    if s is None or s <= 0 or not -2 ** 31 <= zero_point < 2 ** 31:
        raise Decline(f"no host lowering for dequantize_per_tensor by {scale}, zero point {zero_point}")
    if src.dtype == "i32" or abs(zero_point) > 1 << 23:
        return _append(ctx, ElementNest(out, src, _scaling(s, 33, zero_point)))

    def work(c, q, _):                                                # q - zp is exact in f32: one rounding
        v = c.op("sext", (q,), "i32")
        if zero_point:
            v = c.i("sub", v, c.literal(zero_point, "i32"))
        return c.f("fmul", c.op("sitofp", (v,), "f32"), c.literal(np.uint32(round_f32(s)), "f32"))
    return _append(ctx, ElementNest(out, src, work))


def _split(factor, bits, size):
    """(high, low, k, e): factor = (high 2^k + low) 2^(e - k), 0 <= low < 2^k, for an integer v with |v| <= 2^(bits - 1).

    `size` is the common bit length of the integer factors. |v high| < 2^62, and high has at least 30 bits when low is
    not zero, so floor(v factor) with a sticky bit rounds like the exact product.
    """
    n, e = _dyadic(factor)
    pad = size - abs(n).bit_length() if n else 0
    n, e, k = n << pad, e - pad, max(0, size + bits - 1 - 62)
    if k > 64 - bits:
        raise Decline(f"no host lowering for an exact readout by {factor}: {size} significant bits")
    return n >> k, n & (1 << k) - 1, k, e + k


def _power(e, factor):
    """2^e as an f32 word; results by `factor` must be normal or overflow, so that this last product is exact."""
    if factor and not (abs(factor) >= Fraction(1, 2 ** 126) and -149 <= e <= 127):
        raise Decline(f"no host lowering for an exact readout by {factor}: results outside the normal f32 range")
    return np.uint32(np.float32(math.ldexp(1.0, e if factor else 0)).view(np.uint32))


def _scaled(c, v, high, low, k, power):
    """RN32(v (high 2^k + low) 2^e) for an i64 v: floor((v high 2^k + v low) / 2^k), odd when inexact, converted once."""
    r = c.i("mul", v, high)
    if low is not None:
        p = c.i("mul", v, low)
        rest = c.icmp(1, c.i("and", p, c.literal((1 << k) - 1, "i64")), c.literal(0, "i64"))
        r = c.i("or", c.i("add", r, c.i("ashr", p, c.literal(k, "i64"))), c.op("zext", (rest,), "i64"))
    return c.f("fmul", c.op("sitofp", (r,), "f32"), power)


def _scaling(factor, bits, offset=0):
    high, low, k, e = _split(factor, bits, abs(_dyadic(factor)[0]).bit_length())
    power = _power(e, factor)

    def work(c, x, _):
        v = c.op("sext", (x,), "i64")
        if offset:
            v = c.i("sub", v, c.literal(offset, "i64"))
        return _scaled(c, v, c.literal(high, "i64"), c.literal(low, "i64") if low else None, k, c.literal(power, "f32"))
    return work


def emit_readout(ctx, out, src, scales):
    """out = RN32(src * scale), i32 -> f32, one rounding; `scales` holds one dyadic rational, or one per last index."""
    _storage("an exact readout", out, src, ("i32",), "f32")
    scales = [Fraction(s) for s in (scales if isinstance(scales, (list, tuple)) else [scales])]
    if any(_dyadic(s) is None for s in scales) or len(scales) != 1 and (not out.shape or len(scales) != out.shape[-1]):
        raise Decline(f"no host lowering for an exact readout {list(out.shape)} by {len(scales)} scales, the first {scales[:1]}")
    if len(set(scales)) == 1:
        return _append(ctx, ElementNest(out, src, _scaling(scales[0], 32)))
    size = max(abs(_dyadic(s)[0]).bit_length() for s in scales)
    parts = [_split(s, 32, size) for s in scales]
    k = parts[0][2]
    powers = [_power(e, s) for (*_, e), s in zip(parts, scales)]
    table = ctx.literal(np.array([(h, l, int(p)) for (h, l, _, _), p in zip(parts, powers)], np.int64), "i64")

    def column(c, address, j):
        """The factor of column j, read once per column."""
        field = lambda i: table.base + j * 24 + 8 * i
        high, low = c.load(address(field(0)), "i64"), c.load(address(field(1)), "i64") if k else None
        return high, low, c.load(address(field(2)), "f32")

    def work(c, x, held):
        high, low, power = held
        return _scaled(c, c.op("sext", (x,), "i64"), high, low, k, power)
    return _append(ctx, ElementNest(out, src, work, column, table))


def readout_scales(block, arg_index, literals, columns=None):
    """The scales of an exact integer readout body i32 -> f32, RN32(x * scale) with one rounding: a list with one
    Fraction, or with one per column when `columns` ({argument: one literal per last index}) is given. None when the
    body is not one. The claim is checked on ties, binades and extremes of every scale, not taken from the text."""
    from . import scalarfn as sf
    try:
        if columns:
            fn = sf.from_body_columns(block, arg_index, literals, columns)
            scales, exact, evaluate = fn.scales, fn.exact, fn.evaluate
        else:
            fn = sf.from_body(block, arg_index, literals)
            if (fn.in_type, fn.out_type) != ("i32", "f32") or fn.regions or not fn.forms or fn.forms[0].B != 0:
                return None
            scales, exact, evaluate = [fn.forms[0].A], fn.forms[0].exact, lambda x, _: fn.evaluate(x)
    except Decline:
        return None
    if not exact or any(_dyadic(s) is None for s in scales):
        return None
    ties = {s: sf.tie_inputs(s, max(4, 400 // len(scales))) if s else sf.PROBES[:0] for s in dict.fromkeys(scales)}
    x = np.concatenate([ties[s] for s in scales] + [sf.PROBES])
    j = np.concatenate([np.full(len(ties[s]), i) for i, s in enumerate(scales)] + [np.arange(len(sf.PROBES)) % len(scales)])
    if any(sf.round_f32(scales[c] * int(v)) != int(w) for v, c, w in zip(x, j, evaluate(x, j))):
        return None
    return scales
