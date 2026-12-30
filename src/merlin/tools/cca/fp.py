"""IEEE-754 binary32/binary64 arithmetic with RISC-V rounding modes, NaN rules and conversions.

Finite results are computed exactly as fractions and rounded once to the destination format, so
every rounding mode is honoured without double rounding. Registers hold raw bits; binary32 values
are NaN-boxed in 64-bit registers as RISC-V requires.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from fractions import Fraction

FORMATS = {0: (8, 23), 1: (11, 52)}  # fmt field -> (exponent bits, fraction bits)
CANONICAL_NAN = {0: 0x7FC00000, 1: 0x7FF8000000000000}
RNE, RTZ, RDN, RUP, RMM = 0, 1, 2, 3, 4


def width(fmt: int) -> int:
    e, f = FORMATS[fmt]
    return 1 + e + f


def box(fmt: int, bits: int) -> int:
    return bits | 0xFFFFFFFF00000000 if fmt == 0 else bits


def unbox(fmt: int, raw: int) -> int:
    if fmt == 0:
        return raw & 0xFFFFFFFF if raw >> 32 == 0xFFFFFFFF else CANONICAL_NAN[0]
    return raw


def to_float(fmt: int, bits: int) -> float:
    wire, storage = ("<f", "<I") if fmt == 0 else ("<d", "<Q")
    value: float = struct.unpack(wire, struct.pack(storage, bits))[0]
    return value


def is_nan(fmt: int, bits: int) -> bool:
    return math.isnan(to_float(fmt, bits))


def is_signaling(fmt: int, bits: int) -> bool:
    _, f = FORMATS[fmt]
    return is_nan(fmt, bits) and not (bits >> (f - 1)) & 1


def _special(fmt: int, value: float) -> int:
    """Bits of an infinity, a zero or a NaN (canonical)."""
    if math.isnan(value):
        return CANONICAL_NAN[fmt]
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    e, f = FORMATS[fmt]
    return (sign << (e + f)) | (((1 << e) - 1) << f if math.isinf(value) else 0)


def round_fraction(fmt: int, value: Fraction, rm: int, negative_zero: bool = False) -> int:
    """Round an exact value to the format's bits."""
    e_bits, f_bits = FORMATS[fmt]
    bias = (1 << (e_bits - 1)) - 1
    if value == 0:
        return (1 << (e_bits + f_bits)) if negative_zero else 0
    sign = 1 if value < 0 else 0
    mag = -value if sign else value
    exp = mag.numerator.bit_length() - mag.denominator.bit_length()
    if Fraction(2) ** exp > mag:
        exp -= 1
    exp = max(exp, 1 - bias)  # subnormals share the minimum exponent
    scaled = mag / Fraction(2) ** (exp - f_bits)  # significand with f_bits fraction bits
    q, r = divmod(scaled.numerator, scaled.denominator)
    rem = Fraction(r, scaled.denominator)
    up = {RNE: rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q & 1), RTZ: False,
          RDN: rem > 0 and sign == 1, RUP: rem > 0 and sign == 0, RMM: rem >= Fraction(1, 2)}[rm]
    q += int(up)
    if q >> (f_bits + 1):  # carried into the next binade
        q >>= 1
        exp += 1
    if exp > bias:  # overflow
        to_inf = rm in (RNE, RMM) or (rm == RUP and not sign) or (rm == RDN and sign)
        mag_bits = (((1 << e_bits) - 1) << f_bits) if to_inf else ((((1 << e_bits) - 2) << f_bits) | ((1 << f_bits) - 1))
        return (sign << (e_bits + f_bits)) | mag_bits
    biased = exp + bias if q >> f_bits else 0
    return (sign << (e_bits + f_bits)) | (biased << f_bits) | (q & ((1 << f_bits) - 1))


def exact(fmt: int, bits: int) -> Fraction | None:
    value = to_float(fmt, bits)
    return Fraction(value) if math.isfinite(value) else None


def arith(op: str, fmt: int, a: int, b: int, rm: int, c: int | None = None) -> int:
    """add, sub, mul, div, sqrt, and the fused forms madd, msub, nmsub, nmadd (a*b±c)."""
    fa, fb = to_float(fmt, a), to_float(fmt, b)
    fc = to_float(fmt, c) if c is not None else 0.0
    xa, xb, xc = exact(fmt, a), exact(fmt, b), exact(fmt, c) if c is not None else Fraction(0)
    if op == "sqrt":
        if math.isnan(fa) or fa < 0:
            return CANONICAL_NAN[fmt]
        if math.isinf(fa) or fa == 0:
            return _special(fmt, fa)
        assert xa is not None
        return _sqrt_rounded(fmt, xa, rm)
    if xa is None or xb is None or xc is None:
        with_float: dict[str, Callable[[], float]] = {
            "add": lambda: fa + fb, "sub": lambda: fa - fb, "mul": lambda: fa * fb,
            "div": lambda: fa / fb if fb else math.copysign(math.inf, fa) * math.copysign(1, fb) if fa else math.nan,
            "madd": lambda: fa * fb + fc, "msub": lambda: fa * fb - fc,
            "nmsub": lambda: -(fa * fb) + fc, "nmadd": lambda: -(fa * fb) - fc,
        }
        try:
            return _special(fmt, with_float[op]())
        except (ZeroDivisionError, OverflowError):
            return CANONICAL_NAN[fmt]
    if op == "div" and xb == 0:
        if xa == 0:
            return CANONICAL_NAN[fmt]
        return _special(fmt, math.copysign(math.inf, fa) * math.copysign(1.0, fb))
    value = {"add": lambda: xa + xb, "sub": lambda: xa - xb, "mul": lambda: xa * xb, "div": lambda: xa / xb,
             "madd": lambda: xa * xb + xc, "msub": lambda: xa * xb - xc,
             "nmsub": lambda: -(xa * xb) + xc, "nmadd": lambda: -(xa * xb) - xc}[op]()
    if value == 0:
        signs = {"add": (fa, fb), "sub": (fa, -fb), "madd": (fa * fb, fc), "msub": (fa * fb, -fc),
                 "nmsub": (-(fa * fb), fc), "nmadd": (-(fa * fb), -fc)}.get(op)
        if signs is None:  # mul, div: sign is the xor of the operand signs
            negative = (math.copysign(1, fa) < 0) != (math.copysign(1, fb) < 0)
        else:
            x, y = signs
            same = (math.copysign(1, x) < 0) == (math.copysign(1, y) < 0)
            negative = (math.copysign(1, x) < 0) if same and x == 0 and y == 0 else rm == RDN
        return round_fraction(fmt, value, rm, negative_zero=negative)
    return round_fraction(fmt, value, rm)


def binary_status(op: str, fmt: int, a: int, b: int, rm: int) -> tuple[int, int]:
    """Return the raw result and accrued exception bits for add, subtract or multiply.

    Tininess is tested after rounding with unrestricted exponent range.
    """
    if op not in ("add", "sub", "mul"):
        raise ValueError("unknown binary status operation")
    invalid, overflow, underflow, inexact = 16, 4, 2, 1
    bits = arith(op, fmt, a, b, rm)
    left, right = exact(fmt, a), exact(fmt, b)
    if left is None or right is None:
        signal = is_signaling(fmt, a) or is_signaling(fmt, b)
        undefined = is_nan(fmt, bits) and not (is_nan(fmt, a) or is_nan(fmt, b))
        return bits, invalid if signal or undefined else 0
    value = left * right if op == "mul" else left + right if op == "add" else left - right
    rounded = exact(fmt, bits)
    if value == rounded:
        return bits, 0
    exponent, _ = FORMATS[fmt]
    bias = (1 << (exponent - 1)) - 1
    if rounded is None or abs(value) >= 1 << (bias + 1):
        return bits, overflow | inexact
    minimum = Fraction(2) ** (1 - bias)
    if abs(value) < minimum:
        # One binade of headroom retains the bit lost at the normal boundary.
        shifted = exact(fmt, round_fraction(fmt, value * 2, rm))
        if shifted is not None and abs(shifted) < minimum * 2:
            return bits, underflow | inexact
    return bits, inexact


def _sqrt_rounded(fmt: int, x: Fraction, rm: int) -> int:
    """Square root rounded once, by bracketing the exact root between adjacent values."""
    base = round_fraction(fmt, Fraction(math.sqrt(float(x))), RTZ)
    for candidate in (base - 1, base, base + 1):
        v, nxt = exact(fmt, candidate), exact(fmt, candidate + 1)
        if v is None or nxt is None or not (v * v <= x < nxt * nxt):
            continue
        if v * v == x:
            return candidate
        mid = (v + nxt) / 2
        up = rm == RUP or (rm in (RNE, RMM) and x > mid * mid) or (x == mid * mid and (rm == RMM or candidate & 1))
        return candidate + 1 if up else candidate
    return round_fraction(fmt, Fraction(math.sqrt(float(x))), rm)


def compare(op: str, fmt: int, a: int, b: int) -> int:
    fa, fb = to_float(fmt, a), to_float(fmt, b)
    if math.isnan(fa) or math.isnan(fb):
        return 0
    return int({"feq": fa == fb, "flt": fa < fb, "fle": fa <= fb}[op])


def minmax(op: str, fmt: int, a: int, b: int) -> int:
    fa, fb = to_float(fmt, a), to_float(fmt, b)
    if math.isnan(fa) and math.isnan(fb):
        return CANONICAL_NAN[fmt]
    if math.isnan(fa):
        return b
    if math.isnan(fb):
        return a
    if fa == fb == 0:  # -0 is less than +0
        neg_a = math.copysign(1, fa) < 0
        return (a if neg_a else b) if op == "fmin" else (b if neg_a else a)
    return (a if fa < fb else b) if op == "fmin" else (a if fa > fb else b)


def sign_inject(kind: int, fmt: int, a: int, b: int) -> int:
    top = width(fmt) - 1
    sign_b = (b >> top) & 1
    sign = {0: sign_b, 1: sign_b ^ 1, 2: ((a >> top) & 1) ^ sign_b}[kind]
    return (a & ~(1 << top)) | (sign << top)


def to_int(fmt: int, bits: int, signed: bool, out_bits: int, rm: int) -> int:
    """Float to integer with RISC-V saturation: NaN and +overflow give the maximum."""
    lo, hi = (-(1 << (out_bits - 1)), (1 << (out_bits - 1)) - 1) if signed else (0, (1 << out_bits) - 1)
    value = to_float(fmt, bits)
    if math.isnan(value):
        return hi
    if math.isinf(value):
        return hi if value > 0 else lo
    x = Fraction(value)
    q = math.floor(x)
    rem = x - q
    up = {RNE: rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q & 1), RTZ: x < 0 and rem > 0,
          RDN: False, RUP: rem > 0, RMM: rem > Fraction(1, 2) or (rem == Fraction(1, 2) and x > 0)}[rm]
    n = q + int(up)
    return min(max(n, lo), hi)


def from_int(fmt: int, value: int, rm: int) -> int:
    return round_fraction(fmt, Fraction(value), rm)


def convert(dst: int, src: int, bits: int, rm: int) -> int:
    """Between binary32 and binary64."""
    value = to_float(src, bits)
    if not math.isfinite(value) or value == 0:
        return _special(dst, value)
    return round_fraction(dst, Fraction(value), rm)


def classify(fmt: int, bits: int) -> int:
    e_bits, f_bits = FORMATS[fmt]
    sign = (bits >> (e_bits + f_bits)) & 1
    exp = (bits >> f_bits) & ((1 << e_bits) - 1)
    frac = bits & ((1 << f_bits) - 1)
    if exp == (1 << e_bits) - 1:
        if frac:
            return 1 << 9 if frac >> (f_bits - 1) else 1 << 8
        return 1 << 0 if sign else 1 << 7
    if exp == 0:
        if frac == 0:
            return 1 << 3 if sign else 1 << 4
        return 1 << 2 if sign else 1 << 5
    return 1 << 1 if sign else 1 << 6
