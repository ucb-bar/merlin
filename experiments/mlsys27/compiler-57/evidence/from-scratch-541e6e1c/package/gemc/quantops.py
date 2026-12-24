"""Quantization operations of the frontend IR on the device: byte quantize, byte dequantize, exact integer readout.

  quantize     q = clamp(RNE(x / scale) + zp, qmin, qmax) for every f32 word x and every positive rational scale;
               infinities saturate and NaN gives storage 0 (numerical_semantics.quantization_nonfinite).
  dequantize   x = RN32((q - zp) * RN32(scale)), a 256-entry table.
  readout      x = RN32(acc * num / den) with one rounding, one scale per tensor or per column (scalarfn).

`lower_op` lowers the quant_ext operations and `lower_readout` the readout body; both take dense tensors.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from . import scalarfn as sf
from .errors import Decline

SATURATED = 512   # |x / scale| >= 256 is replaced by this; with |zp| <= 128 it is outside every byte range


def _odd_scale(scale):
    if scale <= 0:
        raise Decline(f"no lowering for a quantization scale of {scale}")
    return sf._odd(scale)


def _classes(C, unit, cut):
    """Per exponent field, how |x| / scale = J 2^(unit + max(e, 1) - 150), J = sig C, gives the integer |q|.

    Returns ([(first e, last e, leading-bit condition, class)], least e that always saturates). For one e the units
    digit is bit w of J; e = 1 stands for e <= 1, where sig may have any leading bit.
    """
    top, out = C.bit_length() + 22, []       # sig normalized: J leads at top or top + 1
    for e in range(1, 255):
        w = 150 - unit - e
        if w > top + 2:
            continue                          # below 1/2
        first = 0 if e == 1 else e
        if top + 1 <= w + 7:
            out.append((first, e, None, sf._window(w, top + 1, cut)))
        elif e == 1:
            if w + 7 >= 0:
                out.append((first, e, ("below", w + 7), sf._window(w, w + 7, cut)))
            out += [(first, e, ("leads", k), sf._Class(SATURATED, {}, None)) for k in range(max(w + 8, 0), top + 2)]
        elif top + 1 == w + 8:
            out.append((e, e, ("tops", top), sf._window(w, top, cut)))
            out.append((e, e, ("tops", top + 1), sf._Class(SATURATED, {}, None)))
        else:
            return out, e
    return out, 255


def _reciprocal(scale):
    """(C, unit, cut) with |x| / scale = sig C 2^(unit + max(e, 1) - 150); cut is None when that is exact.

    Otherwise 1 / scale = n / d 2^u and C = ceil(2^t n / d), so J = sig C is above the quotient by less than
    sig < 2^24. The quotient times d is an integer multiple of 2^t, hence it is a multiple of 2^(w - 1), i.e. a tie
    or an integer, or at least 2^min(w - 1, t) / d away from one. With that distance at least 2^25 the bits of J
    below bit 24 only say that a boundary was approximated.
    """
    n, d, unit = _odd_scale(1 / scale)
    if d == 1:
        return n, unit, None
    t = d.bit_length() + 25
    while True:
        C = -(-(n << t) // d)
        w = [150 - (unit - t) - e for e in range(1, 255) if C.bit_length() + 15 <= 150 - (unit - t) - e <= C.bit_length() + 24]
        w.append(150 - (unit - t) - 1 if 150 - (unit - t) - 1 < C.bit_length() + 24 else t + 1)
        if min(w) - 1 >= d.bit_length() + 25:
            return C, unit - t, 24
        t += 1


def quantize_net(scale: Fraction, zero_point: int, qmin: int, qmax: int) -> sf.Net:
    C, unit, cut = _reciprocal(scale)
    if max(150 - unit - 1, 0) > 0 and C.bit_length() + 24 - (cut or 0) > sf.MAJOR - 2:
        raise Decline(f"no lowering for f32 quantization by the scale {scale}: a {C.bit_length()}-bit reciprocal")
    cls, always = _classes(C, unit, cut)
    top = C.bit_length() + 22
    M = -(-(top + 2) // 16)
    net = sf.Net(4)
    s, h7, expo, u = sf._word_fields(net)
    marks = sorted({v for a, b, _, _ in cls for v in (a, b + 1) if v > 0} | {1, always, 255})
    f = net.flags([expo - v + 1 for v in marks] + [sf.total(u)])
    ge, frac = {0: sf.Lin(k=127), **dict(zip(marks, f))}, f[-1]
    sig = u[0] + u[1] * 256 + u[2] * 65536 + ge[1] * ((1 << 23) * pow(127, -1, 1 << 16 * M))
    bits = sf._wide_bits(net, sig * C, M)
    met = sf._leading(bits, top)
    side = [127 + 127 * h7[3], -127 * h7[3]]                  # {0, 127}: x is positive / negative
    over = 2 * ge[always] - ge[255] - frac                    # >= 127 iff e >= always and x is not NaN
    sel = net.flags([ge[a] - ge[b + 1] + 127 * met(cond) + z - 380 for z in side for a, b, cond, _ in cls]
                    + [over + 2 * z - 254 for z in side] + [ge[255] + frac - 253])
    values, ups = sf._parts(net, bits, sel, [(False, c) for _ in side for *_, c in cls])
    sign = lambda q: 1 if q < len(cls) else -1
    nan = sel[-1]
    # 127 (q - zp): digits are integers and flags are 127 times 0 or 1
    terms = [v * (127 * sign(q)) for q, v, _ in values] + [v * sign(q) for q, v in ups]
    terms += [g * (sign(q) * c.const) for q, (g, (_, _, _, c)) in enumerate(zip(sel, cls + cls)) if c.const]
    terms += [(sel[-3] - sel[-2]) * SATURATED]
    if (qmin, qmax) == (-128, 127):
        net.layer([sf.total(terms) + 127 * zero_point - zero_point * nan], scale=1 / 127, dst="y")
        return net
    # clamp above by saturating q + (127 - qmax) at 127, below by saturating q - (qmin + 128) at -128
    q = net.layer([sf.total(terms) + 127 * (zero_point + 127 - qmax) - 1024 * nan], scale=1 / 127)[0]
    q = net.layer([q - (127 - qmax) - (qmin + 128)])[0]
    net.layer([127 * q + 127 * (qmin + 128) - qmin * nan], scale=1 / 127, dst="y")   # NaN sits at qmin: store 0
    return net


def _dense(name, out, src, types):
    if out.size != src.size or (src.dtype, out.dtype) != types:
        raise Decline(f"no lowering for {name} : {src.dtype}{list(src.shape)} -> {out.dtype}{list(out.shape)}")


def quantize(ctx, out, src, scale, zero_point=0, qmin=-128, qmax=127):
    """out[i] = clamp(RNE(src[i] / scale) + zero_point, qmin, qmax), f32 -> i8, exact for the rational `scale`."""
    _dense("quantize_per_tensor", out, src, ("f32", "i8"))
    if not -128 <= qmin <= qmax <= 127 or not -128 <= zero_point <= 127:
        raise Decline(f"no lowering for quantize_per_tensor to i8 with range [{qmin}, {qmax}] and zero point {zero_point}")
    net = quantize_net(Fraction(scale), zero_point, qmin, qmax)
    if out.size:
        net.emit(ctx, out, src)


def dequantize_words(scale, zero_point):
    s = sf.f32_value(sf.round_f32(Fraction(scale)))
    if s is None or s <= 0:
        raise Decline(f"no lowering for dequantize_per_tensor by the scale {scale}: not a positive finite f32 value")
    return [sf.round_f32((q - zero_point) * s) for q in range(-128, 128)]


def dequantize(ctx, out, src, scale, zero_point=0):
    """out[i] = RN32((src[i] - zero_point) * RN32(scale)), i8 -> f32."""
    _dense("dequantize_per_tensor", out, src, ("i8", "f32"))
    if not -2 ** 23 <= zero_point <= 2 ** 23:
        raise Decline(f"no lowering for dequantize_per_tensor with zero point {zero_point}")
    net = sf.table_net(dequantize_words(scale, zero_point))
    if out.size:
        net.emit(ctx, out, src)


# ---- entry points -------------------------------------------------------------------------------------------------
def _plain(v):
    """Python value of an xDSL attribute (or of a plain value)."""
    if hasattr(v, "value") and hasattr(v.value, "data"):
        return v.value.data
    if hasattr(v, "data"):
        return [_plain(x) for x in v.data] if isinstance(v.data, (tuple, list)) else v.data
    return v


def exact_scale(attrs, literal) -> Fraction:
    """prov.quant.scale_numerator / scale_denominator when present, else the f32 rounding of the f64 literal."""
    num, den = (_plain(attrs[k]) if k in attrs else None for k in ("prov.quant.scale_numerator", "prov.quant.scale_denominator"))
    if num and den:
        num, den = ([x] if isinstance(x, (str, int)) else list(x) for x in (num, den))
        den = den * len(num) if len(den) == 1 else den
        scales = {Fraction(int(a), int(b)) for a, b in zip(num, den)}
        if len(scales) != 1:
            raise Decline(f"no lowering for a per-tensor quantization with {len(scales)} scales")
        return scales.pop()
    if literal is None:
        raise Decline("no lowering for a quantization scale that is not a literal")
    v = Fraction(literal) if np.isfinite(float(literal)) else None
    v = None if v is None else sf.f32_value(sf.round_f32(v))
    if v is None:
        raise Decline(f"no lowering for a quantization scale of {literal}")
    return v


OPS = ("quant_ext.quantize_per_tensor", "quant_ext.dequantize_per_tensor")


def lower_op(ctx, name, attrs, out, src, scale, zero_point):
    """Lower one quant_ext operation. attrs: {**op.properties, **op.attributes}; scale, zero_point: the literal
    operands as Python numbers."""
    if name not in OPS or zero_point is None:
        raise Decline(f"no lowering for {name} with zero point {zero_point}")
    exact = exact_scale(attrs, scale)
    lo, hi = (_plain(attrs[k]) if k in attrs else d for k, d in (("quant_min", -128), ("quant_max", 127)))
    if name == OPS[0]:
        quantize(ctx, out, src, exact, int(zero_point), int(lo), int(hi))
    else:
        dequantize(ctx, out, src, exact, int(zero_point))


def lower_readout(ctx, out, src, block, arg_index, literals, columns=None):
    """Lower a linalg.generic body i32 -> f32 (exact integer readout, or any body `scalarfn` knows).

    literals: {argument: Python number}; columns: {argument: one literal per entry of the last dimension of `out`}.
    """
    if columns:
        same = {i: v[0] for i, v in columns.items() if len(set(v)) == 1}
        columns = {i: v for i, v in columns.items() if i not in same}
        literals = {**literals, **same}
    if columns:
        sf.lower_columns(ctx, out, src, sf.from_body_columns(block, arg_index, literals, columns))
    else:
        sf.lower(ctx, out, src, sf.from_body(block, arg_index, literals))
