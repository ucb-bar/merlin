"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from dataclasses import dataclass
from functools import cache
from math import log2, sqrt, tanh

from lib.numerics import bf16_lut
from lib.numerics.anchor_alignment import (
    BF16_BIAS, PRODUCT_BIAS, aligned_previous, aligned_product, apply_anchor_exponent,
    decode_recoded_bf16, integer_to_recoded_bf16,
)
from lib.numerics.bf16_accumulation import product_add_bf16
from lib.numerics.bf16_exp_q12 import exponential_bf16
from lib.numerics.bf16_vector import fixed_to_bf16, multiply_bf16, ordered_key, square_cube
from lib.numerics.e4m3 import (
    E8M0, FP8Product, decode_e4m3, encode_e4m3, fp8_product, reciprocal_e8m0_scales,
    scale_exponent, widen_bf16,
)
from lib.numerics.quarter_wave import radian_phase_q12
from lib.numerics.recoded_float import add_bf16, flush_and_saturate_bf16, subtract_bf16
from spec import BF16, FP8, Bool, SInt, UInt, functional, s


ZERO_EXPONENT = -1024
MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 14)
MXU0_FLUSH_SUBNORMAL_OPERANDS = True
MXU0_PRESERVE_SIGNED_ZERO = True


# The portable compiler view records these lane contracts and their ISA bindings.
VECTOR_COMPILER_SEMANTICS = {
    "relu": ("clear_negative_bf16", "VRELU"),
    "pack_fp8": ("scaled_e4m3_rne", "VFP8PACK"),
}


# Q16 samples at the 128 BF16 significands in [1, 2).
significands = tuple(1 + i / 128 for i in range(128))
lut_reciprocal = bf16_lut.reciprocal_q16(round(65536 / x) for x in significands)
lut_square_root = bf16_lut.sqrt_q16(round(65536 * sqrt(x)) for x in significands)
lut_logarithm = bf16_lut.log2_q16(round(65536 * log2(x)) for x in significands)
tanh_bf16 = bf16_lut.tanh_q16(round(65536 * tanh(i / 8)) for i in range(32))
quarter_phase = radian_phase_q12(two_over_pi_q12=2608)


@functional
def mxu0_mac(a: FP8, w: FP8, previous: BF16) -> BF16:
    return product_add_bf16(fp8_product(a, w), previous)


@functional
def product_exponent(product: FP8Product) -> SInt(12):
    encoded = (product >> 7) & 31
    return encoded - PRODUCT_BIAS if encoded else ZERO_EXPONENT


@functional
def partial_sum_exponent(previous: BF16, accumulate: Bool) -> SInt(12):
    exponent = (previous >> 7) & 255
    if accumulate and (exponent != 0 or previous & 127 != 0):
        return exponent - BF16_BIAS
    return ZERO_EXPONENT


@functional
def convert_aligned_integer(total: SInt(32), anchor: SInt(13)) -> BF16:
    rounded = integer_to_recoded_bf16(total)
    scaled = apply_anchor_exponent(rounded, anchor)
    return flush_and_saturate_bf16(decode_recoded_bf16(scaled))


@dataclass(frozen=True)
class AtlasMath:
    """Instruction arithmetic for one tile."""
    tile: int

    mxu0_pe = mxu0_mac

    @property
    @cache
    def mxu0(self):
        """Round the running sum at every PE."""
        terms = self.tile
        Row = FP8[terms]

        @functional
        def systolic_dot(a: Row, w: Row, previous: BF16, accumulate: Bool) -> BF16:
            total = previous if accumulate else 0
            for k in range(terms):
                total = mxu0_mac(a[k], w[k], total)
            return total

        return systolic_dot

    @property
    @cache
    def mxu1(self):
        """Align all terms to one scale, sum as integers, then round once."""
        terms = self.tile
        Row = FP8[terms]
        headroom = (terms + 1).bit_length() + 1

        @functional
        def anchored_dot(a: Row, w: Row, previous: BF16, accumulate: Bool) -> BF16:
            largest = partial_sum_exponent(previous, accumulate)
            products = [0] * terms
            for k in range(terms):
                products[k] = fp8_product(a[k], w[k])
                largest = max(largest, product_exponent(products[k]))
            anchor = largest + headroom

            total = aligned_previous(previous, anchor) if accumulate else 0
            for k in range(terms):
                total += aligned_product(products[k], anchor)
            return convert_aligned_integer(s(32, total), anchor)

        return anchored_dot

    @functional
    def mxu0_domain(activation: FP8, weight: FP8, addend: BF16) -> Bool:
        """Finite normal operands and signed zeros."""
        a = activation & 0x7F
        w = weight & 0x7F
        c = addend & 0x7FFF
        return (a == 0 or 0x08 <= a < 0x7F) and (w == 0 or 0x08 <= w < 0x7F) and (
            c == 0 or 0x0080 <= c < 0x7F80
        )

    @functional
    def extreme(x: BF16, w: BF16, maximum: Bool) -> BF16:
        a, b = ordered_key(x), ordered_key(w)
        if maximum:
            return x if a > b else w
        return x if a < b else w

    @staticmethod
    def elementwise(selector, magnitude):
        """Bind one BF16 lane to the decoded selector values and quarter-wave lookup."""
        def codes(*names):
            return tuple(selector[name] for name in names)

        add, sub, mul, relu = codes("add", "sub", "mul", "relu")
        minimum, maximum = codes("minimum", "maximum")
        sin, cos, tanh = codes("sin", "cos", "tanh")
        rcp, sqrt, log = codes("reciprocal", "sqrt", "log2")
        square, cube, exp, exp2 = codes("square", "cube", "exp", "exp2")

        extreme = AtlasMath.extreme

        @functional
        def bf16_lane(op: UInt(5), x: BF16, w: BF16) -> BF16:
            if op == add: return add_bf16(x, w)
            if op == sub: return subtract_bf16(x, w)
            if op == mul: return multiply_bf16(x, w)
            if op in (minimum, maximum): return extreme(x, w, op == maximum)
            if op == relu: return 0 if x & 0x8000 else x
            if op in (sin, cos):
                phase = quarter_phase(x, op == cos)
                value = magnitude(phase.fraction, phase.cosine)
                return (int(phase.sign) << 15) | fixed_to_bf16(value, 16, nearest_even=False)
            if op in (square, cube): return square_cube(x, op == cube)
            if op in (exp, exp2): return exponential_bf16(x, op == exp2)
            if op == tanh: return tanh_bf16(x)
            if op == rcp: return lut_reciprocal(x)
            if op == sqrt: return lut_square_root(x)
            if op == log: return lut_logarithm(x)
            return x  # VMOV

        return bf16_lane

    # For scale byte b, S = 2**min(b - 127, 127). Pack rounds to nearest even.
    @functional
    def vpu_pack(value: BF16, scale: E8M0) -> FP8:
        """VFP8PACK computes E4M3(value / S), clamping the reserved result."""
        return encode_e4m3(value, -scale_exponent(scale), clamp_reserved=True)

    @functional
    def vpu_unpack(value: FP8, scale: E8M0) -> BF16:
        """VFP8UNPACK computes BF16(decoded(value) * S)."""
        return decode_e4m3(value, scale_exponent(scale))

    @functional
    def mxu_pop_fp8(value: BF16, scale: E8M0) -> FP8:
        """POP scales by multiplication and permits the reserved encoding."""
        return encode_e4m3(value, scale_exponent(scale), clamp_reserved=False)

    @functional
    def mxu_push_fp8(value: FP8) -> BF16:
        return decode_e4m3(value, 0)

    @functional
    def exact_pack(value: BF16, scale: E8M0) -> Bool:
        """BF16 values that pack exactly into the compiler’s normal E4M3 range."""
        exponent = (value >> 7) & 255
        packed_exponent = int(exponent) - int(scale)
        normal = 0 < exponent < 255 and -6 <= packed_exponent <= 7
        return scale < 255 and (value == 0 or (normal and (value & 15) == 0))

    reciprocal_scales = reciprocal_e8m0_scales
    readout_fp32 = widen_bf16
