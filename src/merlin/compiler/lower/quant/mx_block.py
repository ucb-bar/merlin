"""Emit exact finite block-scaled products using standard MLIR scalar operations."""

from xdsl.dialects import arith, math, tensor
from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, IndexType, TensorType, bf16, f64, i8, i16, i32, i64
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.lower.quant.anchored import Scalar


def _float(b, value):
    return b.emit(arith.ConstantOp, FloatAttr(value, f64))


def _power(b, exponent):
    """Synthesize a normal binary64 power of two from its integer exponent."""
    shift = b.emit(arith.AddiOp, exponent, b.constant(1023))
    bits = b.emit(arith.ShLIOp, b.emit(arith.ExtSIOp, shift, i64), b.constant(52, i64))
    return b.emit(arith.BitcastOp, bits, f64)


def _leading_exponent(b, value):
    bits = b.emit(arith.BitcastOp, value, i64)
    exponent = b.emit(arith.ShRUIOp, bits, b.constant(52, i64))
    clipped = b.emit(arith.AndIOp, b.emit(arith.TruncIOp, exponent, i32), b.constant(2047))
    return b.emit(arith.SubiOp, clipped, b.constant(1023))


def _quantum(b, value, floor, fraction):
    exponent = _leading_exponent(b, value)
    exponent = b.emit(arith.MaxSIOp, exponent, b.constant(floor))
    return _power(b, b.emit(arith.SubiOp, exponent, b.constant(fraction)))


def _round(b, value, exponent_bits, fraction_bits, *, host=False):
    # The rounded lane significands fit in eight bits. Binary64 keeps the
    # relevant low bits for ties when adding two such dyadics. A term too
    # small to survive binary64 addition cannot affect the lane rounding.
    bias = (1 << (exponent_bits - 1)) - 1
    quantum = _quantum(b, value, 1 - bias, fraction_bits)
    scaled = b.emit(arith.DivfOp, value, quantum)
    if host:
        # A finite mantissa divided by its lane quantum fits exactly in i32.
        # Use truncation and a low-bit tie test so the host needs no roundeven libm.
        magnitude = b.emit(math.AbsFOp, scaled)
        whole = b.emit(arith.FPToSIOp, magnitude, i32)
        wide = b.emit(arith.SIToFPOp, whole, f64)
        tail = b.emit(arith.SubfOp, magnitude, wide)
        half = _float(b, 0.5)
        odd = b.emit(arith.CmpiOp, b.emit(arith.AndIOp, whole, b.constant(1)), b.constant(0), "ne")
        tie = b.emit(arith.AndIOp, b.emit(arith.CmpfOp, tail, half, "oeq"), odd)
        up = b.emit(arith.OrIOp, b.emit(arith.CmpfOp, tail, half, "ogt"), tie)
        rounded = b.emit(arith.SelectOp, up, b.emit(arith.AddfOp, wide, _float(b, 1.0)), wide)
        rounded = b.emit(math.CopySignOp, rounded, scaled)
    else:
        rounded = b.emit(math.RoundEvenOp, scaled)
    return b.emit(arith.MulfOp, rounded, quantum)


def _product(b, lhs, rhs):
    value = b.emit(arith.MulfOp, lhs, rhs)
    quantum = _quantum(b, value, -16, 3)
    truncated = b.emit(math.TruncOp, b.emit(arith.DivfOp, value, quantum))
    value = b.emit(arith.MulfOp, truncated, quantum)
    magnitude = b.emit(math.AbsFOp, value)
    over = b.emit(arith.CmpfOp, magnitude, _float(b, 448.0), "oge")
    under = b.emit(arith.CmpfOp, magnitude, _float(b, 2 ** -16), "olt")
    clipped = b.emit(math.CopySignOp, _float(b, 448.0), value)
    return b.emit(arith.SelectOp, under, _float(b, 0.0), b.emit(arith.SelectOp, over, clipped, value))


def _byte(b, tensor_value, axes):
    element = tensor_value.type.element_type
    raw = b.emit(tensor.ExtractOp, tensor_value, axes, element)
    if element != i8:       # an FP8 number, read as its bits
        raw = b.emit(arith.BitcastOp, raw, i8)
    return b.emit(arith.ExtUIOp, raw, i32)


def _decode(b, code, exponent_bits, fraction_bits):
    c, e = b.constant, b.emit
    bias = (1 << (exponent_bits - 1)) - 1
    exponent = e(arith.ShRUIOp, code, c(fraction_bits))
    exponent = e(arith.AndIOp, exponent, c((1 << exponent_bits) - 1))
    fraction = e(arith.AndIOp, code, c((1 << fraction_bits) - 1))
    normal = e(arith.CmpiOp, exponent, c(0), "ne")
    magnitude = e(arith.SelectOp, normal, e(arith.AddiOp, fraction, c(1 << fraction_bits)), fraction)
    significand = b.signed(code, magnitude, 1 << (exponent_bits + fraction_bits))
    power = e(arith.SubiOp, e(arith.MaxSIOp, exponent, c(1)), c(bias + fraction_bits))
    return e(arith.MulfOp, e(arith.SIToFPOp, significand, f64), _power(b, power))


def _codes(b, value, outer, k, *, extent, depth, block, format, activation):
    if not format:
        indices = [outer, k] if activation else [k, outer]
        return _decode(b, _byte(b, value, indices), 4, 3)
    e = b.emit

    def i(value):
        return b.constant(value, IndexType())

    pair = e(arith.DivUIOp, outer, i(2))
    lane = e(arith.RemUIOp, outer, i(2))
    group, width = (pair, depth) if activation else (k, extent // 2)
    offset = e(arith.AddiOp, e(arith.MuliOp, group, i(width)), k if activation else pair)
    shift = e(arith.IndexCastOp, e(arith.MuliOp, lane, i(4)), i32)
    code = e(arith.AndIOp, e(arith.ShRUIOp, _byte(b, value, [i(0), offset]), shift), b.constant(15))
    if format == "fp4":
        return _decode(b, code, 2, 1)
    # A six-bit LUT entry can straddle two adjacent bytes. Clamp the final
    # read to the current table. Its highest entry lies within the last byte.
    lut_base = extent // 2 * depth + extent * (depth // block)
    table = e(arith.AddiOp, i(lut_base), e(arith.MuliOp, pair, i(12)))
    bit = e(arith.MuliOp, e(arith.IndexCastOp, code, IndexType()), i(6))
    byte = e(arith.DivUIOp, bit, i(8))
    shift = e(arith.IndexCastOp, e(arith.RemUIOp, bit, i(8)), i32)
    next_byte = e(arith.MinUIOp, e(arith.AddiOp, byte, i(1)), i(11))
    low, high = (_byte(b, value, [i(0), e(arith.AddiOp, table, index)]) for index in (byte, next_byte))
    word = e(arith.OrIOp, low, e(arith.ShLIOp, high, b.constant(8)))
    code = e(arith.AndIOp, e(arith.ShRUIOp, word, shift), b.constant(63))
    return _decode(b, code, 3, 2)


def _scale(b, value, outer, group, *, extent, depth, format, activation):
    if not format:
        index = b.constant(depth, IndexType())
        return _byte(b, value, [outer, index] if activation else [index, outer])
    e = b.emit
    base = b.constant(extent // 2 * depth, IndexType())
    width = b.constant(extent, IndexType())
    offset = e(arith.AddiOp, base, e(arith.AddiOp, outer, e(arith.MuliOp, group, width)))
    return _byte(b, value, [b.constant(0, IndexType()), offset])


def emit(block, signature, *, host=False):
    """Compute the ordered lane recurrences and round each scaled window to BF16."""
    lhs, rhs = block.args
    m, n, depth = signature.mnk
    format = signature.packed_format
    window = len(signature.lane_precision)
    block_depth = 2 * window
    output = tensor.EmptyOp([], TensorType(bf16, (m, n)))
    body = Block(arg_types=[bf16])
    b = Scalar(body)
    row, column = (b.emit(IndexOp, axis) for axis in (0, 1))
    zero = _float(b, 0.0)

    def window_sum(b, index, total):
        e = b.emit
        step = b.constant(window, IndexType())
        group = e(arith.DivUIOp, index, b.constant(2, IndexType()))
        start = e(arith.MuliOp, index, step)
        partial = zero
        for lane, (exponent, fraction) in enumerate(signature.lane_precision):
            k = e(arith.AddiOp, start, b.constant(lane, IndexType()))
            a = _codes(b, lhs, row, k, extent=m, depth=depth, block=block_depth, format=format, activation=True)
            w = _codes(b, rhs, column, k, extent=n, depth=depth, block=block_depth, format=format, activation=False)
            term = _round(b, _product(b, a, w), exponent, fraction, host=host)
            carry = _round(b, partial, exponent, fraction, host=host)
            partial = _round(b, e(arith.AddfOp, carry, term), exponent, fraction, host=host)
        if not signature.unit_scales:
            a = _scale(b, lhs, row, group, extent=m, depth=depth, format=format, activation=True)
            w = _scale(b, rhs, column, group, extent=n, depth=depth, format=format, activation=False)
            scale = _power(b, e(arith.SubiOp, e(arith.AddiOp, a, w), b.constant(254)))
            partial = e(arith.MulfOp, partial, scale)
        scaled = _round(b, partial, 8, 7, host=host)
        return _round(b, e(arith.AddfOp, total, scaled), 8, 7, host=host)

    value = b.loop(depth // window, zero, window_sum)
    if host:
        # The admitted normal-or-zero result was rounded to BF16 above. Its
        # binary64 value therefore needs no further rounding before storage.
        word = b.emit(arith.BitcastOp, value, i64)
        significand = b.emit(arith.AndIOp, b.emit(arith.ShRUIOp, word, b.constant(45, i64)), b.constant(127, i64))
        exponent = b.emit(arith.SubiOp, b.emit(arith.AndIOp,
                          b.emit(arith.ShRUIOp, word, b.constant(52, i64)), b.constant(2047, i64)), b.constant(896, i64))
        sign = b.emit(arith.AndIOp, b.emit(arith.ShRUIOp, word, b.constant(48, i64)), b.constant(32768, i64))
        bits = b.emit(arith.OrIOp, b.emit(arith.ShLIOp, exponent, b.constant(7, i64)), significand)
        packed = b.emit(arith.OrIOp, sign, bits)
        zero_result = b.emit(arith.CmpfOp, value, zero, "oeq")
        packed = b.emit(arith.SelectOp, zero_result, b.constant(0, i64), packed)
        result = b.emit(arith.BitcastOp, b.emit(arith.TruncIOp, packed, i16), bf16)
    else:
        result = b.emit(arith.TruncFOp, value, bf16)
    body.add_op(YieldOp(result))
    op = GenericOp([], [output.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))],
                   [IteratorTypeAttr.parallel()] * 2, [output.tensor.type])
    block.add_ops([output, op])
    return op.results[0]
