"""Exact bounded block-scaled dot model for the MX-Gemmini tile.

The integers represent dyadics ``significand * 2**exponent``. The selected
model follows MxGen ``MxFPMul.scala`` for the product, ``ConfigsFP.scala``
for the lane formats, and ``AccumulatorMem.scala`` for scale application.
Source pins are in the MX-Gemmini design provenance. Host packing, resource
allocation and hardware-loop scheduling are backend responsibilities.
"""


def _e4m3(code):
    sign = -1 if code & 128 else 1
    exponent, fraction = (code >> 3) & 15, code & 7
    if exponent == 15 and fraction == 7:
        raise ValueError("nonfinite E4M3FN operand")
    magnitude, power = (fraction, -9) if exponent == 0 else (8 + fraction, exponent - 10)
    return sign * magnitude, power


def _finite_code(code, exponent_bits, fraction_bits):
    """Decode finite E2M1 or E3M2 into a signed dyadic, including subnormals."""
    sign = -1 if code >> (exponent_bits + fraction_bits) else 1
    exponent = (code >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = code & ((1 << fraction_bits) - 1)
    bias = (1 << (exponent_bits - 1)) - 1
    magnitude = (1 << fraction_bits) + fraction if exponent else fraction
    return sign * magnitude, max(1, exponent) - bias - fraction_bits


def _unpack(raw, extent, depth, block, fmt, *, activation):
    data_bytes = extent // 2 * depth
    scale_end = data_bytes + extent * (depth // block)
    lut = fmt == "fp6_lut"
    if len(raw) != scale_end + (extent // 2 * 12 if lut else 0):
        raise ValueError("packed MX operand differs from its data, scale and codebook extents")
    vectors = [[None] * depth for _ in range(extent)]
    for pair in range(extent // 2):
        codebook = int.from_bytes(raw[scale_end + pair * 12:scale_end + (pair + 1) * 12], "little") if lut else None
        for k in range(depth):
            byte = raw[pair * depth + k if activation else k * (extent // 2) + pair]
            for lane in range(2):
                code = (byte >> (lane * 4)) & 15
                value = _finite_code((codebook >> (code * 6)) & 63, 3, 2) if lut else _finite_code(code, 2, 1)
                vectors[2 * pair + lane][k] = value
    return vectors, raw[data_bytes:scale_end]


def _rne(significand, exponent, exponent_bits, fraction_bits):
    if significand == 0:
        return 0, 0
    magnitude = abs(significand)
    bias = (1 << (exponent_bits - 1)) - 1
    leading = magnitude.bit_length() - 1 + exponent
    quantum = max(leading, 1 - bias) - fraction_bits
    shift = quantum - exponent
    if shift > 0:
        rounded = magnitude >> shift
        remainder = magnitude - (rounded << shift)
        midpoint = 1 << (shift - 1)
        magnitude = rounded + (remainder > midpoint or (remainder == midpoint and rounded % 2))
    else:
        magnitude <<= -shift
    if magnitude.bit_length() - 1 + quantum > bias:
        raise ValueError("MX block arithmetic overflowed its finite domain")
    return (-magnitude if significand < 0 else magnitude, quantum) if magnitude else (0, 0)


def _mx_product(left, right, saturate_at):
    product = left[0] * right[0]
    exponent = left[1] + right[1]
    magnitude = abs(product)
    shift = max(0, magnitude.bit_length() - 4)
    magnitude >>= shift
    exponent += shift
    if magnitude.bit_length() - 1 + exponent < -16:
        return 0, 0
    reaches_limit = ((magnitude << exponent) >= saturate_at if exponent >= 0
                     else magnitude >= (saturate_at << -exponent))
    if reaches_limit:
        magnitude, exponent = 14, 5
    return (-magnitude if product < 0 else magnitude), exponent


def _add_rne(left, right, exponent_bits, fraction_bits):
    exponent = min(left[1], right[1])
    total = (left[0] << (left[1] - exponent)) + (right[0] << (right[1] - exponent))
    return _rne(total, exponent, exponent_bits, fraction_bits)


def _bf16_bits(value):
    significand, exponent = value
    if significand == 0:
        return 0
    magnitude = abs(significand)
    top = magnitude.bit_length() - 1
    biased_exponent = top + exponent + 127
    if not 1 <= biased_exponent <= 254:
        raise ValueError("MX block result is outside normal-or-zero BF16")
    fraction = ((magnitude << 7) >> top) & 127
    return ((significand < 0) << 15) | (biased_exponent << 7) | fraction


def mx_fp8_block_product(left, right, m, n, lane_precision):
    """Raw bytes for one scale block to row-major BF16 words.

    A is [M, K+1] (last column E8M0), B [K+1, N] (last row E8M0).
    A scale block covers two mesh windows. Each window resets lane state and
    contributes one scaled BF16 partial. Combined E8M0 and nonzero BF16
    intermediates are restricted to the normal domain where the instruction
    model and RTL share the same exponent behavior.
    """
    window = len(lane_precision)
    block = 2 * window
    if not isinstance(left, bytes) or not isinstance(right, bytes):
        raise ValueError("expected two byte tensors with explicit E8M0 scales")
    if len(left) != m * (block + 1) or len(right) != (block + 1) * n:
        raise ValueError("operand byte counts differ from the declared scale block")

    a = [[_e4m3(x) for x in left[i * (block + 1):i * (block + 1) + block]] for i in range(m)]
    b = [[_e4m3(right[k * n + j]) for k in range(block)] for j in range(n)]
    return _dot(a, b, left[block::block + 1], right[block * n:], lane_precision, 448)


def mx_packed_block_product(left, right, m, n, lane_precision, fmt, depth=None):
    """Packed codes, block-major E8M0 scales, and optional codebooks shared over K."""
    if fmt not in {"fp4", "fp6_lut"} or (m % 2 or n % 2) or not all(isinstance(x, bytes) for x in (left, right)):
        raise ValueError("expected FP4 or FP6 LUT byte operands containing tile pairs")
    block = 2 * len(lane_precision)
    if depth is None:
        depth = block
    if depth < block or depth % block:
        raise ValueError("packed MX depth must cover whole scale blocks")
    a, scales_a = _unpack(left, m, depth, block, fmt, activation=True)
    b, scales_b = _unpack(right, n, depth, block, fmt, activation=False)
    # The selected FP6 multiplier marks product exponent 15 (unbiased 8) special and
    # recodes its fraction to the finite saturation value in MxPEOutToRaw.
    return _dot(a, b, scales_a, scales_b, lane_precision, 256 if fmt == "fp6_lut" else 448)


def _dot(a, b, scales_a, scales_b, lane_precision, saturate_at):
    if 255 in scales_a or 255 in scales_b:
        raise ValueError("nonfinite E8M0 scale")
    window = len(lane_precision)
    block = 2 * window
    output = bytearray()
    for i, row in enumerate(a):
        for j, column in enumerate(b):
            total = (0, 0)
            for start in range(0, len(row), window):
                group = start // block
                scale = scales_a[group * len(a) + i] + scales_b[group * len(b) + j] - 254
                if not -126 <= scale <= 127:
                    raise ValueError("combined E8M0 scale is outside the normal exponent domain")
                partial = (0, 0)
                for k, (exp_bits, frac_bits) in enumerate(lane_precision, start):
                    term = _mx_product(row[k], column[k], saturate_at)
                    partial = _add_rne(_rne(*partial, exp_bits, frac_bits),
                                       _rne(*term, exp_bits, frac_bits), exp_bits, frac_bits)
                scaled = _rne(partial[0], partial[1] + scale, 8, 7)
                _bf16_bits(scaled)
                total = _add_rne(total, scaled, 8, 7)
                bits = _bf16_bits(total)
            output.extend(bits.to_bytes(2, "little"))
    return bytes(output)
