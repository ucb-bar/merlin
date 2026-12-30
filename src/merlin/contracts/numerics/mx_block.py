"""Exact bounded block-scaled dot model for microscaling (MX) formats.

The integers represent dyadics ``significand * 2**exponent``. The selected
model follows MxGen ``MxFPMul.scala`` for the product, ``ConfigsMx.scala``
for the lane formats, and ``AccumulatorMem.scala`` for scale application.
Source pins are in the design's provenance. Host packing, resource
allocation and hardware-loop scheduling are backend responsibilities.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_Dyadic = tuple[int, int]
_Lanes = Sequence[tuple[int, int]]
_Panels = Iterable[tuple[bytes, bytes]]


def _e4m3(code: int) -> _Dyadic:
    sign = -1 if code & 128 else 1
    exponent, fraction = (code >> 3) & 15, code & 7
    if exponent == 15 and fraction == 7:
        raise ValueError("nonfinite E4M3FN operand")
    magnitude, power = (fraction, -9) if exponent == 0 else (8 + fraction, exponent - 10)
    return sign * magnitude, power


def _finite_code(code: int, exponent_bits: int, fraction_bits: int) -> _Dyadic:
    """Decode finite E2M1 or E3M2 into a signed dyadic, including subnormals."""
    sign = -1 if code >> (exponent_bits + fraction_bits) else 1
    exponent = (code >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = code & ((1 << fraction_bits) - 1)
    bias = (1 << (exponent_bits - 1)) - 1
    magnitude = (1 << fraction_bits) + fraction if exponent else fraction
    return sign * magnitude, max(1, exponent) - bias - fraction_bits


def _unpack(raw: bytes, extent: int, depth: int, block: int, fmt: str, *,
            activation: bool) -> tuple[list[list[_Dyadic]], bytes]:
    data_bytes = extent // 2 * depth
    scale_end = data_bytes + extent * (depth // block)
    lut = fmt == "fp6_lut"
    if len(raw) != scale_end + (extent // 2 * 12 if lut else 0):
        raise ValueError("packed MX operand differs from its data, scale and codebook extents")
    vectors = [[(0, 0)] * depth for _ in range(extent)]
    for pair in range(extent // 2):
        codebook = int.from_bytes(raw[scale_end + pair * 12:scale_end + (pair + 1) * 12], "little") if lut else 0
        for k in range(depth):
            byte = raw[pair * depth + k if activation else k * (extent // 2) + pair]
            for lane in range(2):
                code = (byte >> (lane * 4)) & 15
                value = _finite_code((codebook >> (code * 6)) & 63, 3, 2) if lut else _finite_code(code, 2, 1)
                vectors[2 * pair + lane][k] = value
    return vectors, raw[data_bytes:scale_end]


def _rne(significand: int, exponent: int, exponent_bits: int, fraction_bits: int) -> _Dyadic:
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


def _mx_product(left: _Dyadic, right: _Dyadic) -> _Dyadic:
    # Every operand format shares one product format, whose largest finite value is 448.
    product = left[0] * right[0]
    exponent = left[1] + right[1]
    magnitude = abs(product)
    shift = max(0, magnitude.bit_length() - 4)
    magnitude >>= shift
    exponent += shift
    if magnitude.bit_length() - 1 + exponent < -16:
        return 0, 0
    reaches_limit = ((magnitude << exponent) >= 448 if exponent >= 0
                     else magnitude >= (448 << -exponent))
    if reaches_limit:
        magnitude, exponent = 14, 5
    return (-magnitude if product < 0 else magnitude), exponent


def _add_rne(left: _Dyadic, right: _Dyadic, exponent_bits: int, fraction_bits: int) -> _Dyadic:
    exponent = min(left[1], right[1])
    total = (left[0] << (left[1] - exponent)) + (right[0] << (right[1] - exponent))
    return _rne(total, exponent, exponent_bits, fraction_bits)


def _bf16_bits(value: _Dyadic) -> int:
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


def mx_fp8_block_product(left: bytes, right: bytes, m: int, n: int, lane_precision: _Lanes) -> bytes:
    """Raw bytes for one scale block to row-major BF16 words.

    A is [M, K+1] (last column E8M0), B [K+1, N] (last row E8M0).
    A scale block covers two mesh windows. Each window resets lane state and
    contributes one scaled BF16 partial. Combined E8M0 and nonzero BF16
    intermediates are restricted to the normal domain where the instruction
    model and RTL share the same exponent behavior.
    """
    window = len(lane_precision)
    block = 2 * window
    if not all(isinstance(x, bytes) for x in (left, right)):
        raise ValueError("expected two byte tensors with explicit E8M0 scales")
    if len(left) != m * (block + 1) or len(right) != (block + 1) * n:
        raise ValueError("operand byte counts differ from the declared scale block")

    a = [[_e4m3(x) for x in left[i * (block + 1):i * (block + 1) + block]] for i in range(m)]
    b = [[_e4m3(right[k * n + j]) for k in range(block)] for j in range(n)]
    return _dot(a, b, left[block::block + 1], right[block * n:], lane_precision)


def mx_packed_block_product(left: bytes, right: bytes, m: int, n: int, lane_precision: _Lanes,
                            fmt: str, depth: int | None = None) -> bytes:
    """Packed codes, block-major E8M0 scales, and optional codebooks shared over K."""
    return mx_packed_panels([(left, right)], m, n, lane_precision, fmt, depth)


def mx_packed_panels(panels: _Panels, m: int, n: int, lane_precision: _Lanes,
                     fmt: str, depth: int | None = None) -> bytes:
    """Join decoded panels. Each panel owns its scale array and any lookup tables."""
    if fmt not in {"fp4", "fp6_lut"} or (m % 2 or n % 2):
        raise ValueError("expected FP4 or FP6 LUT byte operands containing tile pairs")
    block = 2 * len(lane_precision)
    if depth is None:
        depth = block
    if depth < block or depth % block:
        raise ValueError("packed MX depth must cover whole scale blocks")
    a: list[list[_Dyadic]] = [[] for _ in range(m)]
    b: list[list[_Dyadic]] = [[] for _ in range(n)]
    scales_a, scales_b = bytearray(), bytearray()
    for left, right in panels:
        if not all(isinstance(x, bytes) for x in (left, right)):
            raise ValueError("expected byte operands")
        for raw, rows, scales, activation in ((left, a, scales_a, True), (right, b, scales_b, False)):
            vectors, factors = _unpack(raw, len(rows), depth, block, fmt, activation=activation)
            for row, values in zip(rows, vectors, strict=True):
                row.extend(values)
            scales.extend(factors)
    if not scales_a:
        raise ValueError("no reduction panels")
    return _dot(a, b, scales_a, scales_b, lane_precision)


def _operand_limit(lane_precision: _Lanes) -> int:
    """The largest ``limit`` for which a full window of products of operands below ``2**limit`` stays finite in
    the narrowest lane: a lane of e exponent bits holds magnitudes below ``2**2**(e-1)``, products are below
    ``2**(2*limit)``, and a window of them sums below ``window * 2**(2*limit)``."""
    window = len(lane_precision)
    return (min(1 << (bits - 1) for bits, _ in lane_precision) - 1 - (window - 1).bit_length()) // 2


def _scale_codes(rng: np.random.Generator, count: int, bias: int) -> NDArray[np.uint8]:
    """E8M0 codes within 4 of the bias: finite, and any pair of them stays in the normal exponent range."""
    import numpy as np

    return rng.integers(bias - 4, bias + 4, size=count, endpoint=True, dtype=np.uint8)


def _float_codes(rng: np.random.Generator, shape: tuple[int, int], exponent_bits: int,
                 fraction_bits: int, top: int) -> NDArray[np.uint8]:
    """Sign, exponent field in ``[0, top]`` and fraction bits of a small float code, with a share of signed zeros."""
    import numpy as np

    sign = rng.integers(0, 2, size=shape, dtype=np.uint8) << (exponent_bits + fraction_bits)
    exponent = rng.integers(0, top + 1, size=shape, dtype=np.uint8) << fraction_bits
    codes = sign | exponent | rng.integers(0, 1 << fraction_bits, size=shape, dtype=np.uint8)
    codes[rng.random(size=shape) < 0.05] &= 1 << (exponent_bits + fraction_bits)
    return np.asarray(codes, dtype=np.uint8)


def mx_fp8_block_operands(rng: np.random.Generator, m: int, n: int, lane_precision: _Lanes,
                          scale_bias: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Operands inside the domain of :func:`mx_fp8_block_product`: uint8 arrays A ``[M, K+1]`` and B ``[K+1, N]``.

    Uniform bytes are almost never in that domain: they hold nonfinite codes, scale pairs outside the normal
    exponent range, and windows whose partial sum overflows a narrow lane. The codes drawn here are finite and
    small enough that a full window fits the narrowest lane, and the scale codes stay near the bias. ``rng`` is
    a ``numpy.random.Generator``.
    """
    block = 2 * len(lane_precision)
    # An E4M3 exponent field f holds magnitudes below 2**(f - 6); field 15 holds the nonfinite code.
    top = min(max(6 + _operand_limit(lane_precision), 0), 14)
    left = _float_codes(rng, (m, block + 1), 4, 3, top)
    right = _float_codes(rng, (block + 1, n), 4, 3, top)
    left[:, block] = _scale_codes(rng, m, scale_bias)
    right[block, :] = _scale_codes(rng, n, scale_bias)
    return left, right


def mx_packed_block_operands(rng: np.random.Generator, m: int, n: int, lane_precision: _Lanes,
                             fmt: str, depth: int, scale_bias: int) -> list[NDArray[np.uint8]]:
    """Operands inside the domain of :func:`mx_packed_block_product`: flat uint8 arrays, in its packed layout.

    Every 4-bit code is finite, so the bounds are on magnitude and scale. FP4 codes are drawn as E2M1 codes
    small enough for the narrowest lane. FP6 LUT codes are drawn freely and their codebooks hold E3M2 entries
    that small. ``rng`` is a ``numpy.random.Generator``.
    """
    import numpy as np

    limit = _operand_limit(lane_precision)
    groups = depth // (2 * len(lane_precision))
    operands = []
    for activation, extent in ((True, m), (False, n)):
        pairs = extent // 2
        if fmt == "fp4":
            # An E2M1 exponent field e >= 1 holds magnitudes below 2**e; field 0 holds 0 and 1/2.
            low, high = (_float_codes(rng, (pairs, depth), 2, 1, min(max(limit, 0), 3)) for _ in range(2))
            parts = [np.asarray(low | (high << 4), dtype=np.uint8)]
        else:
            parts = [rng.integers(0, 256, size=(pairs, depth), dtype=np.uint8)]
        if not activation:
            parts[0] = parts[0].T  # weight bytes are K-major, activation bytes pair-major
        parts.append(_scale_codes(rng, extent * groups, scale_bias))
        if fmt == "fp6_lut":
            # 16 six-bit entries per pair, little-endian. An E3M2 exponent field e holds magnitudes below 2**(e - 2).
            entries = _float_codes(rng, (pairs, 16), 3, 2, min(max(limit + 2, 0), 7))
            books = b"".join(sum(int(entry) << (6 * slot) for slot, entry in enumerate(book)).to_bytes(12, "little")
                             for book in entries)
            parts.append(np.frombuffer(books, dtype=np.uint8))
        operands.append(np.concatenate([part.reshape(-1) for part in parts], dtype=np.uint8))
    return operands


def _dot(a: list[list[_Dyadic]], b: list[list[_Dyadic]], scales_a: Sequence[int],
         scales_b: Sequence[int], lane_precision: _Lanes) -> bytes:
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
                    term = _mx_product(row[k], column[k])
                    partial = _add_rne(_rne(*partial, exp_bits, frac_bits),
                                       _rne(*term, exp_bits, frac_bits), exp_bits, frac_bits)
                scaled = _rne(partial[0], partial[1] + scale, 8, 7)
                _bf16_bits(scaled)
                total = _add_rne(total, scaled, 8, 7)
                bits = _bf16_bits(total)
            output.extend(bits.to_bytes(2, "little"))
    return bytes(output)


def mx_fp8_panels(panels: _Panels, m: int, n: int, lane_precision: _Lanes) -> bytes:
    """Reduce successive physical blocks without restarting the BF16 accumulator between blocks."""
    block = 2 * len(lane_precision)
    a: list[list[_Dyadic]] = [[] for _ in range(m)]
    b: list[list[_Dyadic]] = [[] for _ in range(n)]
    scales_a, scales_b = bytearray(), bytearray()
    for left, right in panels:
        if len(left) != m * (block + 1) or len(right) != (block + 1) * n:
            raise ValueError("block shape mismatch")
        for i, row in enumerate(a):
            start = i * (block + 1)
            row.extend(map(_e4m3, left[start:start + block]))
        for j, col in enumerate(b):
            col.extend(map(_e4m3, right[j:block * n:n]))
        scales_a.extend(left[block::block + 1])
        scales_b.extend(right[block * n:])
    if not scales_a:
        raise ValueError("no reduction panels")
    return _dot(a, b, scales_a, scales_b, lane_precision)
