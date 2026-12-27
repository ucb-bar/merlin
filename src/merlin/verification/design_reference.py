"""Independent references for selected design arithmetic."""

from __future__ import annotations

from merlin.contracts.numerics.arithmetic import ScalarEvaluator


def reference_product_operands(form, operands):
    """Bind public arguments to each returned dot independently of capture's SSA construction."""
    lhs, rhs, *rest = operands
    if form == "shared_rhs":
        return tuple((a, rhs) for a in (lhs, *rest))
    if form == "shared_lhs":
        return tuple((lhs, b) for b in (rhs, *rest))
    if form == "independent":
        return tuple(zip(operands[::2], operands[1::2], strict=True))
    raise ValueError(f"unknown product reference {form}")


def _finite_bf16(values):
    import numpy as np

    wide = values.astype(np.float32)
    if not np.isfinite(wide).all() or (wide.view(np.uint32) & 0xffff).any():
        raise ValueError("expected finite, exactly representable BF16 values")
    return wide


def bf16_relu(values):
    """Rectify finite BF16 values, returning exact FP32 readouts with positive zero."""
    import numpy as np

    wide = _finite_bf16(values)
    return np.where(wide > 0, wide, np.float32(0))


def bf16_bias(values, bias):
    """Add a BF16 column vector in binary32 and truncate to the BF16 significand."""
    return bf16_column(values, bias, "bias")


def bf16_column(values, operand, stage):
    """Round a finite column operation on the BF16 binade grid, including subnormals."""
    import numpy as np

    if values.ndim != 2 or operand.shape != (values.shape[1],):
        raise ValueError("expected one BF16 value per output column")
    a, b = _finite_bf16(values), _finite_bf16(operand)
    with np.errstate(over="raise"):
        if stage == "scale":
            total = a.astype(np.float64) * b
        elif stage == "subtract":
            total = a - b
        elif stage == "bias":
            total = a + b
        else:
            raise ValueError(f"unsupported BF16 column operation {stage}")
    _, exponent = np.frexp(total)
    step = np.maximum(exponent - 8, -133)
    round_units = np.rint if stage == "scale" else np.trunc
    return np.ldexp(round_units(np.ldexp(total, -step)), step).astype(np.float32)


def ordered_fp8(lhs, rhs):
    """Return A[M,K] @ B[K,N] as FP32 with BF16 rounding after every MAC.

    Inputs are finite normal or signed-zero E4M3 bytes. Adapted from
    perf/workload_numerics.py::accumulate_reference at merlin e7df771e8
    (Copyright 2025-2026 UCB-BAR, Apache-2.0).
    """
    import ml_dtypes
    import numpy as np

    def decode(bits):
        if bits.dtype != np.uint8 or bits.ndim != 2:
            raise ValueError("expected a matrix of raw E4M3 bytes")
        magnitude = bits & 0x7f
        if np.any((magnitude >= 0x78) | ((magnitude < 8) & (magnitude != 0))):
            raise ValueError("E4M3 operands must be finite normals or signed zero")
        return bits.view(ml_dtypes.float8_e4m3fn).astype(np.float32)

    a, b = decode(lhs), decode(rhs)
    if a.shape[1] != b.shape[0]:
        raise ValueError("matrix reduction dimensions differ")
    acc = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for i in range(a.shape[1]):
        # The product is exact. Bias by half an ulp minus one plus the retained low bit.
        bits = (acc + np.outer(a[:, i], b[i])).view(np.uint32)
        acc = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    return acc


def matmul(design, mapping, lhs, rhs):
    design.validate()
    binding = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][binding["reduction"]]
    if rule["unsupported"] is not None:
        raise NotImplementedError(rule["unsupported"])
    functions = design.numerics["functions"]
    mac, add, readout = (ScalarEvaluator(functions[rule[role]]) for role in ("mac", "add", "readout"))
    k = len(lhs[0]) if lhs else 0
    n = len(rhs[0]) if rhs else 0
    if not lhs or not rhs or not k or not n or len(rhs) != k or any(len(r) != k for r in lhs) or any(len(r) != n for r in rhs):
        raise ValueError("matrix inputs must be rectangular with matching reduction dimensions")
    tile_k = binding["tile"][2]
    result = []
    for row in lhs:
        output = []
        for column in range(n):
            accumulator = 0
            for first in range(0, k, tile_k):
                partial = 0
                for index in range(first, min(first + tile_k, k)):
                    partial = mac(row[index], rhs[index][column], partial)
                accumulator = add(accumulator, partial)
            output.append(readout(accumulator))
        result.append(output)
    return result


def scaled_fp8(values, limit, *, rows=None, rule="reference", input_peak=None):
    """Independent BF16 observation and E4M3 packing across whole reduction rows."""
    import ml_dtypes
    import numpy as np

    x = np.asarray(values, dtype=ml_dtypes.bfloat16).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("expected finite BF16 calibration operands")
    if type(rule) is int:
        shifts = np.array([rule])
    else:
        peaks = np.maximum.reduceat(np.abs(x).max(axis=1), np.arange(0, len(x), rows or len(x)))
        if input_peak is not None:
            peaks = np.asarray([input_peak], dtype=ml_dtypes.bfloat16).astype(np.float32)
        shifts = np.where(peaks == 0, 0, np.frexp(peaks)[1] - np.frexp(limit)[1])
        if rule == "never_clip":
            shifts += peaks > np.ldexp(float(limit), shifts)
        elif rule != "reference":
            raise ValueError(f"unknown scale rule {rule}")
    shift = np.repeat(shifts, rows or len(x))[:len(x), None]
    scaled = np.ldexp(x.astype(np.float64), -shift)
    # Round the four significant bits before flushing subnormal results.
    fraction, exponent = np.frexp(scaled)
    rounded = np.ldexp(np.rint(fraction * 16), exponent - 4)
    normal = (np.abs(x) >= np.finfo(np.float32).tiny) & (np.abs(rounded) >= 2. ** -6)
    codes = np.where(normal, rounded.clip(-limit, limit), 0.).astype(ml_dtypes.float8_e4m3fn)
    return codes.view(np.uint8), shifts.tolist()


def anchored_fp8(lhs, weight, k):
    """Yield each BF16 readout using exact products and the common power-of-two grid.

    At each instruction the largest term sets the binary point. Truncate
    individual terms toward zero, wrap the sum, then round once to eight
    significant bits. Using binary64 avoids double rounding through FP32.
    """
    import ml_dtypes
    import numpy as np

    def decode(bits):
        if bits.dtype != np.uint8 or bits.ndim != 2:
            raise ValueError("expected a matrix of raw E4M3 bytes")
        mag = bits & 0x7f
        if np.any(((mag < 8) & (bits != 0)) | (mag == 127)):
            raise ValueError("expected finite normal E4M3 or positive zero")
        return bits.view(ml_dtypes.float8_e4m3fn).astype(np.float64)

    a, b = decode(lhs), decode(weight)
    if a.shape[1] != b.shape[1] or not a.shape[1] or a.shape[1] % k:
        raise ValueError("expected complete matching reduction panels")
    partial = np.zeros((len(a), len(b)), dtype=np.float64)
    for start in range(0, a.shape[1], k):
        products = a[:, None, start:start+k] * b[None, :, start:start+k]
        terms = np.concatenate((products, partial[:, :, None]), axis=-1)
        peak = np.abs(terms).max(axis=-1)
        unit = np.frexp(peak)[1] - 1 + (k + 1).bit_length() + 1 - 31
        aligned = np.ldexp(terms, -unit[:, :, None]).astype(np.int64)
        total = aligned.sum(axis=-1).astype(np.int32).astype(np.float64)
        step = np.frexp(total)[1] - 8
        partial = np.ldexp(np.rint(np.ldexp(total, -step)), step + unit)
        info = ml_dtypes.finfo(ml_dtypes.bfloat16)
        partial = np.where(np.abs(partial) < float(info.tiny), 0., partial.clip(-float(info.max), float(info.max)))
        yield partial.astype(ml_dtypes.bfloat16).view(np.uint16)


def check_scaled_tile(tiles, lhs, weight, k, exponent):
    """Check the observed byte streams and each BF16 readout before restoring once."""
    import ml_dtypes
    import numpy as np

    operands = tuple(np.concatenate([tile[i] for tile in tiles], 1) for i in (0, 1))
    for observed, expected in zip(operands, (lhs, weight), strict=True):
        np.testing.assert_array_equal(observed, expected, strict=True)
    for (_, _, actual), raw in zip(tiles, anchored_fp8(lhs, weight, k), strict=True):
        np.testing.assert_array_equal(actual, raw, strict=True)
    value = np.ldexp(raw.view(ml_dtypes.bfloat16).astype(np.float32), exponent).astype(ml_dtypes.bfloat16)
    nonzero = value.astype(np.float32)[raw != 0]
    if not np.isfinite(nonzero).all() or (np.abs(nonzero) < np.finfo(np.float32).tiny).any():
        raise ValueError("scale restoration exceeds the finite normal BF16 domain")
    return operands, raw, value


def bf16_tree32_q12(scores, mask):
    """Masked row softmax using integer interpolation and a Q16 reciprocal."""
    import ml_dtypes
    import numpy as np

    def rounded(x):
        return x.astype(ml_dtypes.bfloat16).astype(np.float32)

    def high(x):
        return (x.view(np.uint32) & np.uint32(0xffff0000)).view(np.float32)

    x = np.where(mask, rounded(scores), -np.inf)
    # Boolean SDPA maps a fully masked row to zero, including after normalization.
    peak = np.where(mask.any(axis=1, keepdims=True), x.max(axis=1, keepdims=True), 0.)
    centered = np.where(mask, high(x - peak), 0.)
    code = (centered * 4096).astype(np.int64) * 5909 >> 12
    table = np.rint(np.exp2(np.arange(33) / 32) * 65536).astype(np.int64).clip(max=131071)
    index = code >> 7 & 31
    value = table[index] + ((table[index+1] - table[index]) * (code & 127) >> 7)
    exp = np.where(mask, rounded(np.ldexp(value.astype(np.float32), (code >> 12) - 16)), 0.)
    rows = np.pad(exp, ((0, 0), (0, -exp.shape[1] % 32))).reshape(len(scores), -1, 32)
    while rows.shape[-1] > 1:
        rows = rows[..., ::2] + rows[..., 1::2]
    sums = rounded(rows)
    total = sums[:, 0]
    for i in range(1, sums.shape[1]):
        total = high(total + sums[:, i])
    total = np.maximum(total, 1.)
    exponent = np.frexp(total)[1] - 1
    mantissa = np.rint(65536 / np.ldexp(total, -exponent))
    reciprocal = high(np.ldexp(mantissa, -16 - exponent))
    return rounded(exp * reciprocal)
