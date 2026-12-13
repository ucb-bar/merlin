"""Independent matrix references for selected design arithmetic."""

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
