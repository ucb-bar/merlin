"""RTL FP8Pack value boundary: F32 source, BF16 RNE, E8M0, E4M3 bytes.

The integer path mirrors the pinned RTL model's FP8Pack. It is a selected
precision change, never an equivalence rewrite of the F32 source program.
"""

from __future__ import annotations

import numpy as np


def rtl_fp8pack_codes(source: np.ndarray, scale_code: int) -> np.ndarray:
    """Return raw E4M3 codes after BF16 rounding and E8M0 division.

    FP8Pack clamps to signed 448, flushes BF16 subnormals, FP8 subnormals,
    and NaNs to positive zero, and uses round to nearest even. The source
    boundary rejects nonfinite F32 values before changing precision.
    """
    if (
        not isinstance(source, np.ndarray)
        or source.dtype != np.float32
        or type(scale_code) is not int
        or not 0 <= scale_code <= 255
        or not np.isfinite(source).all()
    ):
        raise ValueError("RTL FP8Pack needs finite F32 values and one E8M0 code")
    bits = source.view(np.uint32)
    bf16 = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint32)
    sign = bf16 >> 15
    exponent = (bf16 >> 7) & 255
    mantissa = bf16 & 127
    shift = min(127, max(-128, scale_code - 127))
    adjusted = exponent.astype(np.int32) - 127 - shift
    significand = 128 | mantissa
    truncated = significand >> 4
    rounded = truncated + (((significand & 8) != 0) & (((significand & 7) != 0) | ((truncated & 1) != 0)))
    carry = rounded == 16
    adjusted += carry
    fraction = (np.where(carry, 8, rounded) - 8) & 7
    code = (sign << 7) | (((adjusted + 7) & 15).astype(np.uint32) << 3) | fraction
    saturated = (sign << 7) | 0x7E
    code = np.where((adjusted > 8) | ((adjusted == 8) & (fraction == 7)), saturated, code)
    code = np.where((adjusted < -6) | (exponent == 0) | ((exponent == 255) & (mantissa != 0)), 0, code)
    code = np.where((exponent == 255) & (mantissa == 0), saturated, code)
    return code.astype(np.uint8)
