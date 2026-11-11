"""Pure-Python integer oracle for attention MXU1's anchored FP8 dot.

The arithmetic is derived from the E4M3 multiplier and anchor-tree contract;
this module never calls npu_model, its reference arithmetic, or the simulated
MXU execution unit. Inputs and outputs are raw FP8/BF16 code arrays. Adapted
from the same project's independent gate MXU1 oracle for six attention panels.
"""

from __future__ import annotations

import numpy as np


def _product(a: int, b: int) -> tuple[int, int, int]:
    sign = ((a ^ b) >> 7) & 1
    a_exp, b_exp = (a >> 3) & 15, (b >> 3) & 15
    if a_exp == 0 or b_exp == 0:
        return sign, 0, 0
    significand = (8 + (a & 7)) * (8 + (b & 7))
    carry = significand >> 7
    exponent = a_exp + b_exp - 1 + carry
    fraction = (significand if carry else significand * 2) & 127
    return sign, exponent, fraction


def _anchor_dot(a: np.ndarray, w: np.ndarray, previous: int) -> int:
    products = [_product(int(x), int(y)) for x, y in zip(a, w, strict=True)]
    prev_exponent = (previous >> 7) & 255
    prev_fraction = previous & 127
    product_exponents = [exponent - 13 for _sign, exponent, _fraction in products if exponent]
    partial_exponent = prev_exponent - 127 if previous & 0x7FFF else -1024
    anchor = max([*product_exponents, partial_exponent, -1024]) + 7
    total = 0
    for sign, exponent, fraction in products:
        if exponent:
            shifted = ((128 | fraction) << 24) >> (anchor - (exponent - 13))
            total += -shifted if sign else shifted
    displacement = anchor - (prev_exponent - 127) - 24
    previous_sig = (128 if prev_exponent else 0) | prev_fraction
    if displacement >= 32 or displacement < -31:
        previous_mag = 0
    elif displacement >= 0:
        previous_mag = previous_sig >> displacement
    else:
        previous_mag = (previous_sig << -displacement) & 0xFFFFFFFF
    total += -previous_mag if previous & 0x8000 else previous_mag
    total = (total + (1 << 31)) % (1 << 32) - (1 << 31)
    if total == 0:
        return 0
    sign = int(total < 0)
    magnitude = abs(total)
    lead = magnitude.bit_length() - 1
    shift = max(0, lead - 7)
    significand = magnitude >> shift
    remainder = magnitude & ((1 << shift) - 1)
    if shift and (
        remainder > (1 << (shift - 1))
        or (remainder == (1 << (shift - 1)) and significand & 1)
    ):
        significand += 1
    if significand >= 256:
        significand >>= 1
        lead += 1
    exponent = lead + anchor - 31 + 127
    if exponent <= 0:
        return 0
    if exponent >= 255:
        return (sign << 15) | 0x7F7F
    return (sign << 15) | (exponent << 7) | (significand & 127)


def mxu1_accumulate(activation: np.ndarray, weight: np.ndarray, panels: int) -> np.ndarray:
    """Return 32x32 raw BF16 accumulator after ordered K32 panels."""
    if activation.shape != (6, 32, 32) or weight.shape != (6, 32, 32) or panels != 6:
        raise ValueError("expected six source attention K32 panels")
    result = np.zeros((32, 32), dtype=np.uint16)
    for panel in range(panels):
        for row in range(32):
            for column in range(32):
                result[row, column] = _anchor_dot(
                    activation[panel, row], weight[panel, column], int(result[row, column])
                )
    return result


def scale_to_bf16(accumulator_words: np.ndarray) -> np.ndarray:
    """Independent nearest-even BF16 multiply by 2^-16, as the output VPU does."""
    values = (accumulator_words.astype(np.uint32) << 16).view(np.float32) * np.float32(2.0**-16)
    bits = values.view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
