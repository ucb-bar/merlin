"""Independent finite E4M3, ordered BF16 matrix reference for raw operand bytes."""

import numpy as np


def ordered_bf16_words(activation, weight):
    """Compute A @ W.T, rounding to BF16 after every MAC. W is stored N by K."""
    import ml_dtypes

    def decode(bits):
        bits = np.asarray(bits)
        if bits.ndim != 2 or bits.dtype != np.uint8:
            raise ValueError("expected a matrix of raw FP8 bytes")
        exponent = (bits >> 3) & 15
        if np.any(exponent == 15):
            raise ValueError("FP8 exponent 15 is outside the selected contract")
        value = np.ldexp((8 + (bits & 7)).astype(np.float64), exponent.astype(int) - 10)
        return np.where(exponent == 0, 0, np.where(bits & 128, -value, value))

    a, w = decode(activation), decode(weight)
    if a.shape[1] != w.shape[1]:
        raise ValueError("activation and weight reduction lengths differ")
    acc = np.zeros((a.shape[0], w.shape[0]), dtype=ml_dtypes.bfloat16)
    for k in range(a.shape[1]):
        acc = (acc.astype(np.float64) + a[:, k, None] * w[None, :, k]).astype(ml_dtypes.bfloat16)
    return acc.view(np.uint16)
