"""The matrix product of a device, evaluated as ``products`` in ``nums.py`` describes it.

:func:`merlin.contracts.numerics.arithmetic.validate_product` explains the fields of a description. The result is what the
device must return, bit for bit. It is computed for a whole matrix at once, so that a tile takes milliseconds.
"""

from __future__ import annotations

import numpy as np

from .arrays import decode, encode, nearest
from .anchored import anchored_tile
from .data_format import BF16, E4M3, FloatType, IntegerType


def sum_types(record):
    """The type of the partial sum after each product of a window."""
    return [IntegerType(kind) if isinstance(kind, int) else FloatType(*kind) for kind in record["sums"]]


def operand_codes(record, kind):
    """The codes of an element type that the multiplier takes."""
    codes = np.arange(1 << kind.bits)
    if "operands" in record:
        return codes[np.any([(low <= codes) & (codes <= high) for low, high in record["operands"]], axis=0)]
    return codes[np.isfinite(decode(codes, kind))]


def _rounded_product(x, record):
    if "fraction_bits" in record:
        bits = record["fraction_bits"] + 1
        fraction, exponent = np.frexp(x)
        x = np.ldexp(np.trunc(np.ldexp(fraction, bits)), exponent - bits)
        x = np.where(np.abs(x) < record["flush_below"], 0.0, np.clip(x, -record["limit"], record["limit"]))
    return x


def multiply(record, total, a, b, scale_a=None, scale_b=None):
    """(a @ b, which results are defined) for ``a`` [m, k] and ``b`` [k, n].

    ``total`` is the type the windows are added up in. The factors of the elements have the shape of their operand. One
    window has one factor. A result is not defined when a partial sum leaves its type, or when a number that is neither zero
    nor normal turns up in the total.
    """
    if "model" in record:
        return _MODELS[record["model"]](a, b)
    types, (m, k), n = sum_types(record), a.shape, b.shape[1]
    result, inside = np.zeros((m, n)), np.ones((m, n), bool)
    for start in range(0, k, len(types)):
        partial = np.zeros((m, n))
        for place, kind in zip(range(start, k), types):
            term = _rounded_product(a[:, place, None] * b[None, place], record)
            partial = nearest(nearest(partial, kind) + nearest(term, kind), kind)
            inside &= np.abs(partial) <= kind.max
        if scale_a is not None:
            partial = nearest(partial * scale_a[:, start, None] * scale_b[None, start], total)
        result = nearest(result + partial, total)
        for x in (partial, result):
            inside &= np.abs(x) <= total.max
            if isinstance(total, FloatType):
                inside &= (x == 0) | (np.abs(x) >= total.min_normal)
    return result, inside


def _anchored(a, b):
    (m, k), n = a.shape, b.shape[1]
    raw = anchored_tile(*(encode(x, E4M3).astype(np.uint8).tobytes() for x in (a, b.T)), m=m, n=n, k=k)
    result = decode(np.frombuffer(raw, "<u2"), BF16).reshape(m, n)
    return result, np.abs(result) < BF16.max


# References for arithmetic that is no chain of rounded sums.
_MODELS = {"anchored_integer_dot": _anchored}
