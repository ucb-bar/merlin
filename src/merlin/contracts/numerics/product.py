"""The matrix product of a device, evaluated as ``products`` in ``nums.py`` describes it.

:func:`merlin.contracts.numerics.arithmetic.validate_product` explains the fields of a description. The result is what the
device must return, bit for bit. It is computed for a whole matrix at once, so that a tile takes milliseconds.
"""

from __future__ import annotations

import numpy as np

from .arrays import decode, nearest
from .data_format import BF16, FloatType, IntegerType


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


def multiply(record, total, a, b, scale_a=None, scale_b=None, *, start=None, depth=None):
    """(a @ b, which results are defined) for ``a`` [m, k] and ``b`` [k, n].

    ``total`` is the type the windows are added up in. The factors of the elements have the shape of their operand. One
    window has one factor. A result is not defined when a partial sum leaves its type, or when a number that is neither zero
    nor normal turns up in the total. The sum goes on from ``start`` [m, n]. A window of a ``model`` is what one instruction
    adds up, which is ``depth`` products.
    """
    (m, k), n = a.shape, b.shape[1]
    result, inside = np.zeros((m, n)) if start is None else np.asarray(start, float), np.ones((m, n), bool)
    if "model" in record:
        return _MODELS[record["model"]](a, b, result, depth or k)
    types = sum_types(record)
    for first in range(0, k, len(types)):
        partial = np.zeros((m, n))
        for place, kind in zip(range(first, k), types):
            term = _rounded_product(a[:, place, None] * b[None, place], record)
            partial = nearest(nearest(partial, kind) + nearest(term, kind), kind)
            inside &= np.abs(partial) <= kind.max
        if scale_a is not None:
            partial = nearest(partial * scale_a[:, first, None] * scale_b[None, first], total)
        result = nearest(result + partial, total)
        for x in (partial, result):
            inside &= np.abs(x) <= total.max
            if isinstance(total, FloatType):
                inside &= (x == 0) | (np.abs(x) >= total.min_normal)
    return result, inside


def _anchored(a, b, total, depth):
    """Each instruction moves its products and the partial sum to one exponent, cuts them there, and adds them up in int32. Only
    the sum is rounded. The largest number has room for as many carries as ``depth`` products can give."""
    headroom, inside = (depth + 1).bit_length() + 1, np.ones(total.shape, bool)
    for first in range(0, a.shape[1], depth):
        terms = np.concatenate([a[:, first:first + depth, None] * b[None, first:first + depth], total[:, None]], axis=1)
        exponent = np.where(terms == 0, -1000, np.frexp(terms)[1] - 1)
        unit = exponent.max(axis=1, keepdims=True) + headroom - 31
        whole = np.trunc(np.ldexp(terms, -unit)).sum(axis=1)
        whole = (whole + 2.0**31) % 2.0**32 - 2.0**31
        total = nearest(np.ldexp(whole, unit[:, 0]), BF16)
        inside &= np.abs(total) <= BF16.max
        total = np.where(np.abs(total) < BF16.min_normal, 0.0, np.clip(total, -BF16.max, BF16.max))
    return total, inside


# References for arithmetic that is no chain of rounded sums.
_MODELS = {"anchored_integer_dot": _anchored}
