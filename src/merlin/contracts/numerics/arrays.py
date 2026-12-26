"""Whole arrays in a data format: decode and round them, and convert real numbers with block scales.

A tensor of a :class:`~merlin.contracts.numerics.data_format.DataFormat` is a dictionary of integer code arrays, its planes:
``elements``, one ``scale0`` with an entry for each block, and ``codebook`` with a table for each group. The single-number
methods of the format classes are the definition. These functions give the same results for arrays.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .data_format import F32, DataFormat, FloatType, IntegerType


@lru_cache(maxsize=None)
def decoded(kind):
    """The value of every code of a type of at most 16 bits."""
    if kind.bits > 16:
        raise ValueError(f"{kind.mlir} has too many codes for a table")
    return np.array([float(kind.decode(code)) for code in range(1 << kind.bits)])


def decode(codes, kind):
    """The numbers an array of codes stands for, as float64."""
    codes = np.asarray(codes, np.int64)
    if isinstance(kind, IntegerType):
        return (codes - ((codes >> (kind.bits - 1)) << kind.bits if kind.signed else 0)).astype(float)
    if kind == F32:
        return codes.astype("<u4").view("<f4").astype(float)
    return decoded(kind)[codes]


def nearest(x, kind):
    """The nearest numbers of a type, ties to even. A number beyond the largest one stays beyond it."""
    if isinstance(kind, IntegerType):
        return np.rint(x)
    _, exponent = np.frexp(x)
    step = np.ldexp(1.0, np.maximum(exponent - 1, 1 - kind.bias) - kind.mantissa_bits)
    return np.where(np.isfinite(x), np.rint(np.where(np.isfinite(x), x, 0) / step) * step, x)


def encode(x, kind, ties="even"):
    """The code of the nearest number, ties to even. A number beyond the largest finite one becomes that one. An integer can have
    its ties ``away`` from zero."""
    x = np.asarray(x, float)
    if np.isnan(x).any():
        raise ValueError("NaN has no nearest number")
    if isinstance(kind, IntegerType):
        return np.clip(np.rint(x) if ties == "even" else np.trunc(x + np.copysign(0.5, x)), kind.min, kind.max).astype(np.int64) & ((1 << kind.bits) - 1)
    if kind == F32:
        return np.clip(x, -kind.max, kind.max).astype("<f4").view("<u4").astype(np.int64)
    size = 1 << (kind.exponent_bits + kind.mantissa_bits)
    magnitudes = decoded(kind)[:size]
    magnitudes = magnitudes[np.isfinite(magnitudes)]
    code = np.searchsorted(magnitudes, nearest(np.minimum(np.abs(x), magnitudes[-1]), kind))
    return code | np.signbit(x).astype(np.int64) << (kind.bits - 1) if kind.signed else code


def spread(plane, block, axes, shape):
    """Repeat an array with one entry for each block, so that every element has one."""
    for position, (axis, extent) in enumerate(zip(axes, shape)):
        plane = np.repeat(plane, dict(block).get(axis, 1) or extent, axis=position)
        plane = plane[(slice(None),) * position + (slice(extent),)]
    return plane


def groups(codebook, axes, shape):
    """For each axis, which codebook an element uses."""
    sizes = dict(codebook.block)
    return np.ix_(*(np.arange(extent) // (sizes.get(axis, 1) or extent) for axis, extent in zip(axes, shape)))


def value(fmt: DataFormat, planes, axes):
    """(the elements as numbers, the factor of each element). Their product is what the tensor stands for."""
    codes = planes["elements"]
    if fmt.codebook:
        codes = planes["codebook"][(*groups(fmt.codebook, axes, codes.shape), codes)]
    factor = np.ones(codes.shape)
    for level, scale in enumerate(fmt.scales):
        factor = factor * spread(decode(planes[f"scale{level}"], scale.type), scale.block, axes, codes.shape)
    return decode(codes, fmt.element), factor


def scale_exponents(peak, rule, element):
    """The power of two for blocks with these largest magnitudes, by a scale rule as block_scales.py gives it."""
    peak = np.maximum(peak, rule["smallest_peak"])
    if rule["mode"] == "even":      # the peak is rounded like an element first
        fraction, exponent = np.frexp(peak)
        peak = np.ldexp(np.rint(np.ldexp(fraction, element.mantissa_bits + 1)), exponent - element.mantissa_bits - 1)
    fraction, exponent = np.frexp(peak / rule["max_pos"] if rule["mode"] == "rceil" else peak)
    if rule["mode"] in ("ceil", "rceil"):
        exponent = exponent + (fraction > 0.5)
    return exponent - 1 - rule.get("max_exp", 0)


def convert(fmt: DataFormat, x, axes, rule=None, conversion=None, codebook=None):
    """The planes of real numbers. ``rule`` picks the block scales. ``conversion`` is an entry of ``conversions`` in nums.py,
    for a device that does not simply round to the nearest element. An element with a codebook becomes the index of the
    nearest entry, the first of equally near ones."""
    planes, conversion = {}, conversion or {}
    for level, scale in enumerate(fmt.scales):
        peak = np.abs(x)
        for position, (axis, extent) in enumerate(zip(axes, x.shape)):
            size = dict(scale.block).get(axis, 1) or extent
            peak = np.maximum.reduceat(peak, np.arange(0, extent, size), axis=position)
        code = np.clip(scale_exponents(peak, rule, fmt.element) + scale.type.bias, 0, scale.type._finite_codes - 1)
        planes[f"scale{level}"] = code
        x = x / spread(decode(code, scale.type), scale.block, axes, x.shape)
    if "rounded_first_to" in conversion:
        between = FloatType(*conversion["rounded_first_to"], specials="finite")
        x = decode(encode(x, between), between)
    codes = encode(x, fmt.element, conversion.get("ties", "even"))
    if not conversion.get("negative_zero", True):
        codes = np.where(decode(codes, fmt.element) == 0, 0, codes)
    if fmt.codebook:
        entries = decode(codebook, fmt.element)[groups(fmt.codebook, axes, x.shape)]
        codes = np.argmin(np.abs(entries - decode(codes, fmt.element)[..., None]), axis=-1)
        planes["codebook"] = codebook
    return {"elements": codes, **planes}
