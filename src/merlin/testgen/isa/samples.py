"""Operand values for tests, for any data format.

An operand is a dictionary of integer code arrays, one for each plane of its format, as in
:mod:`merlin.contracts.numerics.arrays`. Nothing here names a format or a target, so the same code draws int8, FP8, and FP4
with block scales and codebooks. ``contraction`` draws the two operands of a matrix product and shrinks them until no partial
sum leaves its type. What a sum does after that point is not part of a description, so such a result could not be checked.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from merlin.contracts.numerics.arrays import convert, decode, decoded, encode, groups, value
from merlin.contracts.numerics.data_format import FloatType, IntegerType
from merlin.contracts.numerics.product import operand_codes, sum_types

# What each profile shows: every special code, the largest elements, pairs of special codes, each code of one operand on its
# own, zeros, any codes, small terms next to large ones that cancel, and ordinary data converted by the rule of app.py.
PRODUCT_PROFILES = ("corners", "largest", "pairs", "select_b", "select_a", "zeros", "random", "cancel", "normal")
# Where the exponents of the block scales of a and b lie: in the middle, at either end, and at both ends of their sum.
SCALES = ((0, 0), (-122, 122), (122, -122), (-49, -49), (53, 53))
LINES, COLUMNS = ("m", "k"), ("k", "n")


def classes(kind):
    """The codes that matter in a type, by name. Only the classes the type has are present."""
    if isinstance(kind, IntegerType):
        named = {"largest": kind.max, "smallest": kind.min, "one": 1, "zero": 0} | ({"minus_one": -1} if kind.signed else {})
        return {name: [kind.encode(number)] for name, number in named.items()}
    mantissa, limit = 1 << kind.mantissa_bits, kind._finite_codes
    found = {"largest": [limit - 1], "smallest_normal": [mantissa if kind.zero else 0],
             "subnormal": sorted({1, mantissa - 1} - {0}) if kind.zero and mantissa > 1 else [],
             "one": [kind.encode(1.0)], "zero": [0] if kind.zero else []}
    sign = 1 << (kind.bits - 1) if kind.signed else 0
    return {prefix + name: [code | bit for code in codes] for name, codes in found.items() if codes
            for prefix, bit in (("", 0), ("negative_", sign))[:1 + kind.signed]}


def corners(kind, allowed):
    """The codes that matter, the extremes first, as far as they are allowed."""
    allowed = set(np.asarray(allowed).tolist())
    return [code for codes in classes(kind).values() for code in codes if code in allowed]


def draw(fmt, axes, shape, rng, *, codes, profile="random", scale_exponent=0, spread_exponent=4):
    """One operand. ``codes`` limits its elements, and ``scale_exponent`` is where its block scales lie."""
    planes = {}
    for name, (kind, extent) in fmt.planes(axes, shape).items():
        if name == "elements" and fmt.codebook:
            planes[name] = rng.integers(0, fmt.codebook.entries, size=extent)
        elif name in ("elements", "codebook"):
            planes[name] = _elements(kind, extent, rng, profile, codes)
        else:
            exponent = scale_exponent + rng.integers(-spread_exponent, spread_exponent + 1, size=extent)
            planes[name] = np.clip(exponent + kind.bias, 0, kind._finite_codes - 1)
    return planes


def _elements(kind, extent, rng, profile, codes):
    size = np.abs(decode(codes, kind))
    if profile == "zeros":
        return rng.choice(codes[size == 0], size=extent)
    if profile == "largest":
        return rng.choice(codes[size == size.max()], size=extent)
    result = rng.choice(codes, size=extent)
    if profile == "corners":
        planted = rng.random(size=extent) < 0.25
        result[planted] = rng.choice(corners(kind, codes), size=int(planted.sum()))
    return result


def _along_k(planes, axes):
    """A view of the elements with the summed index last."""
    return np.moveaxis(planes["elements"], axes.index("k"), -1)


def _selector(fmt, axes, shape, rng, numbers, **common):
    """An operand with a single nonzero element in each sum, so that each result is one product. ``numbers`` gives the value
    for each place along k, since not every partial sum holds the same size."""
    planes = draw(fmt, axes, shape, rng, spread_exponent=0, **common)
    planes["elements"][...] = 0
    lines = _along_k(planes, axes)
    if fmt.codebook:
        entries = sorted(set(numbers))[1 - fmt.codebook.entries:]
        planes["codebook"][...] = 0
        planes["codebook"][..., 1:len(entries) + 1] = [fmt.element.encode(number) for number in entries]
    start = int(rng.integers(lines.shape[-1]))
    for line, index in enumerate(np.ndindex(lines.shape[:-1])):
        place = (start + 5 * line) % lines.shape[-1]
        lines[index][place] = entries.index(numbers[place]) + 1 if fmt.codebook else fmt.element.encode(numbers[place])
    return planes


def _largest_powers(fmt, codes, other, types, length):
    """For each place, the largest power of two whose product with ``other`` fits every partial sum from there on."""
    size = np.abs(decode(codes, fmt.element))
    fraction, _ = np.frexp(size)
    powers = np.unique(size[fraction == 0.5]) if isinstance(fmt.element, FloatType) else np.array([1.0])
    room = [min(float(kind.max) for kind in types[place % len(types):]) * 15 / 16 for place in range(length)]
    return [max((p for p in powers if p * other <= most), default=powers[0]) for most in room]


def _pairs(fmts, shapes, rng, types, turn, common):
    """Operands that meet in one product for each result, so that the results show every special code of one with every
    special code of the other. The place in the sum with the most room comes first, the others in later turns."""
    room = [min(float(kind.max) for kind in types[place:]) for place in range(len(types))]
    place, operands = sorted(range(len(room)), key=lambda p: (-room[p], p))[turn % len(types)], []
    for fmt, axes, shape, each in zip(fmts, (LINES, COLUMNS), shapes, common):
        planes = draw(fmt, axes, shape, rng, spread_exponent=0, **each)
        lines = _along_k(planes, axes)
        lines[...] = 0
        chosen = np.roll(corners(fmt.element, each["codes"]), -turn * len(lines))
        if fmt.codebook:
            planes["codebook"][...] = 0
            for book, table in enumerate(planes["codebook"].reshape(-1, fmt.codebook.entries)):
                table[1:] = np.resize(np.roll(chosen, -book * 2), fmt.codebook.entries - 1)
            lines[..., place] = 1 + np.arange(len(lines)) % 2
        else:
            lines[..., place] = np.resize(chosen, len(lines))
        operands.append(planes)
    return operands


def _cancelling(fmts, shapes, rng, common):
    """Small terms everywhere, and two large terms of opposite sign in every sum. What is left shows what the sum did to the
    small ones."""
    operands = []
    for side, (fmt, axes, shape, each) in enumerate(zip(fmts, (LINES, COLUMNS), shapes, common)):
        number = decode(each["codes"], fmt.element)
        order = each["codes"][np.argsort(np.abs(number), kind="stable")]
        planes = draw(fmt, axes, shape, rng, spread_exponent=0, **{**each, "codes": order[:len(order) // 2]})
        if not fmt.codebook:
            lines, large = _along_k(planes, axes), order[3 * len(order) // 4:]
            large = rng.choice(large[decode(large, fmt.element) > 0], size=lines.shape[:-1])
            lines[..., lines.shape[-1] // 3] = lines[..., -1] = large
            if side:
                lines[..., -1] = np.vectorize(fmt.element.encode)(-decode(large, fmt.element))
        operands.append(planes)
    return operands


def contraction(record, fmts, shapes, rng, *, profile, turn=0, rules=(None, None)):
    """The operands [m, k] and [k, n] of a matrix product for one profile.

    ``record`` is its entry of ``products`` in nums.py, and ``rules`` has the scale rule of each operand for ordinary data.
    ``turn`` counts the repetitions of a profile."""
    types, codes = sum_types(record), [operand_codes(record, fmt.element) for fmt in fmts]
    common = [dict(codes=allowed, scale_exponent=exponent) for allowed, exponent in zip(codes, SCALES[turn % len(SCALES)])]
    each = list(zip(fmts, (LINES, COLUMNS), shapes, common))
    if profile == "normal":
        operands = [ordinary(fmt, axes, rng.normal(size=shape), rule, allowed) for fmt, axes, shape, rule, allowed in zip(
            fmts, (LINES, COLUMNS), shapes, rules, codes)]
    elif profile == "pairs":
        operands = _pairs(fmts, shapes, rng, types, turn, common)
    elif profile == "cancel":
        operands = _cancelling(fmts, shapes, rng, common)
    elif profile.startswith("select"):
        seen = int(profile == "select_b")      # the operand whose codes are observed
        operands = [draw(fmt, axes, shape, rng, profile="corners", **more) for fmt, axes, shape, more in each]
        fmt, axes, shape, more = each[1 - seen]
        other = np.abs(decode(codes[seen], fmts[seen].element)).max()
        numbers = _largest_powers(fmt, codes[1 - seen], other, types, shapes[0][1])
        operands[1 - seen] = _selector(fmt, axes, shape, rng, numbers, **more)
    else:
        operands = [draw(fmt, axes, shape, rng, profile=profile, **more) for fmt, axes, shape, more in each]
    fit(types, fmts, operands)
    return operands


def start(kind, shape, rng):
    """The numbers that a sum starts from, from far below its terms to as large as they are."""
    if isinstance(kind, IntegerType):
        return rng.integers(max(kind.min, -1 << 20), min(kind.max, 1 << 20), size=shape, endpoint=True) & ((1 << kind.bits) - 1)
    return encode(rng.choice([-1, 0, 1], size=shape) * 2.0 ** rng.uniform(-8, 16, size=shape), kind)


def ordinary(fmt, axes, x, rule, codes):
    """Data as a program has it, converted by the scale rule of the application. A format without scales gets the data as it
    is, or an integer the largest range. A codebook gets entries that lie evenly among the sorted elements it serves."""
    if isinstance(fmt.element, IntegerType):
        x = x * fmt.element.max / np.abs(x).max()
    planes = convert(replace(fmt, codebook=None), x, axes, rule)
    planes["elements"] = np.where(np.isin(planes["elements"], codes), planes["elements"], 0)
    if not fmt.codebook:
        return planes
    codebook = np.zeros(fmt.planes(axes, x.shape)["codebook"][1], np.int64)
    owner = np.broadcast_arrays(*groups(fmt.codebook, axes, x.shape))
    for book in np.ndindex(codebook.shape[:-1]):
        served = planes["elements"][np.logical_and.reduce([place == number for place, number in zip(owner, book)])]
        served = served[np.argsort(decode(served, fmt.element))]
        codebook[book] = served[np.linspace(0, len(served) - 1, fmt.codebook.entries).round().astype(int)]
    return convert(fmt, x, axes, rule, codebook=codebook)


def fit(types, fmts, operands, *, slack=1 / 16, rounds=200):
    """Shrink the operands of a matrix product until every partial sum fits its type. Returns how many codes changed.

    The bound adds magnitudes, so it holds for all signs and any rounding."""
    window, changed = len(types), 0
    # A partial sum is held by its own type and then converted to the next one.
    limit = np.array([min(kind.max, after.max) for kind, after in zip(types, [*types[1:], types[-1]])], float) * (1 - slack)
    for _ in range(rounds):
        left, right = (np.abs(value(fmt, planes, axes)[0]) for fmt, planes, axes in zip(fmts, operands, (LINES, COLUMNS)))
        terms = left[:, None, :] * right.T[None, :, :]
        m, n, k = terms.shape
        terms = np.pad(terms, ((0, 0), (0, 0), (0, -k % window))).reshape(m, n, -1, window)
        over = (np.cumsum(terms, -1) > limit).any(-1)
        if not over.any():
            return changed
        # Every term of a sum that is too large, if it is within a factor of two of the largest one in it.
        i, j, group, place = np.nonzero(over[..., None] & (terms * 2 >= terms.max(-1, keepdims=True)) & (terms > 0))
        depth = group * window + place
        blame = [np.zeros_like(left, int), np.zeros_like(right, int)]
        np.add.at(blame[0], (i, depth), 1)
        np.add.at(blame[1], (depth, j), 1)
        first, second = blame[0][i, depth], blame[1][depth, j]
        in_a = (first > second) | (first == second) & (left[i, depth] >= right[depth, j])
        changed += _halve(fmts[0], operands[0], set(zip(i[in_a], depth[in_a])), LINES)
        changed += _halve(fmts[1], operands[1], set(zip(depth[~in_a], j[~in_a])), COLUMNS)
    raise ValueError("the operands could not be made small enough")


def _halve(fmt, planes, cells, axes):
    kind = fmt.element
    for cell in cells:
        target, plane = cell, planes["elements"]
        if fmt.codebook:       # an entry is shared, so its value changes for every element that points to it
            sizes = dict(fmt.codebook.block)
            book = (0 if sizes.get(axis, 1) is None else place // sizes.get(axis, 1) for axis, place in zip(axes, cell))
            target, plane = (*book, planes["elements"][cell]), planes["codebook"]
        half = decoded(kind)[plane[target]] / 2
        plane[target] = kind.encode(int(half) if isinstance(kind, IntegerType) else half) if abs(half) >= getattr(
            kind, "min_normal", 1) else 0
    return len(cells)


def scale(kind, rng, turn=0):
    """The code of a power of two in a type that only has these: 1, the smallest, the largest, or one near 1."""
    one = kind.encode(1.0)
    return np.asarray([one, 0, kind._finite_codes - 1, one + rng.integers(-8, 8, endpoint=True)][turn % 4])


def elementwise(kind, shape, rng, profile, *, turn=0, side=0):
    """The codes of one operand of an operation on single elements. ``side`` counts the operands."""
    codes = np.arange(1 << kind.bits) if kind.bits <= 16 else None
    if codes is not None:
        codes = codes[np.isfinite(decoded(kind))]
    if profile == "every code":
        return np.resize(np.roll(codes, -turn * int(np.prod(shape, dtype=int))), shape)
    if profile == "pairs":     # the first operand changes along the last index and the second one along the first
        special = corners(kind, codes if codes is not None else [c for group in classes(kind).values() for c in group])
        if not shape:
            return np.asarray(special[turn % len(special)])
        place = np.indices(shape)[0 if side else -1]
        return np.asarray(special)[(place + turn) % len(special)]
    if isinstance(kind, IntegerType):
        low, high = (kind.min, kind.max) if kind.bits <= 16 else (-1 << kind.bits - 2, 1 << kind.bits - 2)
        if profile == "small":
            low, high = max(low, -100), min(high, 100)
        return rng.integers(low, high, size=shape, endpoint=True) & ((1 << kind.bits) - 1)
    if profile == "random" and codes is not None:
        return rng.choice(codes, size=shape)
    low, high = {"small": (-4, 0)}.get(profile, (-4, 4))
    signs = [-1, 1] if kind.signed else [1]
    sign = rng.choice(signs, size=shape)
    if profile == "one sign" and shape:      # nine of ten in a row, so that the terms of a sum do not cancel
        sign = np.where(rng.random(shape) < 0.9, rng.choice(signs, size=(shape[0], *[1] * (len(shape) - 1))), sign)
    return np.vectorize(kind.encode)(sign * 2.0 ** rng.uniform(low, high, size=shape))
