"""The result an operation must give, from its description alone.

* A matrix product follows its entry of ``products`` in ``nums.py``, bit for bit.
* A block-scaled result that the device converts follows its ``scale_rule`` and the entry of ``conversions``.
* Everything else is the meaning of its steps in :mod:`merlin.contracts.numerics.computations`, computed in float64 and
  rounded once to the format of the result. With a ``tolerance`` the device may be that far off.
* A conversion can have a scale, a power of two. The tests draw the smallest and the largest one too, and operands that give
  numbers of ordinary size. The absolute part of the tolerance is about the narrow format, so the scale changes it with them.

Some results cannot be judged, and they are marked instead of guessed: a partial sum that left its type, a number that is not
defined, one outside of the ``domain`` of the operation, a number the result format does not have when no step says how to round it, one beyond 32 bits that becomes an
integer, and a number that a rounding error inside the operation already moves by half the tolerance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from merlin.contracts.block_scales import OPERANDS, scale_rule
from merlin.contracts.isa.computations import (
    COMPUTATIONS, CONTRACTION, CONTRACTIONS, CONVERSION, CONVOLUTION, ELEMENTWISE, MOVEMENT, POOLING, REDUCTION,
)
from merlin.contracts.isa.operations import options, steps
from merlin.contracts.numerics.arrays import convert, decode, encode, value
from merlin.contracts.numerics.computations import REFERENCES
from merlin.contracts.numerics.data_format import IntegerType, only_scales
from merlin.contracts.numerics.product import multiply

from . import samples
from .sizes import Unsupported, renamed, terms, undecided

# region 1. Which operations have a known result

# Moves whose result has the numbers of the operand at the places that the indices of the operation give.
PLACED = {"copy", "transpose", "broadcast", "fill"}


def computes(kind):
    """Whether ``meaning`` has the result of a kind. It works on numbers and on the indices of the operands. It has no bits, no
    truth values, and no parameter that is not an operand."""
    found = COMPUTATIONS[kind]
    if found.group == MOVEMENT:
        return kind in PLACED
    return kind != "bitcast" and "f" in found.elements and set(found.attributes) <= {"axes", "dtype"}


def start_of(target, operation, row):
    """The operand that a sum always starts from, or None. With an option to accumulate, a use starts from 0."""
    init = target.operations[operation].get("init")
    return None if any(name.endswith("accumulate") for name in options(target.isa, operation, row)) else init


def unknown(target, operation, row):
    """Why the description does not give the result of this format row, or None if it does."""
    record = target.operations[operation]
    maps, results, kinds = record["operands"], record["results"], steps(record)
    if any(not re.fullmatch(r"\w+", index) for indices in maps.values() for index in indices):
        return "an operand has an index that is an expression, which the generator does not handle yet"
    if left := [name for name in undecided(target, operation, row) if not name.endswith("_stride")]:
        return f"it depends on registers that the description leaves open: {', '.join(left)}"
    groups = {COMPUTATIONS[kind].group for kind in kinds}
    if set(kinds) & CONTRACTIONS:
        if kinds != ["matmul"] or "product" not in record:
            return f"nums.py has no arithmetic for its {kinds[0]}"
        if record.get("init") not in (None, *results):
            return f"it starts from {record['init']}, which the generator does not handle yet"
        total = target.design.numerics["products"][record["product"]]["total"]
        if row[results[0]] != total and "scale_rule" not in record:
            return f"nothing says how the sum becomes {row[results[0]]}"
    elif not groups <= {ELEMENTWISE, REDUCTION, MOVEMENT, CONVERSION} or not all(map(computes, kinds)):
        return f"the generator does not handle {', '.join(kinds)} yet"
    for name in results:
        fmt = target.formats[row[name]]
        if fmt.scales and "scale_rule" not in record:
            return f"it does not name the rule for the scales of {name}"
        if fmt.codebook:
            return f"the description does not say where the device keeps the codebook of {name}"
    return None


# endregion

# region 2. Values for the operands

def profiles(target, operation, row, sizes):
    """The value profiles of an operation, and how often each one is repeated with other values: {profile: turns}"""
    record = target.operations[operation]
    arrays = [name for name in inputs(record) if record["operands"][name]]
    fmts = [target.formats[row[name]] for name in arrays]
    if set(steps(record)) & CONTRACTIONS:
        return dict.fromkeys(samples.PRODUCT_PROFILES, len(samples.SCALES) if fmts[0].scales else 1)
    if set(steps(record)) <= {"copy", "transpose", "fill"}:
        return {"random": 1}
    scalars = [name for name in inputs(record) if not record["operands"][name]]
    if len(arrays) == 1 and not scalars and fmts[0].element.bits <= 16 and not any(
            COMPUTATIONS[kind].group == REDUCTION for kind in steps(record)):
        count = np.prod([sizes[index] for index in record["operands"][arrays[0]]], dtype=int)
        return {"every code": int(-(-(1 << fmts[0].element.bits) // count))}
    found = {"pairs": 4 if scalars else 1, "close": 1, "one sign": 1, "small": 1, "random": 1}
    if isinstance(fmts[0].element, IntegerType):
        del found["close"], found["one sign"]
    return found


def inputs(record):
    """The operands a use reads, without fixed ones and without the start of a sum."""
    return [name for name in record["operands"]
            if name not in (*record["results"], *record.get("constants", {}), record.get("init"))]


def draw(target, operation, row, sizes, rng, profile="random", turn=0):
    """The codes of every operand a use reads: {operand: planes}"""
    record = target.operations[operation]
    fmts = {name: target.format(operation, name, row[name]) for name in inputs(record)}
    shapes = {name: tuple(sizes[index] for index in record["operands"][name]) for name in fmts}
    if set(steps(record)) & CONTRACTIONS:
        names, order = list(fmts), _product_axes(record)
        rules = [scale_rule(target.design, row[name], side) for name, side in zip(names, OPERANDS)]
        # The generator draws [m, k] and [k, n] and turns them into the order the operation has.
        axes = [order[name] for name in names]
        straight = [renamed(fmts[name], dict(zip(record["operands"][name], role))) for name, role in zip(names, axes)]
        size = {role: extent for name, role in zip(names, axes) for role, extent in zip(role, shapes[name])}
        drawn = samples.contraction(target.design.numerics["products"][record["product"]], straight, [
            tuple(size[role] for role in roles) for roles in (samples.LINES, samples.COLUMNS)], rng, profile=profile,
            turn=turn, rules=rules)
        found = {name: planes if tuple(role) in (samples.LINES, samples.COLUMNS) else {
            key: np.swapaxes(plane, 0, 1) for key, plane in planes.items()} for name, role, planes in zip(names, axes, drawn)}
        if start := start_of(target, operation, row):
            found[start] = {"elements": samples.start(target.formats[row[start]].element, tuple(
                sizes[index] for index in record["operands"][start]), rng)}
        return found
    drawn = {}
    for side, (name, fmt) in enumerate(fmts.items()):
        if fmt.scales or fmt.codebook:
            drawn[name] = samples.draw(fmt, record["operands"][name], shapes[name], rng, codes=np.flatnonzero(
                np.isfinite(decode(np.arange(1 << fmt.element.bits), fmt.element))))
        elif name == scale_of(record, fmts):
            drawn[name] = {"elements": samples.scale(fmt.element, rng, turn)}
        else:
            codes = samples.elementwise(fmt.element, shapes[name], rng, profile, turn=turn, side=side)
            if name == "scale":      # a scale is positive
                codes = encode(np.abs(decode(codes, fmt.element)), fmt.element)
            drawn[name] = {"elements": codes}
    if (scale := scale_of(record, fmts)) and "quantize" in steps(record):       # the result has the size of the drawn number
        name, kind = next(iter(fmts)), next(iter(fmts.values())).element
        factor = _factor(record, float(decode(drawn[scale]["elements"], fmts[scale].element)))
        drawn[name] = {"elements": encode(decode(drawn[name]["elements"], kind) / factor, kind)}
    return drawn


def scale_of(record, fmts):
    """The operand that is the scale of a conversion, or None. Its type only has powers of two. ``fmts`` has the formats."""
    return next((name for name, fmt in fmts.items() if not record["operands"][name] and only_scales(fmt.element)), None)


def _factor(record, scale):
    """What an operation multiplies its first operand by."""
    return 1 / scale if steps(record) == ["quantize"] else scale


def _product_axes(record):
    """Which of m, k and n each index of a matrix product is: {operand: ["m", "k"]}"""
    (a, b), result = inputs(record)[:2], record["operands"][record["results"][0]]
    roles = {result[0]: "m", result[1]: "n"}
    return {name: [roles.get(index, "k") for index in record["operands"][name]] for name in (a, b)}

# endregion

# region 3. Results


@dataclass
class Result:
    planes: dict               # integer codes
    known: np.ndarray          # which elements can be judged
    tolerance: dict | None     # {"relative", "absolute"}, or None for equal numbers


def results(target, operation, row, sizes, drawn, codebook=None):
    """{result operand: Result}. A result of codebook indices needs the ``codebook`` that the device holds."""
    record, numerics = target.operations[operation], target.design.numerics
    values = {name: np.multiply(*value(target.format(operation, name, row[name]), planes, record["operands"][name]))
              for name, planes in drawn.items()}
    if set(steps(record)) & CONTRACTIONS:
        exact, known = _contraction(target, operation, row, drawn)
    else:
        last = target.formats[row[record["results"][-1]]]
        element = None if last.scales else last.element      # block-scaled numbers are rounded further down
        exact, known = meaning(record, values, sizes, element), {}
    tolerance = numerics["tolerances"][record["tolerance"]] if "tolerance" in record else None
    counts = dict.fromkeys(values, tolerance["absolute"]) if tolerance else {}      # the smallest numbers that count
    if tolerance and (scale := scale_of(record, fmts := {name: target.formats[row[name]] for name in values})):
        name, factor = next(iter(values)), _factor(record, float(values[scale]))
        counts[scale] = 0
        if "quantize" in steps(record):
            counts[name] = max(counts[name] / factor, fmts[name].element.min_normal)
        else:
            tolerance = {**tolerance, "absolute": max(tolerance["absolute"] * factor, element.min_normal)}
    found = {}
    for name, number in exact.items():
        fmt, sure = target.format(operation, name, row[name]), np.isfinite(number) | np.isinf(number)
        for operand, (low, high) in record.get("domain", {}).items():
            inside = values[operand] if operand in values else meaning(record, values, sizes)[operand]
            sure &= (inside >= (-np.inf if low is None else low)) & (inside <= (np.inf if high is None else high))
        number = np.where(sure, number, 0)
        rule = numerics["scale_rules"][record["scale_rule"]] if fmt.scales else None
        planes = convert(fmt, number, record["operands"][name], rule, numerics.get("conversions", {}).get(row[name]),
                         codebook)
        if name in known:
            sure &= known[name]
        elif tolerance:
            sure &= _steady(record, values, sizes, element, name, number, tolerance, counts)
        elif "quantize" not in steps(record) and not fmt.scales:
            sure &= decode(planes["elements"], fmt.element) == number
        elif isinstance(fmt.element, IntegerType):       # C leaves this conversion open, and the functional models are C
            sure &= np.abs(meaning(record, values, sizes)[name]) < 2.0**31
        found[name] = Result(planes, sure, tolerance)
    return found


def _contraction(target, operation, row, drawn):
    record = target.operations[operation]
    rule, axes, sides = target.design.numerics["products"][record["product"]], _product_axes(record), []
    for name, order in axes.items():
        parts = value(target.format(operation, name, row[name]), drawn[name], record["operands"][name])
        sides.append([part if tuple(order) in (samples.LINES, samples.COLUMNS) else part.T for part in parts])
    (a, scale_a), (b, scale_b) = sides
    kind, first = target.formats[rule["total"]].element, start_of(target, operation, row)
    total, inside = multiply(rule, kind, a, b, scale_a, scale_b, start=first and decode(drawn[first]["elements"], kind))
    return {record["results"][0]: np.where(inside, total, 0)}, {record["results"][0]: inside}


def meaning(record, values, sizes, element=None):
    """The exact results of an operation on numbers: {result: float64}. ``element`` is the type a ``quantize`` step rounds to.

    Every operand is an array with the indices that the operation gives it. A sum starts from 0 without its ``init``."""
    maps, names, init = record["operands"], record["results"], record.get("init")
    loops = list(dict.fromkeys(name for axes in maps.values() for index in axes for name in terms(index)[0]))
    given = {name: _on_loops(np.asarray(x, float), maps[name], loops, sizes)
             for name, x in {**record.get("constants", {}), **values}.items()}
    free = {name: given[name] for name in maps if name in given and name not in (*names, init)}
    summed = tuple(place for place, index in enumerate(loops) if index not in maps[names[-1]])
    now, done = [], []
    for kind in steps(record):
        function = COMPUTATIONS[kind]
        for name in list(free)[:len(function.operands) - function.optional - len(now)]:
            now.append(free.pop(name))
        if function.group == CONVERSION:
            factor = free.pop("scale", 1.0)
            x = now[0] / factor if kind == "quantize" else now[0] * factor
            now = [decode(encode(x, element), element) if kind == "quantize" and element else x]
        elif function.group in (CONTRACTION, CONVOLUTION):
            now = [np.sum(now[0] * now[1], summed, keepdims=True) + given.get(init, 0)]
        elif function.group == POOLING:
            now = [getattr(np, kind.rpartition("_")[2])(*now, summed, keepdims=True)]
        elif function.group == REDUCTION:
            now = [np.expand_dims(REFERENCES[kind](*now, summed), summed)]
        elif function.group != MOVEMENT:
            now = [REFERENCES[kind](*now)]
        done.append(now[0])
    # With two results, the last step gives the second one and the step before it the first.
    return {name: _result(x, maps[name], loops, sizes) for name, x in zip(reversed(names), reversed(done))}


def _on_loops(x, axes, loops, sizes):
    """An operand with one axis for each index of the operation, of size one where it does not have the index."""
    grid = {index: np.arange(sizes[index]).reshape([-1 if index == other else 1 for other in loops]) for index in loops}
    places = []
    for factors, subtracted in map(terms, axes):
        if any(sizes[name] for name in subtracted):
            raise Unsupported("the meaning of padding is not written down")
        places.append(sum(grid[index] * (sizes[factor] if factor else 1) for index, factor in factors.items()))
    return x[tuple(places)] if places else x


def _result(x, axes, loops, sizes):
    x = np.broadcast_to(x, [sizes[index] if index in axes else 1 for index in loops])
    kept = [index for index in loops if index in axes]
    return np.transpose(x.reshape([sizes[index] for index in kept]), [kept.index(index) for index in axes])


def _steady(record, values, sizes, element, name, exact, tolerance, counts):
    """Which results stay within half the tolerance when the operands change a little.

    ``counts`` has the smallest number that counts of each operand. One below it may be taken for zero. An
    operation of several steps, or a sum, rounds in between. The error of that is like a change of its operands by half a
    step, in the directions that add up. ``exp(a - b)`` with large ``a`` and ``b`` is not judged for this reason. A power of two
    in front of a conversion rounds nothing."""
    changed = [{key: np.where(np.abs(x) < counts[key], 0, x) for key, x in values.items()}]
    groups = [COMPUTATIONS[kind].group for kind in steps(record)]
    if len(groups) - (CONVERSION in groups) > 1 or groups[0] == REDUCTION:
        half = 2.0 ** -(element.mantissa_bits + 1)
        changed += [{key: x + sign * (-1) ** place * half * np.abs(x) for place, (key, x) in enumerate(values.items())}
                    for sign in (1, -1)]
    steady = np.ones(np.shape(exact), bool)
    for operands in changed:
        other = meaning(record, operands, sizes, element)[name]
        steady &= within(other, exact, {key: part / 2 for key, part in tolerance.items()}, element)
    return steady


def within(found, wanted, tolerance, element):
    """Whether numbers are close enough. An infinity counts as the largest number of the type."""
    found, wanted = (np.clip(x, -element.max, element.max) for x in (found, wanted))
    return np.abs(found - wanted) <= tolerance["relative"] * np.abs(wanted) + tolerance["absolute"]

# endregion
