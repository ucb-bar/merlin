"""Widen a capsule's stimulus until its expected result can show a wrong program.

A capsule proves nothing about an operand that zeros could replace, about the place of elements that are all equal, or
about a narrow readout that never clamps or always does. The expected result shows each of these gaps, so this module
looks for them there and draws from a wider range when that closes one. What no range shows is recorded on the capsule.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from merlin.runtime.commandbuffer import STIMULUS_RANGE_KEY, stimulus_range
from merlin.targetgen.input_palette import SCHEMA

#: The field that records, by operand or result name, what the expected results cannot show.
NOT_SHOWN_KEY = "not_shown"
ACTS_AS_ZERO = "zeros in its place give the same results"
ALL_EQUAL = "all its elements are equal"
NEVER_CLAMPS = "no element is outside the range of the narrow result"
ALWAYS_CLAMPS = "every element is outside the range of the narrow result"

Golden = Callable[[dict], Mapping[str, Any]]


def signed_range(dtype: str) -> tuple[int, int] | None:
    """The values of a signed integer type such as ``i8``, and ``None`` for any other type."""
    if not dtype.startswith("i") or not dtype[1:].isdigit():
        return None
    return -(1 << (int(dtype[1:]) - 1)), (1 << (int(dtype[1:]) - 1)) - 1


def with_zeros(cap: dict, name: str) -> dict:
    declared = (cap.get("input_palette") or {}).get("inputs", [])
    zeros = {"name": name, "axis": "linear", "values": [0], "offset": 0}
    return {**cap, "input_palette": {"schema": SCHEMA, "inputs": [r for r in declared if r["name"] != name] + [zeros]}}


def _with_wide_results(cap: dict) -> dict | None:
    """The same operation without its narrow result types, or ``None`` if it names none."""
    wide = copy.deepcopy(cap)
    attributes = wide["operation"].get("attributes") or {}
    rows = [row for row in (attributes, *(attributes.get("matmuls") or ())) if row.get("output_dtype") == "i8"]
    for row in rows:
        row["output_dtype"] = "i32"
    return wide if rows else None


def _same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(np.array_equal(np.asarray(left[name]), np.asarray(right[name])) for name in left)


def _clamped(cap: dict, results: Mapping[str, Any], golden: Golden) -> np.ndarray:
    """For each result element, whether the narrow result type changed it."""
    elements = _elements(results)
    case = (cap["operation"].get("attributes") or {}).get("case")
    if case is not None:
        exits = [sibling["exit"] for sibling in case.get("siblings") or [case]]
        narrow = [
            np.full(np.size(values), exit_ == "requant") for values, exit_ in zip(results.values(), exits, strict=True)
        ]
        return np.isin(elements, signed_range("i8")) & np.concatenate(narrow)
    wide = _with_wide_results(cap)
    if wide is None:
        return np.zeros(elements.shape, bool)
    try:
        return elements != _elements(golden(wide))
    except ValueError:
        return np.zeros(elements.shape, bool)  # The operation has no wide form, so it does not narrow anything.


def _elements(results: Mapping[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(values).reshape(-1) for values in results.values()])


def not_shown(cap: dict, golden: Golden, *, may_clamp: bool) -> dict[str, str]:
    """What the expected results of ``cap`` cannot show, by operand or result name, and why."""
    results = golden(cap)
    found = {
        leaf["name"]: ACTS_AS_ZERO for leaf in cap["inputs"] if _same(results, golden(with_zeros(cap, leaf["name"])))
    }
    for name, values in results.items():
        elements = np.asarray(values)
        if elements.size > 1 and elements.min() == elements.max():
            found[name] = ALL_EQUAL
    if may_clamp:
        clamped = _clamped(cap, results, golden)
        if clamped.all() or not clamped.any():
            found["clamp"] = ALWAYS_CLAMPS if clamped.all() else NEVER_CLAMPS
    return found


def _ranges(cap: dict) -> list[tuple[int, int]]:
    """The declared range, then twice as wide each time, up to the narrowest operand type.

    A symmetric range stays symmetric, because its author wanted products without a mean.
    """
    low, high = stimulus_range({"params": {STIMULUS_RANGE_KEY: cap.get(STIMULUS_RANGE_KEY)}})
    types = [ends for leaf in cap["inputs"] if (ends := signed_range(str(leaf["dtype"]))) is not None]
    if not types:
        return [(low, high)]
    least, most = max(ends[0] for ends in types), min(ends[1] for ends in types)
    ranges = [(low, high)]
    while ranges[-1][0] > least and ranges[-1][1] < most:
        low, high = ranges[-1]
        wider = 2 * high + (0 if low == -high else 1)
        ranges.append((max(2 * low, least), min(wider, most)))
    return ranges


def widen(cap: dict, golden: Golden, require_exact: Callable[[dict], Any]) -> dict:
    """``cap`` with the range that hides least, and with a record of what that range still hides.

    A wider range spreads the results until the narrow readout clamps most of them. So the first range that hides least
    is best for a readout that can clamp, and the widest one is best for any other.
    ``require_exact`` raises ``ValueError`` for a stimulus that the declared internal width cannot add up exactly.
    """
    usable = []
    for ends in _ranges(cap):
        candidate = {**cap, STIMULUS_RANGE_KEY: list(ends)}
        try:
            require_exact(candidate)
        except ValueError:
            if not usable:
                raise
            break
        usable.append(candidate)
    widest = usable[-1]
    may_clamp = bool(_clamped(widest, golden(widest), golden).any())
    best, least = usable[0], not_shown(usable[0], golden, may_clamp=may_clamp)
    for candidate in usable[1:] if may_clamp else reversed(usable[1:]):
        if not least:
            break
        found = not_shown(candidate, golden, may_clamp=may_clamp)
        if len(found) < len(least):
            best, least = candidate, found
    if best is usable[0]:
        best = cap
    return {**best, NOT_SHOWN_KEY: least} if least else best
