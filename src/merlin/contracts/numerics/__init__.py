"""Scalar arithmetic, numerical equivalence, format inference and accumulator exits."""

from __future__ import annotations

from collections.abc import Mapping

from ..views import Numerics, Record
from .declarations import BinaryFloat


def _formats(formats: Mapping[str, BinaryFloat | Record]) -> Record:
    result: Record = {}
    for name, layout in formats.items():
        if not isinstance(layout, (BinaryFloat, dict)):
            raise TypeError(f"{name} needs a numerical format")
        result[name] = layout.record() if isinstance(layout, BinaryFloat) else layout
    return result


def numerical_contract(
    target: str,
    *,
    formats: Mapping[str, BinaryFloat | Record],
    functions: Record,
    reductions: Record,
    policy: Record,
    unresolved: tuple[str, ...] | list[str],
    readouts: Record | None = None,
    elementwise: Record | None = None,
    regression: Record | None = None,
) -> Numerics:
    """Serialize the numerical view shared by scalar and externally evaluated reductions."""
    record: Numerics = {
        "schema": "merlin.design.nums",
        "target": target,
        "formats": _formats(formats),
        "functions": functions,
        "reductions": reductions,
        "policy": policy,
        "unresolved": list(unresolved),
    }
    if readouts is not None:
        record["readouts"] = readouts
    if elementwise is not None:
        record["elementwise"] = elementwise
    if regression is not None:
        record["regression"] = regression
    return record
