"""Scalar arithmetic, numerical equivalence, format inference and accumulator exits."""

from __future__ import annotations

from collections.abc import Mapping

from ..views import Numerics, Record, requirements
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
    functions: Record | None = None,
    reductions: Record | None = None,
    policy: Record | None = None,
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
        "functions": {} if functions is None else functions,
        "reductions": {} if reductions is None else reductions,
        "policy": {} if policy is None else policy,
        "unresolved": requirements(unresolved),
    }
    if readouts is not None:
        record["readouts"] = readouts
    if elementwise is not None:
        record["elementwise"] = elementwise
    if regression is not None:
        record["regression"] = regression
    return record
