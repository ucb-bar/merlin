"""Scalar arithmetic, numerical equivalence, format inference and accumulator exits."""

from __future__ import annotations

from ..views import Numerics


def numerical_contract(target: str, *, formats: dict, functions: dict, reductions: dict, policy: dict, unresolved: tuple[str, ...] | list[str],
                       readouts: dict | None = None, elementwise: dict | None = None, regression: dict | None = None) -> Numerics:
    """Serialize the numerical view shared by scalar and externally evaluated reductions."""
    record: Numerics = dict(schema="merlin.design.nums", target=target, formats=formats, functions=functions,
                  reductions=reductions, policy=policy, unresolved=list(unresolved))
    if readouts is not None:
        record["readouts"] = readouts
    if elementwise is not None:
        record["elementwise"] = elementwise
    if regression is not None:
        record["regression"] = regression
    return record
