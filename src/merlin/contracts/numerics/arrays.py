"""Evaluate validated scalar equations on batches with exactly the scalar i64 semantics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .arithmetic import _BINARY, _COMPARE

Words = NDArray[np.int64]


def batch(record: Mapping[str, Any], values: tuple[int | NDArray[Any], ...]) -> Words:
    """Called with the validated snapshot owned by ScalarEvaluator."""
    if len(values) != len(record["arguments"]):
        raise ValueError("wrong number of scalar operands")
    bound = {}
    for (name, bits, signed), source in zip(record["arguments"], values, strict=True):
        value = np.asarray(source)
        lo = -(1 << (bits - 1)) if signed else 0
        hi = (1 << (bits - int(signed))) - 1
        if value.dtype.kind not in "iu" or (value.size and (int(value.min()) < lo or int(value.max()) > hi)):
            raise ValueError(f"{name}: operand does not fit its declared type")
        bound[name] = np.asarray(value, dtype=np.int64)
    shape = np.broadcast_shapes(*(v.shape for v in bound.values()))
    binary = dict(_BINARY.values())
    comparisons = dict(_COMPARE.values())

    def execute(expr: list[Any]) -> Words:
        op, *args = expr
        if op == "arg":
            return bound[args[0]]
        if op == "const":
            return np.asarray(args[0], dtype=np.int64)
        if op == "select":
            return np.where(execute(args[0]), execute(args[1]), execute(args[2]))
        if op == "compare":
            value = comparisons[args[0]](execute(args[1]), execute(args[2]))
        else:
            value = binary[op](execute(args[0]), execute(args[1]))
        return np.asarray(value, dtype=np.int64)

    # Each intermediate has signed i64 storage, including comparison results.
    # Both arms of a select are total because shifts are checked before evaluation.
    with np.errstate(over="ignore"):
        raw = execute(record["expression"])
        width, signed = record["result"]
        narrowed = raw & ((1 << width) - 1)
        if signed:
            sign = 1 << (width - 1)
            narrowed = (narrowed ^ sign) - sign
    return np.broadcast_to(narrowed, shape)
