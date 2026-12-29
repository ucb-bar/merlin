"""Bounded CPU witnesses for static, signed-integer indexed equations.

Both evaluators compute mathematical integers. The output policy checks or
wraps the final value, never the input reads or intermediate reductions.
These witnesses do not exercise a compiler, simulator, or hardware.
"""

from __future__ import annotations

import json
from math import prod
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from merlin.contracts.indexed import Access, Axis, Equation
from merlin.contracts.views import Record

Array = NDArray[np.int8 | np.int32]
_MAX_ITERATIONS = 1 << 18
_MAX_ELEMENTS = 1 << 20
_MAX_RANK = 16


def check_domain(equation: Equation) -> None:
    if {equation.numerical_policy, *equation.input_policies} - {"exact", "wrap"}:
        raise ValueError("indexed CPU checks support only exact and wrap policies")
    tensors = (*equation.inputs, equation.output.tensor)
    if any(t.dtype not in ("int8", "int32") for t in tensors):
        raise ValueError("indexed CPU checks support only int8 and int32")
    if (len(equation.axes) > _MAX_RANK or any(len(t.shape) > _MAX_RANK for t in tensors)
            or prod(a.extent for a in equation.axes) > _MAX_ITERATIONS
            or sum(prod(t.shape) for t in tensors) > _MAX_ELEMENTS):
        raise ValueError("equation exceeds bounded CPU witness budget")


def _read(access: Access, array: Array, point: dict[Axis, int]) -> int:
    indices = tuple(i.offset + sum(point[a] * c for a, c in i.terms) for i in access.indices)
    return int(array[indices])


def _scalar(equation: Equation, operands: tuple[Array, ...]) -> Array:
    """Interpret the authored equation directly, without generated compiler maps."""
    result = equation.output.tensor
    values: Array = np.empty(result.shape, dtype=result.dtype)
    limits = np.iinfo(values.dtype)
    axes = equation.axes
    reduction = tuple(a.extent for a in axes[values.ndim:])
    op = equation.op
    expr = equation.value
    reads = (expr,) if isinstance(expr, Access) else expr.arguments
    for out in np.ndindex(values.shape):
        total: int | None = None
        for inner in np.ndindex(reduction):
            point = dict(zip(axes, out + inner, strict=True))
            x = _read(reads[0], operands[0], point)
            if op in ("mul", "sum_product"):
                x *= _read(reads[1], operands[1], point)
            elif op == "add":
                x += _read(reads[1], operands[1], point)
            elif op == "sub":
                x -= _read(reads[1], operands[1], point)
            elif op == "max_zero":
                x = max(x, 0)
            elif op not in ("max", "sum", "transpose", "identity", "gather"):
                raise ValueError(f"unsupported indexed operation {op}")
            if total is None:
                total = x
            elif op == "max":
                total = max(total, x)
            else:
                total += x
        if total is None:
            raise ValueError("empty indexed iteration domain")
        if not limits.min <= total <= limits.max:
            if equation.numerical_policy == "exact":
                raise ValueError(f"{result.name}{out}: exact output {total} overflows {result.dtype}")
            total = (total - limits.min) % (1 << limits.bits) + limits.min
        values[out] = total
    return values


def _vectorized(equation: Equation, operands: tuple[Array, ...]) -> Array:
    """Run the compiler's affine maps with NumPy broadcasting and exact object arithmetic."""
    domain = tuple(axis.extent for axis in equation.axes)
    grid = np.indices(domain, sparse=True)
    inputs = []
    for array, mapping in zip(operands, equation.node().index_maps[:-1], strict=True):
        indices = []
        for row, offset in zip(mapping.coefficients, mapping.offsets, strict=True):
            coordinate = np.asarray(offset, dtype=np.int64)
            for c, axis, size in zip(row, grid, domain, strict=True):
                if c and size > 1:
                    coordinate = coordinate + c * axis
            indices.append(coordinate)
        inputs.append(np.broadcast_to(array[tuple(indices)], domain).astype(object))

    result = equation.output.tensor
    reduction = tuple(range(len(result.shape), len(domain)))
    x = inputs[0]
    match equation.op:
        case "identity" | "transpose" | "gather":
            value = x
        case "add":
            value = np.add(x, inputs[1])
        case "sub":
            value = np.subtract(x, inputs[1])
        case "mul":
            value = np.multiply(x, inputs[1])
        case "max_zero":
            value = np.maximum(x, 0)
        case "max":
            value = np.max(x, axis=reduction)
        case "sum":
            value = np.sum(x, axis=reduction, dtype=object)
        case "sum_product":
            value = np.sum(x * inputs[1], axis=reduction, dtype=object)
        case _:
            raise ValueError(f"unsupported indexed operation {equation.op}")
    wide = np.asarray(value, dtype=object)
    limits = np.iinfo(result.dtype)
    if equation.numerical_policy == "wrap":
        modulus = 1 << limits.bits
        residues = wide % modulus
        wide = np.where(residues > limits.max, residues - modulus, residues)
    elif np.any(wide < limits.min) or np.any(wide > limits.max):
        raise ValueError("exact vectorized output overflow")
    return np.asarray(wide, dtype=result.dtype)


def evaluate(equation: Equation, operands: tuple[Array, ...]) -> Array:
    """Check a single concrete input. Repeated tensor names denote the same data."""
    check_domain(equation)
    if not isinstance(operands, tuple) or len(operands) != len(equation.inputs):
        raise ValueError("one array required for each input port")
    seen: dict[str, Array] = {}
    for tensor, array in zip(equation.inputs, operands, strict=True):
        if not isinstance(array, np.ndarray) or array.shape != tensor.shape or array.dtype != np.dtype(tensor.dtype):
            raise ValueError(f"{tensor.name}: input shape or dtype mismatch")
        if not np.array_equal(seen.setdefault(tensor.name, array), array):
            raise ValueError(f"{tensor.name}: repeated reads must have identical data")
    expected = _scalar(equation, operands)
    observed = _vectorized(equation, operands)
    if not np.array_equal(expected, observed):
        raise ValueError("indexed scalar and NumPy checks disagree")
    return expected


def exercise(equation: Equation, folder: Path, rng: np.random.Generator) -> Record:
    """Save one reproducible CPU witness, with input ports in equation order."""
    check_domain(equation)
    samples: dict[str, Array] = {}
    for tensor in equation.inputs:
        if tensor.name not in samples:
            samples[tensor.name] = rng.integers(-3, 4, size=tensor.shape).astype(tensor.dtype)
    operands = tuple(samples[t.name] for t in equation.inputs)
    expected = evaluate(equation, operands)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "equation.json").write_text(json.dumps(equation.record(), indent=2) + "\n", encoding="utf-8")
    archive = folder / "tensors.npz"
    if len(operands) == 1:
        np.savez(archive, input0=operands[0], expected=expected)
    else:
        np.savez(archive, input0=operands[0], input1=operands[1], expected=expected)
    return {
        "status": "evaluated", "directory": folder.name, "operation": equation.op,
        "execution": "cpu", "device_executed": False, "checks": ["scalar", "numpy"],
        "output_elements": expected.size,
    }
