"""Bounded CPU witnesses for signed-integer equations and FP32 pointwise arithmetic.

Integer evaluators compute mathematical integers. The output policy checks or
wraps the final value, never the input reads or intermediate reductions.
These witnesses do not exercise a compiler, simulator, or hardware.
"""

from __future__ import annotations

import json
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from merlin.contracts.hardware.lanes import Activity
from merlin.contracts.indexed import Access, Axis, Equation
from merlin.contracts.views import Record

Array = NDArray[np.int8 | np.int16 | np.int32 | np.int64 | np.float32]
_MAX_ITERATIONS = 1 << 18
_MAX_ELEMENTS = 1 << 20
_MAX_RANK = 16


def check_domain(equation: Equation) -> None:
    tensors = (*equation.inputs, equation.output.tensor)
    policies = {equation.numerical_policy, *equation.input_policies}
    types = {t.dtype for t in tensors}
    if policies == {"fp32_rne"}:
        if (equation.op not in ("add", "sub", "mul", "fma") or any(t.dtype != "float32" for t in tensors)
                or len(equation.axes) != len(equation.output.tensor.shape)):
            raise ValueError("requires same-type FP32 pointwise arithmetic")
    elif policies - {"exact", "wrap"}:
        raise ValueError("indexed CPU checks support only exact and wrap policies or FP32 RNE")
    elif types - {"int8", "int32"} and (
            policies != {"wrap"} or equation.op not in ("add", "sub", "mul", "minimum", "maximum")
            or types not in ({"int16"}, {"int64"})):
        raise ValueError("int16 and int64 witnesses require a same-width wrapping binary operation")
    if equation.op == "signed_shift" and (len({t.dtype for t in tensors}) != 1 or policies != {"wrap"}):
        raise ValueError("signed shift requires a single wrapping integer type")
    if equation.op == "fma" and policies != {"fp32_rne"}:
        raise ValueError("FMA requires a resolved FP32 rounding mode")
    if (len(equation.axes) > _MAX_RANK or any(len(t.shape) > _MAX_RANK for t in tensors)
            or prod(a.extent for a in equation.axes) > _MAX_ITERATIONS
            or sum(prod(t.shape) for t in tensors) > _MAX_ELEMENTS):
        raise ValueError("equation exceeds bounded CPU witness budget")


def _read(access: Access, array: Array | NDArray[np.uint32], point: dict[Axis, int]) -> int:
    indices = tuple(i.offset + sum(point[a] * c for a, c in i.terms) for i in access.indices)
    return int(array[indices])


def _scalar(equation: Equation, operands: tuple[Array, ...], rounding: int = 0) -> Array:
    """Interpret the authored equation directly, without generated compiler maps."""
    result = equation.output.tensor
    values: Array = np.empty(result.shape, dtype=result.dtype)
    if equation.numerical_policy == "fp32_rne":
        from merlin.tools.cca.fp import RNE, arith

        # Use the authored subscripts and an exact rational oracle, independent of NumPy arithmetic.
        words = values.view(np.uint32)
        raw = tuple(a.view(np.uint32) for a in operands)
        assert not isinstance(equation.value, Access)
        reads = equation.value.arguments
        for index in np.ndindex(result.shape):
            point = dict(zip(equation.axes, index, strict=True))
            args = [_read(access, array, point) for access, array in zip(reads, raw, strict=True)]
            if equation.op == "fma":
                words[index] = arith("madd", 0, args[0], args[1], rounding, args[2])
            else:
                words[index] = arith(equation.op, 0, args[0], args[1], RNE)
        return values
    limits = np.iinfo(result.dtype)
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
            if op in ("mul", "sum_product", "accumulate"):
                x *= _read(reads[1], operands[1], point)
            elif op == "add":
                x += _read(reads[1], operands[1], point)
            elif op == "sub":
                x -= _read(reads[1], operands[1], point)
            elif op == "minimum":
                x = min(x, _read(reads[1], operands[1], point))
            elif op == "maximum":
                x = max(x, _read(reads[1], operands[1], point))
            elif op == "signed_shift":
                width = limits.bits
                count = _read(reads[1], operands[1], point) % width
                x = x >> count if count < width // 2 else x << (width - count)
            elif op == "max_zero":
                x = max(x, 0)
            elif op not in ("min", "max", "sum", "transpose", "identity", "gather"):
                raise ValueError(f"unsupported indexed operation {op}")
            if total is None:
                total = x
            elif op == "min":
                total = min(total, x)
            elif op == "max":
                total = max(total, x)
            else:
                total += x
        if total is None:
            raise ValueError("empty indexed iteration domain")
        if op == "accumulate":
            total += _read(reads[2], operands[2], point)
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
        mapped = np.broadcast_to(array[tuple(indices)], domain)
        inputs.append(mapped if equation.numerical_policy == "fp32_rne" else mapped.astype(object))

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
        case "fma":
            from merlin.verification.reference import _fma_f32

            value = _fma_f32(x, inputs[1], inputs[2])
        case "minimum":
            value = np.minimum(x, inputs[1])
        case "maximum":
            value = np.maximum(x, inputs[1])
        case "signed_shift":
            width = np.iinfo(result.dtype).bits
            count = (inputs[1] + width // 2) % width - width // 2
            value = np.right_shift(np.left_shift(x, np.maximum(-count, 0)), np.maximum(count, 0))
        case "max_zero":
            value = np.maximum(x, 0)
        case "min":
            value = np.min(x, axis=reduction)
        case "max":
            value = np.max(x, axis=reduction)
        case "sum":
            value = np.sum(x, axis=reduction, dtype=object)
        case "sum_product" | "accumulate":
            value = np.sum(x * inputs[1], axis=reduction, dtype=object)
            if equation.op == "accumulate":
                value += inputs[2][(...,) + (0,) * len(reduction)]
        case _:
            raise ValueError(f"unsupported indexed operation {equation.op}")
    if equation.numerical_policy == "fp32_rne":
        return np.asarray(value, dtype=np.float32)
    wide = np.asarray(value, dtype=object)
    limits = np.iinfo(result.dtype)
    if equation.numerical_policy == "wrap":
        modulus = 1 << limits.bits
        residues = wide % modulus
        wide = np.where(residues > limits.max, residues - modulus, residues)
    elif np.any(wide < limits.min) or np.any(wide > limits.max):
        raise ValueError("exact vectorized output overflow")
    return np.asarray(wide, dtype=result.dtype)


def evaluate(equation: Equation, operands: tuple[Array, ...], *, rounding: int | None = None) -> Array:
    """Check a single concrete input. Repeated tensor names denote the same data."""
    if equation.op == "fma" and {equation.numerical_policy, *equation.input_policies} == {"fp32_frm"}:
        if type(rounding) is not int or rounding not in range(5):
            raise ValueError("dynamic FMA requires a live, legal rounding mode")
        equation = replace(equation, numerical_policy="fp32_rne", input_policies=())
    elif rounding is not None:
        raise ValueError("cannot override a static rounding policy")
    check_domain(equation)
    if not isinstance(operands, tuple) or len(operands) != len(equation.inputs):
        raise ValueError("one array required for each input port")
    seen: dict[str, Array] = {}
    for tensor, array in zip(equation.inputs, operands, strict=True):
        if not isinstance(array, np.ndarray) or array.shape != tensor.shape or array.dtype != np.dtype(tensor.dtype):
            raise ValueError(f"{tensor.name}: input shape or dtype mismatch")
        if array.dtype == np.float32 and not np.all(np.isfinite(array)):
            raise ValueError("FP32 witnesses require finite inputs")
        if seen.setdefault(tensor.name, array).tobytes() != array.tobytes():
            raise ValueError(f"{tensor.name}: repeated reads must have identical data")
    if rounding:
        # Only the nearest-even path has an independent vectorized reference.
        return _scalar(equation, operands, rounding)
    expected = _scalar(equation, operands)
    observed = _vectorized(equation, operands)
    if expected.tobytes() != observed.tobytes():
        raise ValueError("indexed scalar and NumPy checks disagree")
    return expected


def evaluate_lanes(equation: Equation, operands: tuple[Array, ...], previous: Array, activity: Activity,
                   *, rounding: int | None = None) -> Array:
    """Apply a direct lane equation only where enabled. Other lanes retain their exact bits."""
    result = equation.output.tensor
    if (result.shape != (activity.width,) or previous.shape != result.shape or previous.dtype != np.dtype(result.dtype)
            or activity.agnostic or len(operands) != len(equation.inputs)
            or any(r.projection() != equation.axes for r in equation.reads)
            or len(equation.axes) != 1 or any(a.shape != result.shape for a in operands)):
        raise ValueError("requires direct single-axis ports and a defined preservation mask")
    enabled = np.array([bool(activity.active >> i & 1) for i in range(activity.width)])
    # Inactive lanes can contain arbitrary payloads, including signaling NaNs.
    safe = tuple(np.where(enabled, array, np.zeros_like(array)) for array in operands)
    updated = evaluate(equation, safe, rounding=rounding)
    return np.where(enabled, updated, previous)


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
    np.savez(archive, **{f"input{i}": a for i, a in enumerate(operands)}, expected=expected)
    return {
        "status": "evaluated", "directory": folder.name, "operation": equation.op,
        "execution": "cpu", "device_executed": False, "checks": ["scalar", "numpy"],
        "output_elements": expected.size,
    }
