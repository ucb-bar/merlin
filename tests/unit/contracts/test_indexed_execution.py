"""CPU-only agreement of authored indexed equations and generated affine maps."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    max_over,
    max_zero,
    min_over,
    sum_over,
)
from merlin.testgen.qualification.indexed import evaluate, exercise


def test_window_witness_replays_with_independent_numpy_reference(tmp_path: Path) -> None:
    i, j, r, s = Axis("i", 2), Axis("j", 3), Axis("r", 3), Axis("s", 2)
    image = Tensor("image", (5, 4), "int8")
    kernel = Tensor("kernel", (3, 2), "int8")
    result = Tensor("result", (2, 3), "int32")
    eq = Equation(result[i, j], sum_over((r, s), image[i * 2 + r, j + s] * kernel[r, s]), "exact")
    row = exercise(eq, tmp_path, np.random.default_rng(42))
    assert row["status"] == "evaluated" and row["execution"] == "cpu" and not row["device_executed"]
    recovered = Equation.from_record(json.loads((tmp_path / "equation.json").read_text()))
    with np.load(tmp_path / "tensors.npz", allow_pickle=False) as data:
        x, w = data["input0"], data["input1"]
        windows = np.lib.stride_tricks.sliding_window_view(x, w.shape)[::2]
        gold = (windows.astype(np.int32) * w).sum(axis=(-1, -2), dtype=np.int32)
        np.testing.assert_array_equal(gold, data["expected"], strict=True)
        np.testing.assert_array_equal(gold, evaluate(recovered, (x, w)), strict=True)


def test_pointwise_permutations_and_reductions() -> None:
    i, j, k = Axis("i", 2), Axis("j", 2), Axis("k", 2)
    a, b, out = (Tensor(name, (2, 2), "int8") for name in ("a", "b", "out"))
    x = np.array([[-5, -1], [2, 3]], dtype=np.int8)
    y = np.array([[3, 2], [-2, 5]], dtype=np.int8)
    row = Tensor("row", (2,), "int8")
    for value, gold in (
        (a[i, j], x), (a[j, i], x.T), (a[i, 1-j], x[:, ::-1]),
        (max_zero(a[i, j]), np.maximum(x, 0)),
    ):
        np.testing.assert_array_equal(evaluate(Equation(out[i, j], value, "exact"), (x,)), gold)
    for op, gold in (
        (a[i, j] + b[i, j], x + y), (a[i, j] - b[i, j], x - y), (a[i, j] * b[i, j], x * y),
        (sum_over(k, a[i, k] * b[k, j]), x @ y),
    ):
        np.testing.assert_array_equal(evaluate(Equation(out[i, j], op, "exact"), (x, y)), gold)
    minimum = Equation(row[i], min_over(j, a[i, j]), "exact")
    maximum = Equation(row[i], max_over(j, a[i, j]), "exact")
    total = Equation(row[i], sum_over(j, a[i, j]), "exact")
    np.testing.assert_array_equal(evaluate(minimum, (x,)), [-5, 2])
    np.testing.assert_array_equal(evaluate(maximum, (x,)), [-1, 3])
    np.testing.assert_array_equal(evaluate(total, (x,)), [-6, 5])


def test_no_silent_wrap_even_above_int64() -> None:
    i = Axis("i", 4)
    x = Tensor("x", (4,), "int32")
    out = Tensor("out", (), "int32")
    dot = Equation(out[()], sum_over(i, x[i] * x[i]), "exact")
    big = np.full((4,), -(2**31), dtype=np.int32)
    with pytest.raises(ValueError, match="18446744073709551616"):
        evaluate(dot, (big, big))
    wrapped = replace(dot, numerical_policy="wrap")
    assert evaluate(wrapped, (big, big)).item() == 0
    with pytest.raises(ValueError, match="repeated"):
        evaluate(dot, (big, big + 1))


def test_refusals_and_signed_wrap(tmp_path: Path) -> None:
    i = Axis("i", 2)
    x, y, z = (Tensor(name, (2,), "int8") for name in ("x", "y", "z"))
    add = Equation(z[i], x[i] + y[i], "exact")
    data = np.array([127, -128], dtype=np.int8)
    with pytest.raises(ValueError, match="overflow"):
        evaluate(add, (data, data))
    np.testing.assert_array_equal(evaluate(replace(add, numerical_policy="wrap"), (data, data)), [-2, 0])
    with pytest.raises(ValueError, match="dtype"):
        evaluate(add, (data, data.astype(np.int32)))
    with pytest.raises(ValueError, match="policies"):
        evaluate(replace(add, numerical_policy="unspecified"), (data, data))
    huge = Axis("huge", 2**32)
    source = Tensor("source", (huge.extent,), "int8")
    target = Tensor("target", (huge.extent,), "int8")
    with pytest.raises(ValueError, match="budget"):
        exercise(Equation(target[huge], source[huge], "exact"), tmp_path, np.random.default_rng(1))
    assert not list(tmp_path.iterdir())
