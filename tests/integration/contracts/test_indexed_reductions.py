"""Recover whole-axis reductions without assuming trailing axes or a product engine."""

import hashlib
import json
import runpy

import numpy as np
import pytest

from merlin.compiler.discovery import discover
from merlin.contracts.dataflow import dataflow
from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    max_over,
    min_over,
    sum_over,
)
from merlin.contracts.kernels import Kernel
from tests.integration.contracts.test_math_machine import machine


def reduction_design(equation):
    design = machine("vector")
    storage = {"int8": "bytes", "int32": "words"}
    unit = Kernel("fold", equation, "COLLECT", (storage[equation.inputs[0].dtype],),
                  storage[equation.output.tensor.dtype])
    design.isa["instructions"][0]["id"] = unit.instruction
    design.software["indexed"] = {unit.name: unit.record()}
    design.software["dataflow"] = dataflow(unit.engine("strip")).record()
    design.validate()
    return design


@pytest.mark.parametrize("fold,expected", [(min_over, 127), (max_over, -128), (sum_over, 3 * 7 * 127)])
def test_full_reduction_allocates_one_scalar(tmp_path, fold, expected):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    i, k = Axis("row", 3), Axis("column", 7)
    x = Tensor("values", (3, 7), "int8")
    y = Tensor("summary", (), "int32" if fold is sum_over else "int8")
    design = reduction_design(Equation(y[()], fold((i, k), x[i, k]), "exact"))
    out = tmp_path / "support"
    case, = generate_support(design, out)["cases"]
    assert case["status"] == "checked" and case["mlir_exact"]
    directory = out / case["directory"]
    with np.load(directory / "tensors.npz", allow_pickle=False) as tensors:
        assert tensors["out0"].shape == () and tensors["out0"].item() == expected
    source = json.loads((directory / "math.json").read_text())
    lowered = json.loads((directory / "candidates.json").read_text())["indexed_candidates"]
    for evidence in (source, lowered):
        plan, = evidence["extraction"]["frontier"]
        group, = plan["groups"]
        result, = [p for p in group["allocation"]["placements"] if p["site"] in group["outputs"]]
        assert result["extent"] == 1
    replay = runpy.run_path(str(out / "tests/test_support.py"))
    replay["test_execution"](case, design)


@pytest.mark.parametrize("fold, dtype", [
    (min_over, "int8"), (min_over, "int32"), (max_over, "int8"), (max_over, "int32"), (sum_over, "int8"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_reduce_nonadjacent_axes_and_check_seed(tmp_path, fold, dtype, reverse):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    i, j, k = Axis("band", 3), Axis("lane", 5), Axis("sample", 7)
    x = Tensor("values", (3, 5, 7), dtype)
    y = Tensor("summary", (5,), "int32" if fold is sum_over else dtype)
    order = (k, i) if reverse else (i, k)
    design = reduction_design(Equation(y[j], fold(order, x[i, j, k]), "exact"))
    out = tmp_path / "support"
    case, = generate_support(design, out)["cases"]
    assert case["status"] == "checked", case
    assert case["eager_exact"] and case["export_exact"] and case["mlir_exact"]
    directory = out / case["directory"]
    seed = {min_over: np.iinfo(dtype).max, max_over: np.iinfo(dtype).min, sum_over: 0}[fold]
    with np.load(directory / "tensors.npz", allow_pickle=False) as inputs:
        assert inputs["out0"][0] == (3 * 7 * 127 if fold is sum_over else seed)
    mlir = (directory / "program.mlir").read_text()
    original = discover(design, mlir)["indexed_candidates"]
    assert original["refusals"] == []
    assert [e["rule"] for e in original["equalities"]] == (["exact_integer_reduction_order"] if reverse else [])
    for evidence in (original, json.loads((directory / "math.json").read_text())):
        plan, = evidence["extraction"]["frontier"]
        assert plan["groups"][0]["engines"] == ["strip"]
        assert not evidence["fusion_candidates"]
    wrong = mlir.replace(f"value = {seed} :", "value = 1 :")
    failed = discover(design, wrong)["indexed_candidates"]
    assert not failed["matches"]
    assert any("identity" in row["reason"] for row in failed["refusals"])
    signed = {min_over: "minsi", max_over: "maxsi", sum_over: "extsi"}[fold]
    unsigned = signed.replace("si", "ui")
    assert not discover(design, mlir.replace("arith." + signed, "arith." + unsigned))["indexed_candidates"]["matches"]


def test_diagonal_is_not_a_whole_axis_reduction(tmp_path):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    i, k = Axis("row", 5), Axis("tap", 3)
    x, y = Tensor("tile", (5, 3, 3), "int8"), Tensor("value", (5,), "int8")
    design = reduction_design(Equation(y[i], max_over(k, x[i, k, k]), "exact"))
    case, = generate_support(design, tmp_path / "support")["cases"]
    assert case["status"] == "probe_refused"
    assert "distinct" in case["reason"]


def test_generated_replay_checks_hashes_and_executes_both_equations_and_mlir(tmp_path):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    i, k = Axis("row", 3), Axis("tap", 5)
    x = Tensor("v", (3, 5), "int8")
    y = Tensor("m", (3,), "int8")
    design = reduction_design(Equation(y[i], max_over(k, x[i, k]), "exact"))
    root = tmp_path / "support"
    case, = generate_support(design, root)["cases"]
    replay = runpy.run_path(str(root / "tests/test_support.py"))
    replay["test_export"](case)
    replay["test_execution"](case, design)
    directory = root / case["directory"]

    # First detect an edited file. Updating its digest cannot make a zero seed numerically correct.
    path = directory / "program.mlir"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"value = -128 :", b"value = 0 :"))
    with pytest.raises(AssertionError, match="program.mlir"):
        replay["test_export"](case)
    case["artifacts"][path.name] = case["mlir_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AssertionError, match="not equal"):
        replay["test_execution"](case, design)

    path.write_bytes(original)
    case["artifacts"][path.name] = case["mlir_sha256"] = hashlib.sha256(original).hexdigest()
    path = directory / "tensors.npz"
    with np.load(path, allow_pickle=False) as tensors:
        args, expected = tensors["arg0"], tensors["out0"]
    expected[0] = 0
    np.savez(path, arg0=args, out0=expected)
    with pytest.raises(AssertionError, match="tensors.npz"):
        replay["test_export"](case)
    case["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AssertionError, match="not equal"):
        replay["test_execution"](case, design)
