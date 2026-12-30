"""Derive panel arithmetic without supplying a target-indexed kernel."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.semantic.indexed import contraction
from merlin.contracts import load_design
from merlin.contracts.indexed import Equation, Tensor
from merlin.contracts.iteration import Contraction
from merlin.contracts.kernels import identity
from merlin.contracts.numerics.indexed import signed_panel
from merlin.testgen.qualification.indexed import evaluate
from merlin.verification.design_reference import matmul


def test_panel_matches_recurrence_after_renaming_and_changing_tile():
    design = load_design("examples/designs/gemmini/spec")
    assert not design.software.get("indexed")
    mapping = design.software["mappings"]["matmul"]
    mapping["tile"] = [5, 4, 3]
    panel, proof = signed_panel(design, "matmul", 7)
    assert proof["panel_length"] == 3 and proof["reduction_length"] == 7
    mapping["indexing"] = Contraction.matmul("row", "channel", "lane").record()
    renamed, _ = signed_panel(design, "matmul", 7)
    assert identity(panel) == identity(renamed)
    assert [(a.name, a.extent) for a in renamed.axes] == [("row", 5), ("channel", 4), ("lane", 3)]
    a = np.resize(np.array([-128, 127, 0], dtype=np.int8), (5, 3))
    b = np.resize(np.array([127, -3, -128, 1], dtype=np.int8), (3, 4))
    actual = evaluate(renamed, (a, b))
    np.testing.assert_array_equal(actual, matmul(design, "matmul", a.tolist(), b.tolist()))
    assert signed_panel(design, "matmul", 131072) is None
    design.numerics["functions"]["mac"]["expression"] = ["const", 0]
    assert signed_panel(design, "matmul", 3) is None


def test_panel_match_requires_independent_source_signature_and_raw_exit():
    pytest.importorskip("torch")
    from merlin.testgen.support.matching import _products

    design = load_design("examples/designs/gemmini/spec")
    row = design.software["mappings"]["matmul"]
    row["tile"] = [5, 4, 3]

    def source(k):
        return contraction(Tensor("a", (5, k), "int8"), Tensor("b", (k, 4), "int8"), Tensor("c", (5, 4), "int32"))

    def find(eq, exclude=()):
        return _products(design, (eq,), {"c": SimpleNamespace(op="matmul", id="site")}, set(exclude))

    exact, = find(source(3))
    panel = exact["panel"]
    assert panel["source_matches"] and panel["signature"] == identity(source(3))
    assert panel["signed_bits"] == {"operand": 8, "partial_sum": 20, "accumulator": 32, "result": 32}
    assert exact["readouts"] == ["raw"] and "compiler_admission" in exact["requires"]
    long, = find(source(7))
    assert not long["panel"]["source_matches"]
    assert {"reduction_tail", "panel_accumulation", "tiling"} <= set(long["requires"])
    short, = find(source(2))
    assert Equation.from_record(short["panel"]["equation"]).axes[-1].extent == 2
    assert "reduction_tail" in short["requires"]
    assert not find(replace(source(3), numerical_policy="wrap"))
    assert not find(replace(source(3), input_policies=("wrap", "exact")))
    assert not find(source(3), [row["stages"][0]["instruction"]])
    del design.software["readout_bindings"]["matmul"]["raw"]
    assert not find(source(3))
