"""Pointwise tensor ports and axis permutations at the export and MLIR boundaries."""

import json
from operator import add, mul, sub

import pytest

from merlin.compiler.discovery import discover
from merlin.contracts.dataflow import dataflow
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero
from merlin.contracts.kernels import Kernel
from tests.integration.contracts.test_math_machine import machine


def checked_case(tmp_path, eq):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    design = machine("vector")
    out = "words" if eq.output.tensor.dtype == "int32" else "bytes"
    kernel = Kernel("step", eq, "LANES", ("bytes",) * len(eq.inputs), out)
    design.isa["instructions"][0]["id"] = kernel.instruction
    design.software["indexed"] = {kernel.name: kernel.record()}
    design.software["dataflow"] = dataflow(kernel.engine("bank")).record()
    design.validate()
    dst = tmp_path / "evidence"
    case, = generate_support(design, dst)["cases"]
    assert case["status"] == "checked", case
    assert case["export_exact"] and case["mlir_exact"]
    folder = dst / case["directory"]
    for report in (json.loads((folder / "math.json").read_text()),
                   json.loads((folder / "candidates.json").read_text())["indexed_candidates"]):
        assert not report["refusals"]
        assert report["extraction"]["covers"] == 1
    return design, (folder / "program.mlir").read_text()


@pytest.mark.parametrize("combine", [add, mul, sub])
def test_widen_before_arithmetic_with_broadcast(combine, tmp_path):
    i, j, k = Axis("a", 3), Axis("b", 4), Axis("c", 3)
    x, y = Tensor("x", (3, 4, 3), "int8"), Tensor("y", (1, 3), "int8")
    z = Tensor("z", x.shape, "int32")
    eq = Equation(z[i, j, k], combine(x[i, j, k], y[0, k]), "exact")
    design, text = checked_case(tmp_path, eq)
    for wrong in (text.replace("arith.extsi", "arith.extui", 1),
                  text.replace("-> (0, d2)", "-> (0, d0)")):
        assert wrong != text
        assert not discover(design, wrong)["indexed_candidates"]["matches"]


def test_transpose_non_involutive_and_byte_relu(tmp_path):
    i, j, k = Axis("a", 2), Axis("b", 3), Axis("c", 4)
    x, y = Tensor("x", (2, 3, 4), "int8"), Tensor("y", (3, 4, 2), "int8")
    checked_case(tmp_path / "transpose", Equation(y[j, k, i], x[i, j, k], "exact"))
    z = Tensor("z", x.shape, x.dtype)
    design, text = checked_case(tmp_path / "relu", Equation(z[i, j, k], max_zero(x[i, j, k]), "exact"))
    wrong = text.replace("predicate = 2", "predicate = 6")
    assert not discover(design, wrong)["indexed_candidates"]["matches"]


def test_repeated_port_uses_one_source(tmp_path):
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.matching import analyze

    i = Axis("i", 7)
    x = Tensor("x", (7,), "int8")
    squared = Tensor("squared", (7,), "int32")
    design, _ = checked_case(tmp_path, Equation(squared[i], x[i] * x[i], "exact"))

    class Independent(torch.nn.Module):
        def forward(self, a, b):
            return a.int() * b.int()

    # Matching equal sample values cannot prove the operands alias.
    sample = torch.arange(-3, 4, dtype=torch.int8)
    graph = torch.export.export(Independent(), (sample, sample.clone()))
    assert not analyze(graph, design)["matches"]
