"""Exercise xDSL congruence repair and parse the graph exported for inspection."""

import pytest
from xdsl.context import Context
from xdsl.dialects import builtin, equivalence
from xdsl.parser import Parser

from merlin.compiler.semantic.egraph import Indexed, Term
from merlin.compiler.semantic.saturation import Budget, saturate
from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    max_over,
    max_zero,
    sum_over,
)
from merlin.contracts.kernels import Kernel


def _read(report):
    context = Context()
    for dialect in (builtin.Builtin, equivalence.Equivalence, Indexed):
        context.load_dialect(dialect)
    module = Parser(context, report["egraph_mlir"]).parse_module()
    module.verify()
    graph, = module.ops
    assert isinstance(graph, equivalence.GraphOp)
    sites = [a.data for a in graph.attributes["indexed.sites"]]
    classes = [a.data for a in graph.attributes["indexed.classes"]]
    assert dict(zip(sites, classes, strict=True)) == report["values"]
    return graph


@pytest.mark.parametrize("fold,dtype,out,policy,size", [
    (max_over, "float32", "float32", "exact", 4),
    (max_over, "int8", "int8", "wrap", 4),
    (sum_over, "int8", "int8", "exact", 4),
    (sum_over, "int8", "int32", "exact", 4097),
])
def test_reduction_interchange_requires_an_exact_order_independent_domain(fold, dtype, out, policy, size):
    i, j = Axis("i", size), Axis("j", size)
    x = Tensor("x", (size, size), dtype)
    y = Tensor("y", (), out)
    source = Equation(y[()], fold((i, j), x[i, j]), policy)
    target = Equation(y[()], fold((j, i), x[i, j]), policy)
    kernel = Kernel("fold", target, "REDUCE", ("src",), "dst")
    report = saturate((source,), (kernel,))
    assert report["complete"] and not report["matches"] and not report["equalities"]


def test_reduction_interchange_keeps_free_axes_and_search_budget():
    i, j, k = (Axis(a, 4) for a in "ijk")
    x, y = Tensor("x", (4, 4, 4), "int8"), Tensor("y", (4,), "int8")

    def reduction(free, *axes):
        return Equation(y[free], max_over(axes, x[i, j, k]), "exact")

    source = reduction(j, i, k)
    reverse = Kernel("reverse", reduction(j, k, i), "PEAK", ("src",), "dst")
    other = Kernel("other", reduction(i, k, j), "PEAK_OTHER", ("src",), "dst")
    report = saturate((source,), (reverse, other), include_graph=True)
    _read(report)
    assert [m["mapping"] for m in report["matches"]] == ["reverse"]
    assert [p["rule"] for p in report["equalities"]] == ["exact_integer_reduction_order"]
    limited = saturate((source,), (reverse,), Budget(nodes=2))
    assert limited["limit"] == "nodes" and not limited["matches"]


def test_rebuild_merges_identical_parent_operations_and_preserves_sites():
    i = Axis("i", 2)
    x, view, a, b = (Tensor(name, (2,), "int8") for name in ("x", "view", "a", "b"))
    nodes = (
        Equation(view[i], x[i], "exact"),
        Equation(a[i], max_zero(x[i]), "exact"),
        Equation(b[i], max_zero(view[i]), "exact"),
    )
    report = saturate(nodes, (), include_graph=True)
    assert report["engine"] == "xdsl.eqsat" and report["complete"]
    assert report["values"]["a"] == report["values"]["b"]
    assert [e["rule"] for e in report["equalities"]] == ["identity_view", "congruence"]
    graph = _read(report)
    assert sum(isinstance(op, Term) and op.kind.data == "max_zero" for op in graph.walk()) == 1


def test_reduction_finds_multiply_through_an_equivalent_view():
    i, k = Axis("i", 2), Axis("k", 3)
    a, b = (Tensor(n, (2, 3), "int8") for n in ("a", "b"))
    p, v = (Tensor(n, (2, 3), "int32") for n in ("p", "v"))
    y = Tensor("y", (2,), "int32")
    nodes = (Equation(p[i, k], a[i, k] * b[i, k], "exact"),
             Equation(v[i, k], p[i, k], "exact"),
             Equation(y[i], sum_over(k, v[i, k]), "exact"))
    dot = Equation(y[i], sum_over(k, a[i, k] * b[i, k]), "exact")
    unit = Kernel("unit", dot, "DOT", ("x", "x"), "z")
    report = saturate(nodes, (unit,), include_graph=True)
    assert report["complete"] and report["matches"][0]["mapping"] == "unit"
    assert any(p["rule"] == "exact_widening_product_sum" for p in report["equalities"])
    _read(report)
    assert saturate(nodes, (unit,), Budget(nodes=len(report["nodes"])))["complete"]
    bounded = saturate(nodes, (unit,), Budget(nodes=3), include_graph=True)
    assert not bounded["complete"] and bounded["limit"] == "nodes"
    _read(bounded)


def test_exchange_after_repair_uses_the_surviving_parent():
    i = Axis("i", 2)
    x, view, left, right = (Tensor(name, (2,), "int8")[i] for name in ("x", "v", "left", "right"))
    nodes = (Equation(view, x, "wrap"),
             Equation(left, view * x, "wrap"),
             Equation(right, x * x, "wrap"))
    report = saturate(nodes, (), include_graph=True)
    assert report["complete"] and report["values"]["left"] == report["values"]["right"]
    graph = _read(report)
    assert sum(isinstance(op, Term) and op.kind.data == "mul" for op in graph.walk()) == 1
