"""Serial extraction compares live boundaries and concrete reservations, without invented cycle estimates."""

from merlin.compiler.semantic.indexed import discover_indexed
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.indexed import Axis, Equation, Tensor, sum_over
from merlin.contracts.kernels import Kernel
from tests.unit.compiler.test_indexed_graph import _diamond


def test_pareto_covers_trade_traffic_for_capacity():
    design, equations = _diamond()
    report = discover_indexed(design, equations, set(), Budget())
    result = report["extraction"]
    assert result["complete"] and result["outputs"] == ["d"]
    assert result["covers"] > len(result["frontier"])
    costs = [p["cost"] for p in result["frontier"]]
    assert {(c["dispatches"], c["boundary_bytes"], c["reserved_bytes"]["local"]) for c in costs} == {
        (1, 12, 20), (2, 28, 16), (3, 36, 12)}
    ids = {p["id"] for p in result["frontier"]}
    assert len(ids) == len(costs)
    for plan in result["frontier"]:
        assert sorted(x for g in plan["groups"] for x in g["sites"]) == list("abcd")
    restricted = discover_indexed(*_diamond(capacity=8), set(), Budget())["extraction"]
    assert not restricted["frontier"] and restricted["refusals"]["no_first_fit"]
    budget = Budget(checks=report["checks"] + report["dispatch_checks"])
    limited = discover_indexed(design, equations, set(), budget)
    assert limited["complete"] and limited["extraction"]["limit"] == "checks"
    assert not limited["extraction"]["complete"]


def test_reduction_extraction_can_skip_an_unobserved_intermediate():
    design, _ = _diamond()
    i, k = Axis("i", 2), Axis("k", 3)
    a, b = (Tensor(n, (2, 3), "int8") for n in ("a", "b"))
    p, y = Tensor("p", (2, 3), "int32"), Tensor("y", (2,), "int32")
    equations = (Equation(p[i, k], a[i, k] * b[i, k], "exact"), Equation(y[i], sum_over(k, p[i, k]), "exact"))
    dot = Equation(y[i], sum_over(k, a[i, k] * b[i, k]), "exact")
    unit = Kernel("op0", dot, "INST0", ("local", "local"), "wide")
    design.software["indexed"] = {"op0": unit.record()}
    design.software["memories"]["wide"] = {"format": "wide", "bytes": 16, "address_unit": {"bytes": 4}}
    design.numerics["formats"]["wide"] = {"bits": 32}
    report = discover_indexed(design, equations, set(), Budget())
    plan = report["extraction"]["frontier"][0]
    assert plan["groups"][0]["sites"] == ["y"]
    assert plan["cost"]["boundary_bytes"] == 24
    visible = discover_indexed(design, equations, {"p"}, Budget())["extraction"]
    assert not visible["frontier"] and "p" in visible["unmapped"]


def test_defer_independent_ready_group_until_required_engine_completes():
    from merlin.compiler.semantic.extraction import _order

    a = {"sites": ["a"], "inputs": ["x"], "engines": ["first"]}
    b = {"sites": ["b"], "inputs": ["y"], "engines": ["last"]}
    flow = {"engines": {"first": [], "last": []}, "prerequisites": [["first", "last"]]}
    assert _order([b, a], flow) == [a, b]
    assert _order([b], flow) == "unwitnessed_issue_order"
    assert _order([dict(a, inputs=["b"]), dict(b, inputs=["a"])], flow) == "cyclic_partition"
