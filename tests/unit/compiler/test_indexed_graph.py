"""Independent multi-engine forks and joins exercise the common dispatch boundary."""

from types import SimpleNamespace

from merlin.compiler.semantic.indexed import discover_indexed
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.dataflow import Engine, dataflow, exclusive
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero
from merlin.contracts.kernels import Kernel


def _diamond(*, split=False, capacity=64, side=False):
    i = Axis("lane", 4)
    x, y, a, b, c, d, e = [Tensor(k, (4,), "int8") for k in "xyabcde"]
    equations = (
        Equation(a[i], max_zero(x[i]), "exact"),
        Equation(b[i], a[i], "exact"),
        Equation(c[i], a[i] - y[i], "exact"),
        Equation(d[i], b[i] + c[i], "exact"),
    )
    units = [Kernel(f"op{n}", eq, f"INST{n}", ("local",) * len(eq.inputs), "local")
             for n, eq in enumerate(equations)]
    first, left, right, join = (k.engine(f"stage{n}") for n, k in enumerate(units))
    other = Engine("alternate", join.mappings) if split else join
    flow = dataflow(first.feeds(left).feeds(join), first.feeds(right).feeds(other),
                    exclusive(left, right), join.requires(first))
    design = SimpleNamespace(
        isa={"instructions": [{"id": k.instruction} for k in units]},
        software={"indexed": {k.name: k.record() for k in units}, "dataflow": flow.record(),
                  "memories": {"local": {"format": "byte", "bytes": capacity, "address_unit": {"bytes": 4}}}},
        numerics={"formats": {"byte": {"bits": 8}}}, sha256="fixture",
    )
    if side:
        equations += (Equation(e[i], b[i] - x[i], "exact"),)
    return design, equations


def _paths(**kwargs):
    report = discover_indexed(*_diamond(**kwargs), set(), Budget())
    assert report["complete"], report["limit"]
    return report["fusion_candidates"]


def test_induced_forks_joins_and_diamonds():
    paths = _paths()
    fork = next(path for path in paths if path["sites"] == list("abc"))
    assert fork["inputs"] == ["x", "y"] and fork["outputs"] == ["b", "c"]
    assert not fork["preserve_intermediate"]
    join = next(path for path in paths if path["sites"] == list("bcd"))
    assert join["inputs"] == ["a", "y"] and join["outputs"] == ["d"]
    assert join["requires_prior_completion"] == [["stage0", "stage3"]]
    assert all(path["sites"] not in [list("abd"), list("acd")] for path in paths)
    seen = set()
    for row in paths:
        key = tuple(row["terms"]), tuple(row["engines"])
        assert key not in seen
        seen.add(key)
    full = next(path for path in paths if len(path["sites"]) == 4)
    assert full["outputs"] == ["d"] and not full["requires_prior_completion"]
    assert full["exclusive"] == [["stage1", "stage2"]]
    assert {(h["producer"], h["consumer"]) for h in full["handoffs"]} == {
        ("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"),
    }
    assert full["allocation"]["status"] == "checked"
    assert len(full["allocation"]["placements"]) == 6
    assert [item["end_exclusive"] for item in full["lifetimes"]] == [2, 3, 3, 4]


def test_shared_side_exit_resource_and_route_failures():
    full = next(path for path in _paths(side=True) if path["sites"] == list("abcd"))
    assert full["outputs"] == ["b", "d"] and full["preserve_intermediate"]
    assert full["lifetimes"][1]["end_exclusive"] == 4
    assert not any({"b", "c", "d"} <= set(p["sites"]) for p in _paths(split=True))
    small = next(p for p in _paths(capacity=8) if p["sites"] == list("abcd"))
    assert small["allocation"]["status"] == "no_first_fit"
    assert small["resident_result_bounds"]["local"]["status"] == "lower_bound_fits"


def test_graph_search_budget_is_deterministic():
    design, equations = _diamond()
    checks = discover_indexed(design, equations, set(), Budget())["checks"]
    result = discover_indexed(design, equations, set(), Budget(checks=checks + 4))
    assert not result["complete"] and result["limit"] == "checks"
    assert result["dispatch_checks"] == 4
    assert result == discover_indexed(design, equations, set(), Budget(checks=checks + 4))


def test_internal_port_mismatch_refuses_diamond_even_with_connected_other_arm():
    design, equations = _diamond()
    design.software["indexed"]["op3"]["inputs"][1] = "other"
    design.software["memories"]["other"] = design.software["memories"]["local"]
    report = discover_indexed(design, equations, {"a"}, Budget())
    paths = report["fusion_candidates"]
    assert report["complete"] and all(len(row["sites"]) < 4 for row in paths)
    assert all("a" in row["outputs"] for row in paths if "a" in row["sites"])
    assert any(row["sites"] == list("abc") for row in paths)


def test_different_terms_are_alternatives_and_missing_geometry_stays_unknown():
    design, equations = _diamond()
    del design.software["memories"]["local"]["address_unit"]
    report = discover_indexed(design, equations, set(), Budget())
    # Integer addition has two proven operand orders, both must keep their port numbers.
    full = [row for row in report["fusion_candidates"] if len(row["sites"]) == 4]
    assert len({tuple(row["terms"]) for row in full}) == 2
    for row in full:
        assert len(set(row["sites"])) == len(row["sites"])
        assert row["allocation"]["status"] == "unknown_geometry"
        final = next(m for m in report["matches"] if m["term"] == row["terms"][-1])
        assert [h["producer"] for h in row["handoffs"] if h["consumer"] == "d"] == final["inputs"]
