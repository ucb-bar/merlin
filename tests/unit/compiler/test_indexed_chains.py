"""Connected static handoffs must agree on the middle term, engine and memory."""

from types import SimpleNamespace

from merlin.compiler.semantic.indexed import discover_indexed
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.dataflow import Engine, dataflow, exclusive
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero
from merlin.contracts.kernels import Kernel


def _example(*, split=False, broken=False):
    i, j = Axis("i", 2), Axis("j", 3)
    src, a, d = (Tensor(name, (2, 3), "int8") for name in ("src", "a", "d"))
    b, c = (Tensor(name, (3, 2), "int8") for name in ("b", "c"))
    equations = (
        Equation(a[i, j], max_zero(src[i, j]), "exact"),
        Equation(b[j, i], a[i, j], "exact"),
        Equation(c[j, i], max_zero(b[j, i]), "exact"),
        Equation(d[i, j], c[j, i], "exact"),
    )
    units = [Kernel(f"op{n}", eq, f"INST{n}", ("other" if n == 2 and broken else "local",), "local")
             for n, eq in enumerate(equations)]
    first, second, third, last = (k.engine(f"stage{n}") for n, k in enumerate(units))
    middle = Engine("alternate", second.mappings) if split else second
    flow = dataflow(first.feeds(second), middle.feeds(third).feeds(last),
                    exclusive(first, last), last.requires(third))
    design = SimpleNamespace(
        isa={"instructions": [{"id": k.instruction} for k in units]},
        software={"indexed": {k.name: k.record() for k in units}, "dataflow": flow.record(),
                  "memories": {name: {"format": "byte", "bytes": 8} for name in ("local", "other")}},
        numerics={"formats": {"byte": {"bits": 8}}}, sha256="example",
    )
    return design, equations


def test_chain_retains_shared_outputs_and_counts_live_results():
    design, equations = _example()
    report = discover_indexed(design, equations, {"a"}, Budget())
    assert report["complete"] and report["device_execution"] == "unverified"
    paths = report["fusion_candidates"]
    assert [len(path["sites"]) for path in paths] == [2, 2, 2, 3, 3, 4]
    path = paths[-1]
    assert path["terms"] == [m["term"] for m in report["matches"]]
    assert path["sites"] == ["a", "b", "c", "d"]
    assert path["outputs"] == ["a", "d"]
    assert path["engines"] == ["stage0", "stage1", "stage2", "stage3"]
    assert path["exclusive"] == [["stage0", "stage3"]]
    assert path["prerequisites"] == [["stage2", "stage3"]]
    assert [life["end_exclusive"] for life in path["lifetimes"]] == [4, 2, 3, 4]
    assert path["resident_result_bounds"]["local"] == {
        "status": "exceeds_capacity", "peak_bits": 96, "capacity_bits": 64,
    }
    private = discover_indexed(design, equations, set(), Budget())["fusion_candidates"][-1]
    assert private["resident_result_bounds"]["local"]["peak_bits"] == 48


def test_no_join_across_incompatible_engines_or_storage():
    split = discover_indexed(*_example(split=True), set(), Budget())["fusion_candidates"]
    assert len([p for p in split if len(p["terms"]) == 2]) == 3
    assert [p["sites"] for p in split if len(p["terms"]) > 2] == [["b", "c", "d"]]
    broken = discover_indexed(*_example(broken=True), set(), Budget())["fusion_candidates"]
    assert [p["sites"] for p in broken] == [["a", "b"], ["c", "d"]]


def test_stop_after_pairs_when_check_budget_expires():
    design, equations = _example()
    baseline = discover_indexed(design, equations, set(), Budget())
    bounded = discover_indexed(design, equations, set(), Budget(checks=baseline["checks"] + 3))
    assert not bounded["complete"] and bounded["limit"] == "checks"
    assert bounded["fusion_candidates"] == baseline["fusion_candidates"][:3]
