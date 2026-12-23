"""Exactness, bounded search, and whole-program acceptance through the public lowering API."""

import json
from pathlib import Path

import pytest

from merlin.compiler.pipeline import lower, write
from merlin.compiler.placement import PlacementError
from merlin.compiler.placement.bounds import bounded_plan
from merlin.compiler.placement.experiment import DispatchRunner, compare_choices
from merlin.compiler.placement.selection import comparisons
from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "tests/fixtures/frontend/int8"
DESIGN = load_design(ROOT / "examples/designs/gemmini/spec")
PLAN = {"schema": "merlin.plan", "placement": {"automatic": {}}}


def choices(names):
    rows = []
    for i, name in enumerate(names):
        for kind in ("host", "device"):
            rows.append(
                {
                    "id": name + kind,
                    "family": kind,
                    "sites": [name],
                    "ops": [i],
                    "inputs": [f"x{i}"],
                    "outputs": [f"y{i}"],
                }
            )
    return rows


def test_repeated_regions_get_one_comparison_and_a_separate_composition_gate():
    names = ["a", "b"]
    baseline = ["adevice", "bdevice"]
    components = comparisons(names, choices(names), baseline, 64)
    assert len({c["class"] for c in components}) == 1

    def measure(ids):
        host = sum(name.endswith("host") for name in ids)
        return {"cycles": [100, 80, 110][host]}

    selected, report = compare_choices(components, baseline, measure, 1, 3)
    assert selected == baseline
    assert len(report["comparisons"]) == 1
    assert report["comparisons"][0]["median_ratio"] == 0.8
    assert report["confirmation"]["median_ratio"] == 1.1


def test_overlapping_pairs_have_only_disjoint_covers_and_baseline_survives_the_budget():
    names = ["a", "b", "c"]
    rows = choices(names)[::2]
    for i in range(2):
        rows.append(
            {
                "id": f"pair{i}",
                "family": "pair",
                "sites": names[i : i + 2],
                "ops": [i, i + 1],
                "inputs": [],
                "outputs": [],
            }
        )
    baseline = [name + "host" for name in names]
    (component,) = comparisons(names, rows, baseline, 64)
    assert sorted(map(len, component["options"].values())) == [2, 2, 3]
    (limited,) = comparisons(names, rows, baseline, 1)
    assert not limited["complete_for_candidates"]
    assert list(limited["options"].values()) == [baseline]


def test_transition_cost_and_missing_bounds():
    comps = [{"options": {"H": [], "D": []}, "baseline": "H"} for _ in range(2)]
    model = {"schema": "merlin.dispatch_serial_costs.v1", "evidence_sha256": "f" * 64, "terms": []}
    for i in range(2):
        model["terms"].append(
            {
                "components": [i],
                "entries": [{"options": ["H"], "cycles": [8, 8]}, {"options": ["D"], "cycles": [4, 4]}],
            }
        )
    transition = {
        "components": [0, 1],
        "entries": [
            {"options": [a, b], "cycles": [v, v]}
            for a, b, v in [("H", "H", 0), ("D", "D", 0), ("H", "D", 20), ("D", "H", 20)]
        ],
    }
    model["terms"].append(transition)
    best = bounded_plan(comps, model)
    assert best["options"] == ["D", "D"] and best["gap_cycles"] == 0 and best["pruned"]
    transition["entries"].pop(1)
    result = bounded_plan(comps, model)
    assert result["options"] == ["H", "H"] and result["gap_cycles"] == 8
    model["max_states"] = 1
    assert not bounded_plan(comps, model)["exhausted"]


def test_runner_protocol_checked_module_selection_and_digest_pinned_replay(tmp_path):
    # Synthetic counter to exercise both branches of the protocol, not a device measurement.
    runner = tmp_path / "counter"
    runner.write_text("""#!/usr/bin/env python3
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
assert r["scope"] == "whole_program" and r["normalized"]["weight_layouts"] is not None
m=Path(r["interface"]).read_text()
print(json.dumps(dict(schema="merlin.dispatch_measurement.v1", trial_sha256=r["trial_sha256"],
                      exact=True, context_sha256="a"*64, cycles=1 + m.count('"merlin_iface.dispatch"'))))
""")
    runner.chmod(0o755)
    results = lower(FIXTURE, [DESIGN], PLAN, dispatch_runner=DispatchRunner(runner, budget=8, repeats=1))
    (result,) = results
    study = result.dispatch_search
    assert study["status"] == "confirmed_on_runner" and study["selected"] != study["baseline"]
    assert result.record["check"]["final"]["ok"]
    write(results, tmp_path / "out", PLAN)
    replay = json.loads((tmp_path / "out/selected-plan.json").read_text())
    (same,) = lower(FIXTURE, [DESIGN], replay)
    assert same.text == result.text and same.dispatch_search["status"] == "replayed"
    replay["placement"]["automatic"]["selections"] = {"stale": study["selected"]}
    with pytest.raises(PlacementError, match="matching pinned program"):
        lower(FIXTURE, [DESIGN], replay)


def test_runner_refusals_preserve_the_baseline():
    from merlin.compiler.placement.experiment import TrialUnavailable

    baseline = ["adevice"]
    cs = comparisons(["a"], choices(["a"]), baseline, 64)

    def measure(ids):
        if ids != baseline:
            raise TrialUnavailable("backend has no executable for this alternative")
        return {"cycles": 23}

    ids, receipt = compare_choices(cs, baseline, measure, 8, 1)
    assert ids == baseline and "no executable" in receipt["comparisons"][0]["refusal"]


@pytest.mark.parametrize("family", ["batch_products", "row_stack"])
def test_eight_products_lower_to_one_dispatch_with_eight_exact_results(family):
    import numpy as np

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import verify
    from merlin.compiler.interface.materialize import outline, stamp
    from merlin.compiler.pipeline import _run
    from merlin.compiler.placement import place
    from merlin.oot.grading.probe import _dot

    count, m, k, n = 8, 1, 7, 5
    a, b, c = f"tensor<{m}x{k}xi8>", f"tensor<{k}x{n}xi8>", f"tensor<{m}x{n}xi32>"
    names = [f"%a{i}" for i in range(count)]
    rhs = ["%rhs"] if family == "row_stack" else [f"%b{i}" for i in range(count)]
    args = ", ".join([*(f"{v}: {a}" for v in names), *(f"{v}: {b}" for v in rhs)])
    types = ", ".join([c] * count)
    text = f"module {{ func.func @forward({args}) -> ({types}) {{\n"
    for i in range(count):
        text += _dot(a, b, c, names[i], rhs[i % len(rhs)], str(i))
    text += "func.return " + ", ".join(f"%result{i}" for i in range(count)) + f" : {types}\n}} }}"
    search = place(text, [DESIGN], {"automatic": {"limit": 2}}).search
    (comp,) = search["components"]
    # One baseline plus one joint alternative suffices to exercise a long run.
    limited = [cover for cover in comp["options"].values() if len(cover) == 1]
    assert limited and not comp["complete_for_candidates"]
    (row,) = [
        r
        for r in search["alternatives"]
        if len(r["sites"]) == count and family in r["signature"].get("parameters", {})
    ]
    placement = place(text, [DESIGN], {"automatic": {"selections": {search["program_key"]: [row["id"]]}}})
    module = ir.parse(text)
    outline(ir.entry_function(module), placement.regions, {})
    stamp(module, "forward", placement.units)
    module.verify()
    assert verify(module)["contractions"] == {"gemmini": 1}
    rng = np.random.default_rng(41)
    left = [rng.integers(-128, 128, (m, k), dtype=np.int8) for _ in names]
    right = [rng.integers(-128, 128, (k, n), dtype=np.int8) for _ in rhs]
    outputs, _ = _run(ir.print_generic(module), left + right)
    for i, observed in enumerate(outputs):
        np.testing.assert_array_equal(
            observed, left[i].astype(np.int32) @ right[i % len(rhs)].astype(np.int32)
        )


def test_joint_model_proposal_requires_a_real_whole_program_win():
    baseline = ["adevice", "bdevice"]
    components = comparisons(["a", "b"], choices(["a", "b"]), baseline, 64)
    model = ["ahost", "bhost"]

    def measure(ids):
        changed = sum(name.endswith("host") for name in ids)
        return {"cycles": [100, 120, 81][changed]}

    selected, report = compare_choices(components, baseline, measure, 1, 2, model_proposal=model)
    assert report["comparisons"][0]["median_ratio"] == 1.2
    assert selected == model and report["confirmation"]["median_ratio"] == 0.81


def test_pinned_host_cannot_be_changed_by_automatic_selection():
    (result,) = lower(FIXTURE, [DESIGN], PLAN)
    pinned = {s["site"]: "host" for s in result.placement["sites"]}
    (result,) = lower(
        FIXTURE, [DESIGN], {"schema": "merlin.plan", "placement": {"automatic": {}, "sites": pinned}}
    )
    assert result.dispatch_search["status"] == "only_legal_cover"
    assert all(row["unit"] == "host" for row in result.dispatch_search["alternatives"])


def test_measurement_must_be_bound_to_the_supplied_program(tmp_path):
    runner = tmp_path / "invalid-counter"
    runner.write_text("""#!/usr/bin/env python3
import json
print(json.dumps(dict(schema="merlin.dispatch_measurement.v1", trial_sha256="0"*64,
                      exact=True, context_sha256="a"*64, cycles=42)))
""")
    runner.chmod(0o755)
    with pytest.raises(ValueError, match="mismatched or invalid"):
        lower(FIXTURE, [DESIGN], PLAN, dispatch_runner=DispatchRunner(runner, budget=1, repeats=1))


def test_device_first_prioritizes_coverage_then_consolidation_without_promoting_a_candidate():
    alternatives = {
        "incumbent": {"unit": "device", "ops": [0]},
        "host": {"unit": "host", "ops": [0]},
        "fused": {"unit": "device", "ops": [0, 1]},
        "split": {"unit": "device", "ops": [1]},
    }
    component = {
        "class": "example",
        "sites": ["a"],
        "baseline": "current",
        "options": {"current": ["incumbent"], "host-only": ["host"],
                    "split": ["incumbent", "split"], "fuse": ["fused"]},
        "complete_for_candidates": True,
    }
    selected, report = compare_choices(
        [component], ["incumbent"], None, 0, 1, alternatives=alternatives, priority="device_first"
    )
    assert selected == ["incumbent"]
    assert [row["option"] for row in report["trial_queue"]] == ["fuse", "split", "host-only"]
    assert [row["device_op_delta"] for row in report["trial_queue"]] == [1, 1, -1]

    attempted = []

    def measure(ids):
        attempted.append(ids)
        return {"cycles": 10}

    selected, _ = compare_choices(
        [component], ["incumbent"], measure, 1, 1, alternatives=alternatives, priority="device_first"
    )
    assert attempted == [["incumbent"], ["fused"]]
    assert selected == ["incumbent"]


def ordered_chain(n):
    names = [f"s{i}" for i in range(n)]
    rows = []
    for i in range(n):
        for j in range(i + 1, n + 1):
            signature = {
                "execution": "ordered", "unit": "device", "mapping": "dot", "design": "test",
                "input_types": ["tensor<2xbf16>"], "output_types": ["tensor<2xbf16>"],
                "parameters": {"stages": names[i:j]}, "exit": names[j - 1],
            }
            rows.append({
                "id": f"r{i}_{j}", "sites": names[i:j], "ops": list(range(i, j)),
                "unit": "device", "family": str(j - i), "signature": signature,
                "inputs": [f"x{i}"], "outputs": [f"x{j}"],
            })
    return names, rows, [f"r{i}_{i + 1}" for i in range(n)]


def test_repeated_chains_with_different_bounded_menus_get_separate_trials():
    names, rows, baseline = ordered_chain(3)
    first, = comparisons(names, rows, baseline, 2)
    second_rows = [{**r, "id": "b" + r["id"]} for r in rows]
    costs = {r["id"]: 1 if r["id"] in ("br0_2", "br2_3") else 10 for r in second_rows}
    other = ["b" + rid for rid in baseline]
    second, = comparisons(names, second_rows, other, 2, region_cycles=costs)
    assert first["class"] == second["class"] and first["baseline"] == second["baseline"]
    assert first["egraph_proposal"] == ["r0_3"]
    assert second["egraph_proposal"] == ["br0_2", "br2_3"]

    def measure(ids):
        return {"cycles": 100 - 10 * ("r0_3" in ids) - 20 * ("br0_2" in ids)}

    selected, report = compare_choices([first, second], baseline + other, measure, 2, 1)
    assert [r["median_ratio"] for r in report["comparisons"]] == [0.9, 0.8]
    assert set(selected) == {"r0_3", "br0_2", "br2_3"}


def test_extract_before_the_cover_budget_includes_a_cheaper_split():
    from xdsl.dialects import equivalence

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement.ordered_eqsat import chain_graph, extract, paths

    names, rows, baseline = ordered_chain(8)
    pairs = [f"r{i}_{i + 2}" for i in range(0, 8, 2)]
    costs = {r["id"]: 1 if r["id"] in pairs else 10 for r in rows}
    graph = chain_graph(names, rows)
    graph = ir.parse(ir.print_generic(graph), dialects=(equivalence.Equivalence,))
    graph.verify()
    assert extract(graph) == ["r0_8"]
    assert extract(graph, costs) == pairs
    assert extract(graph, {"r0_8": 1}) is None
    full, = comparisons(names, rows, baseline, 128)
    assert full["complete_for_candidates"] and len(full["options"]) == 128
    assert {frozenset(p) for p in paths(graph)} == set(map(frozenset, full["options"].values()))

    model = {"schema": "merlin.dispatch_serial_costs.v1", "region_cycles": costs, "evidence_sha256": "e" * 64}
    default, = comparisons(names, rows, baseline, 64)
    assert bounded_plan([default], model)["upper_cycles"] == 10
    small, = comparisons(names, rows, baseline, 2, region_cycles=costs)
    assert not small["complete_for_candidates"]
    assert list(small["options"].values()) == [baseline, pairs]
    assert small["egraph_proposal"] == pairs
    assert bounded_plan([small], model)["upper_cycles"] == bounded_plan([full], model)["upper_cycles"] == 4
    one, = comparisons(names, rows, baseline, 1, region_cycles=costs)
    assert list(one["options"].values()) == [baseline] and "egraph_proposal" not in one
    assert bounded_plan([small], dict(model, region_cycles={"r0_8": 1}))["upper_cycles"] is None
    with pytest.raises(ValueError, match="nonnegative"):
        bounded_plan([small], dict(model, region_cycles={"r0_8": -1}))


def test_chain_graph_requires_the_same_live_typed_ordered_result():
    from merlin.compiler.placement.ordered_eqsat import chain_graph

    names, rows, _ = ordered_chain(3)
    fused = rows[2]
    rest = [r for r in rows if r is not fused]
    assert chain_graph(names, rest) is not None
    for changes in ({"inputs": ["x1"]}, {"outputs": ["x2", "x3"]}, {"ops": [0, 2]}, {"sites": names[::2]}):
        assert chain_graph(names, [*rest, {**fused, **changes}]) is None
    for changes in ({"output_types": ["tensor<2xf32>"]}, {"mapping": "other"}, {"requirements": ["reassociate"]},
                    {"parameters": {"stages": names[::-1]}}):
        altered = dict(fused, signature={**fused["signature"], **changes})
        assert chain_graph(names, [*rest, altered]) is None
    rows[-1]["inputs"].append("x1")
    assert chain_graph(names, rows) is None


def test_transition_can_reverse_the_locally_cheapest_fusion():
    names, rows, baseline = ordered_chain(2)
    costs = {"r0_1": 3, "r1_2": 3, "r0_2": 2, "consumer": 1}
    chain, = comparisons(names, rows, baseline, 2, region_cycles=costs)
    assert chain["egraph_proposal"] == ["r0_2"]
    consumer = {"baseline": "use", "options": {"use": ["consumer"]}}
    split, fused = chain["options"]
    model = {"schema": "merlin.dispatch_serial_costs.v1", "evidence_sha256": "e" * 64, "region_cycles": costs}
    assert bounded_plan([chain, consumer], model)["options"] == [fused, "use"]
    model["terms"] = [{"components": [0, 1], "entries": [
        {"options": [split, "use"], "cycles": [0, 0]},
        {"options": [fused, "use"], "cycles": [7, 7]},
    ]}]
    plan = bounded_plan([chain, consumer], model)
    assert plan["options"] == [split, "use"] and plan["upper_cycles"] == 7


def qualified_comparison():
    cycles = {"base": 100, "pair": 65, "fused": 80, "other": 90}
    component = {
        "class": "chain", "sites": ["a", "b", "c"], "baseline": "base",
        "options": {k: [k] for k in cycles}, "complete_for_candidates": True,
    }
    bounds = {k: {"cycles": [v, v], "context_sha256": "a" * 64, "trial_sha256": str(i) * 64}
              for i, (k, v) in enumerate(cycles.items())}

    def measure(ids):
        key, = ids
        return {**bounds[key], "cycles": cycles[key]}

    return component, {"bounds": bounds, "proposal": "pair"}, measure


def test_skip_only_strictly_dominated_repeats_after_qualification():
    component, pins, measure = qualified_comparison()
    pins["bounds"]["pair"]["cycles"] = [60, 70]
    for lo, expected in [(69, {"other"}), (70, {"other"}), (71, {"fused", "other"})]:
        pins["bounds"]["fused"]["cycles"] = [lo, 85]
        selected, report = compare_choices([component], ["base"], measure, 3, 3, qualified=pins)
        assert selected == ["pair"] and set(report["skipped"]) == expected
        assert len(report["comparisons"]) == 3 - len(expected)
        assert len(report["confirmation"]["samples"]["candidate"]) == 3
        assert report["status"] == "confirmed_on_runner"


def test_missing_stale_or_partial_qualification_does_not_skip_trials():
    component, pins, measure = qualified_comparison()
    for changes in ({"cycles": [1]}, {"cycles": [False, 4]}, {"context_sha256": "d" * 64}, {"trial_sha256": ""}):
        bounds = {**pins["bounds"], "other": {**pins["bounds"]["other"], **changes}}
        _, report = compare_choices([component], ["base"], measure, 3, 1, qualified=dict(pins, bounds=bounds))
        assert "skipped" not in report and len(report["comparisons"]) == 3
    for extra in ({"budget": 2}, {"model_proposal": ["other"]}, {"components": [component, component]},
                  {"components": [dict(component, complete_for_candidates=False)]}):
        args = {"components": [component], "budget": 3, **extra}
        _, report = compare_choices(baseline=["base"], measure=lambda ids: measure(ids[:1]),
                                    repeats=1, qualified=pins, **args)
        assert "skipped" not in report
    pins["bounds"].pop("other")
    _, report = compare_choices([component], ["base"], lambda _: {"cycles": 9}, 3, 1, qualified=pins)
    assert len(report["comparisons"]) == 3


@pytest.mark.parametrize("failure", ["trial", "context", "cycles", "refusal", "confirmation"])
def test_invalidated_bounds_repeat_the_complete_comparison(failure):
    from merlin.compiler.placement.experiment import TrialUnavailable

    component, pins, measure = qualified_comparison()
    calls = []

    def inconsistent(ids):
        calls.append(ids)
        result = measure(ids)
        if len(calls) == (4 if failure == "confirmation" else 2):
            if failure == "refusal":
                raise TrialUnavailable("retry")
            if failure in ("trial", "context"):
                result[failure + "_sha256"] = "e" * 64
            else:
                result["cycles"] = 110 if failure == "confirmation" else 66
        elif ids == ["other"]:
            result["cycles"] = 50
        return result

    selected, report = compare_choices([component], ["base"], inconsistent, 3, 1, qualified=pins)
    assert "discarded_trials" in report and "skipped" not in report
    assert selected == ["other"] and len(report["comparisons"]) == 3
