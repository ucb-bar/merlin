from copy import deepcopy

from tests.assertions import raises

from merlin.common.digest import canonical_sha256
from merlin.testgen.workload.study_performance import performance_gate


def _panel(cases):
    return {
        "target": "example",
        "design_sha256": "target-artifact",
        "facts_sha256": "rtl-facts",
        "performance_candidates": {key: {"mapping": "dot", "shape_mkn": shape} for key, shape in cases.items()},
        "performance_cover": {"selected_cases": list(cases)},
        "performance_obligations": ["dot:tile:k", "dot:operand:2:n"],
        "performance_panels": {"bounds": {"cases": ["below", "at", "above"], "covers": ["dot:tile:k"]}},
        "functional_mapping_contracts": [{"mapping": "dot", "tile_mkn": [4, 4, 4]}],
        "captures": [{"application": "decoder", "phases": [{"program": "f", "phase": "step"}]}],
    }


def _case(key, shape, baseline, alternative, *, confirmation=None):
    def run(engine, cycles):
        return {"engine": engine, "passed": True, "timed_cycles": cycles}

    arms = {
        "stream": {"runs": [run("approx", baseline)]},
        "retain": {"runs": [run("approx", alternative)]} if alternative else {"refusal": "capacity"},
    }
    if confirmation:
        for config, cycles in zip(arms.values(), confirmation, strict=True):
            config["runs"].append(run("rtl", cycles))
    return {"case": key, "name": key, "shape_mkn": shape, "arms": arms}


def _receipt(panel, *rows):
    return {"study_panel_sha256": canonical_sha256(panel), "results": rows}


def test_measured_gate_pins_boundary_sides_and_compares_engine_winners():
    panel = _panel({"below": [4, 3, 4], "at": [4, 4, 4], "above": [4, 5, 4], "spills": [4, 5, 9]})
    panel["performance_candidates"]["above"]["application_sites"] = [
        {"application": "decoder", "program": "f", "site": "product"}
    ]
    receipt = _receipt(panel, _case("below", [4, 3, 4], 40, 45), _case("at", [4, 4, 4], 50, 48),
                       _case("above", [4, 5, 4], 60, 46, confirmation=(84, 100)),
                       _case("spills", [4, 5, 9], 78, None))
    gate = performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",))
    assert gate["selected_cases"] == ["above", "at", "below", "spills"]
    assert gate["witnesses"]["dot:tile:k"] == ["below", "at", "above"]
    assert gate["witnesses"]["dot:refusal:retain:capacity"] == ["above", "spills"]
    assert gate["witnesses"]["application:decoder:step:dense"] == ["above"]
    assert gate["crossovers"] == [{"mapping": "dot", "axis": "k", "cases": ["below", "at"],
                                   "winners": [["stream"], ["retain"]]}]
    assert gate["engine_comparisons"][0]["status"] == "reversal"
    assert gate["confirmation_needed"]["rtl"] == ["at", "below"]
    assert "dot:operand:2:n" in gate["uncovered"]
    assert gate == performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",))


def test_holdout_cannot_enter_development_selection():
    panel = _panel({"at": [4, 4, 4]})
    holdout_panel = _panel({"hidden": [4, 9, 4]})
    holdout_panel["source_panel_sha256"] = canonical_sha256(panel)
    archived = _receipt(holdout_panel, _case("hidden", [4, 9, 4], 90, 75, confirmation=(100, 80)))
    receipt = _receipt(panel, _case("at", [4, 4, 4], 50, 48))
    gate = performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",),
                            holdout={"panel": holdout_panel, "receipt": archived})
    assert gate["selected_cases"] == ["at"]
    assert gate["holdout"]["case_count"] == 1
    assert gate["holdout"]["timings"]["rtl"]["hidden"]["best_checked"] == ["retain"]
    overlap = deepcopy(holdout_panel)
    overlap["performance_candidates"]["hidden"]["shape_mkn"] = [4, 4, 4]
    with raises(ValueError, contains="overlaps"):
        performance_gate(panel, receipt, engine="approx", baseline="stream",
                         holdout={"panel": overlap, "receipt": archived})


def test_schedule_receipt_requires_exact_panel_and_unique_timing():
    panel = _panel({"at": [4, 4, 4]})
    row = _case("at", [4, 4, 4], 50, 48)
    receipt = _receipt(panel, row)
    with raises(ValueError, contains="exact study panel"):
        performance_gate({**panel, "facts_sha256": "changed"}, receipt, engine="approx", baseline="stream")
    row["arms"]["stream"]["runs"].append({"engine": "approx", "passed": True, "timed_cycles": 40})
    with raises(ValueError, contains="duplicate"):
        performance_gate(panel, receipt, engine="approx", baseline="stream")
    row["arms"]["stream"]["runs"].pop()
    row["arms"]["stream"]["runs"][0]["engine_build"] = {"sha256": {"simulator": "old"}}
    row["arms"]["retain"]["runs"][0]["engine_build"] = {"sha256": {"simulator": "new"}}
    with raises(ValueError, contains="mix builds"):
        performance_gate(panel, receipt, engine="approx", baseline="stream")
