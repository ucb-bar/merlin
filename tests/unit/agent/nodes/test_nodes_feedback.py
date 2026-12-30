"""Feedback levels, per-tier measurements and advisory tiers: what the brief tells the author, and what never gates."""

import json
import sys
from pathlib import Path

import pytest

from merlin.agent.config import FEEDBACK_LEVELS, GradeTier
from merlin.agent.nodes.steps.brief import build, seed_brief
from merlin.agent.nodes.steps.decide import after_round
from merlin.agent.nodes.steps.grade import Check, CommandGrader, Ladder, Verdict, ladder_from_tiers
from merlin.agent.state import RoundRecord, RunState

PROBE = {
    "cycles": 4627.4, "cycles_by_program": {"mm_8x8": 2000, "mm_16x16": 10706}, "engine": "spike-timing",
    "fidelity": "approximate",
    "profile_by_program": {"mm_8x8": {"busy_cycles": {"mesh": 1200, "dma": 300}, "utilization": {"mesh": 0.42},
                                      "trace": "/runs/r/mm_8x8.trace"}},
}  # fmt: skip
RTL = {
    "cycles": 5100, "cycles_by_program": {"mm_8x8": 5100}, "engine": "verilator", "fidelity": "rtl",
    "speedup": 1.2, "baseline_cycles": 6120, "speedup_by_program": {"mm_8x8": 1.2},
}  # fmt: skip
CHECKS = (Check("format/layout", True), Check("probe/mm_8x8", True), Check("rtl/mm_16x16", False, "3 elements wrong"))


def _verdict(checks=CHECKS, by_tier=None, advisory=None, error=None):
    v = Verdict(False, tuple(checks), 2.5, "probe", "probe: 2/2 programs correct", error, {}, (), by_tier or {},
                advisory or {})  # fmt: skip
    return v.to_dict()


def _state(*verdicts, final=None):
    rounds = [RoundRecord(i, "completed", "T", v, {"clean": True}, None, None, 1.0) for i, v in enumerate(verdicts)]
    return RunState("x", rounds=rounds, final=final)


# ---- levels --------------------------------------------------------------------------------


def test_capped_feedback_includes_other_failing_tiers():
    from merlin.agent.nodes.steps.brief import MAX_FAILURES

    repeated = [Check(f"panel/op_{i}", False, "same problem") for i in range(MAX_FAILURES)]
    other = Check("offload/detail", False, "another obligation")
    text = build(_state(_verdict(checks=[*repeated, other])))
    assert "another obligation" in text and "... and 1 more" in text


def test_the_levels_are_ordered_and_checks_is_todays_brief():
    assert list(FEEDBACK_LEVELS) == ["verdict", "checks", "performance", "profile"]
    state = _state(_verdict(by_tier={"probe": PROBE}))
    assert build(state) == build(state, "checks")
    text = build(state)
    assert (
        "| round | passed | checks | score | top tier |\n|---|---|---|---|---|\n| 0 | no | 2/3 | 2.5 | probe |" in text
    )
    assert "`rtl/mm_16x16`: 3 elements wrong" in text and "## Grader summary" in text
    assert "cycles" not in text and "spike-timing" not in text  # measurements start at the performance level


def test_the_verdict_level_hides_check_names_details_and_summary():
    passed_once = [Check("format/layout", True), Check("probe/mm_8x8", True), Check("rtl/mm_16x16", True)]
    state = _state(_verdict(passed_once), _verdict(by_tier={"probe": PROBE}, advisory={"lint": _advisory()}))
    text = build(state, "verdict")
    assert "| round | passed | checks |\n|---|---|---|\n| 0 | no | 3/3 |\n| 1 | no | 2/3 |" in text
    for hidden in ("mm_16x16", "rtl/", "probe", "elements wrong", "Grader summary", "lint", "Advisory", "cycles"):
        assert hidden not in text
    assert "## Regressions\n\n1 check that passed in an earlier round fails now." in text
    assert "rtl/mm_16x16" in build(state, "checks")  # named from the checks level up


def test_the_verdict_level_seed_brief_gives_counts_only():
    seed = {"source": "/s", "commit": "a" * 40, "verdict": _verdict()}
    assert "2/3 checks" in seed_brief(seed, "verdict") and "mm_16x16" not in seed_brief(seed, "verdict")
    assert "`rtl/mm_16x16`: 3 elements wrong" in seed_brief(seed, "checks")


def test_the_performance_level_labels_every_number_with_fidelity_and_engine():
    first = _verdict(by_tier={"probe": {**PROBE, "cycles": 5000.0}})
    state = _state(first, _verdict(by_tier={"probe": PROBE, "rtl": RTL}))
    text = build(state, "performance")
    assert "| round | passed | checks | score | top tier | probe cycles | rtl cycles |" in text
    assert (
        "| 0 | no | 2/3 | 2.5 | probe | 5,000 | - |" in text
        and "| 1 | no | 2/3 | 2.5 | probe | 4,627 | 5,100 |" in text
    )
    assert "- probe cycles: approximate, spike-timing" in text and "- rtl cycles: rtl, verilator" in text
    assert "## Performance after round 1" in text
    assert "- geomean: 4,627 cycles (approximate, spike-timing) over 2 correct programs" in text
    assert "- round 0: 5,000 cycles (same fidelity and engine)" in text
    assert "- geomean: 5,100 cycles (rtl, verilator) over 1 correct program" in text
    assert "- speedup over the baseline: 1.2x geomean (same engine; baseline geomean 6,120 cycles)" in text
    assert "`mm_8x8` 2,000; `mm_16x16` 10,706" in text and "`mm_8x8` 5,100 (1.2x)" in text
    assert "Engine profile" not in text and "busy_cycles" not in text
    assert "`rtl/mm_16x16`: 3 elements wrong" in text  # every lower level's content stays


def test_fusion_feedback_reports_unselected_modes_on_timed_programs():
    route = dict(unit="unit", mode="column_stack", preferred=False, selected=0, offered=3, example="dot")
    used = dict(route, mode="batch_products", selected=1)
    profile = {"activity": {"placement": {"fusion": [route, used]}}}
    probe = {**PROBE, "profile_by_program": {"mm_8x8": profile, "unscored": profile}}
    state = _state(_verdict(by_tier={"speed": probe}))
    text = build(state, "performance")
    assert "`unit.column_stack` outside the preference list, 0 of 3 selected" in text
    assert "unscored" not in text and "batch_products" not in text
    assert "column_stack" not in build(state, "checks")


def test_transfer_feedback_uses_traced_directions_on_timed_programs_only():
    profile = {"transfers": {"load": {"commands": 23, "max_row_bytes": 32},
                             "store": {"commands": 0, "max_row_bytes": 64}}}
    probe = {**PROBE, "profile_by_program": {"mm_8x8": profile, "unscored": profile}}
    state = _state(_verdict(by_tier={"boundary": probe}))
    text = build(state, "performance")
    assert "`mm_8x8` executed transfers — 23 loads up to 32 B/row" in text
    assert "64 B/row" not in text and "unscored" not in text
    assert "executed transfers" not in build(state, "checks")


def test_a_change_of_engine_or_fidelity_is_stated_and_never_compared():
    gsim = {**RTL, "engine": "gsim", "cycles": 4000}
    state = _state(_verdict(by_tier={"rtl": RTL}), _verdict(by_tier={"rtl": gsim}))
    text = build(state, "performance")
    assert "the engine or fidelity changed since round 0 (then rtl, verilator); do not compare" in text
    assert "rtl, verilator from round 0; rtl, gsim from round 1. The engine or fidelity changed" in text
    assert "5,100 cycles (same" not in text
    unpinned = {**RTL, "engine_build": {"pinned": False, "sha256": "f" * 64}}
    text = build(_state(_verdict(by_tier={"rtl": unpinned})), "performance")
    assert "5,100 cycles (rtl, verilator, unpinned build)" in text


def test_performance_comparison_requires_identical_timed_cases_and_invocation():
    from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL

    first = _verdict(by_tier={"probe": PROBE})
    partial = dict(PROBE, cycles=2000, cycles_by_program={"mm_8x8": 2000, "mm_16x16": None},
                   untimed=["mm_16x16"])
    text = build(_state(first, _verdict(by_tier={"probe": partial})), "performance")
    assert "over 1 correct program" in text
    assert "timed programs changed" in text and "same fidelity and engine" not in text
    initial = dict(PROBE, invocation_protocol=FIRST_PROTOCOL)
    other = dict(PROBE, invocation_protocol=WARM_PROTOCOL)
    text = build(_state(_verdict(by_tier={"probe": initial}), _verdict(by_tier={"probe": other})), "performance")
    assert "Invocation protocol changed" in text and "same fidelity and engine" not in text
    assert "first call from round 0" in text and "after one warmup from round 1" in text


def test_the_performance_level_says_when_nothing_was_measured():
    text = build(_state(_verdict(by_tier={"probe": {**PROBE, "cycles": None, "cycles_by_program": {}}})), "performance")
    assert "- no correct program, so no cycles (approximate, spike-timing)" in text
    assert "No grading tier reported cycles in this round." in build(_state(_verdict()), "performance")


def test_the_profile_level_summarises_the_engine_profile_with_caps():
    many = {f"p{i}": {"instructions": {"mvin": i, "compute": 2 * i}} for i in range(9)}
    state = _state(_verdict(by_tier={"probe": PROBE, "rtl": {**RTL, "profile_by_program": many}}))
    text = build(state, "profile")
    assert "## Engine profile after round 0" in text and "### `probe` (approximate, spike-timing)" in text
    line = "- `mm_8x8`: busy_cycles {mesh 1,200, dma 300}, utilization {mesh 0.42}, trace /runs/r/mm_8x8.trace"
    assert line in text
    assert "- `p1` (output not verified): instructions {compute 2, mvin 1}" in text
    assert "... and 3 more programs" in text and "`p8`" not in text
    assert "- geomean: 4,627 cycles (approximate, spike-timing)" in text  # performance stays
    assert "No engine reported profile measurements" in build(_state(_verdict(by_tier={"rtl": RTL})), "profile")


def test_final_tiers_stay_invisible_at_every_level():
    final = {
        "verdict": _verdict([Check("final/held_out", False, "secret")], by_tier={"verilator": RTL}),
        "passed": False,
    }
    state = _state(_verdict(), final=final)
    for level in FEEDBACK_LEVELS:
        text = build(state, level)
        assert "held_out" not in text and "secret" not in text and "verilator" not in text


# ---- advisory tiers in the brief -----------------------------------------------------------


def _advisory(passed=False, error=None, metrics=None):
    checks = (Check("fence_overlap", passed, "fence after every tile"), Check("dma_width", True))
    return Verdict(passed, checks, 0.5, "lint", "1/2 RTL checks", error, metrics or {}).to_dict()


def test_advisory_tiers_appear_from_the_checks_level_under_a_heading_that_says_they_do_not_gate():
    errored = Verdict(False, error="tier broken: exit 1: /hidden/path").to_dict()
    state = _state(_verdict(advisory={"lint": _advisory(), "broken": errored}))
    text = build(state, "checks")
    assert "## Advisory tiers (do not gate)" in text and "never decide whether a round passes" in text
    assert "- `lint`: 1/2 checks pass. 1/2 RTL checks\n  - `lint/fence_overlap`: fence after every tile" in text
    assert "- `broken`: could not be computed (grader error); it does not affect the run." in text
    assert "/hidden/path" not in text and "could not be computed. Treat" not in text


def test_a_failed_measurement_tells_the_author_which_checks_failed():
    verdict = _verdict() | {"passed": True, "measured": {"dense-speed": _advisory()}}
    for text in (build(_state(verdict), "checks"), seed_brief({"source": "s", "commit": "c" * 40, "verdict": verdict})):
        assert "## Measured tiers" in text and "  - `dense-speed/fence_overlap`: fence after every tile" in text
    assert "dense-speed" not in build(_state(verdict), "verdict")


def test_advisory_cycles_are_labelled_as_advisory():
    state = _state(_verdict(advisory={"rtl-checks": _advisory(metrics=RTL)}))
    text = build(state, "performance")
    assert "rtl-checks cycles (advisory)" in text and "### `rtl-checks` (advisory)" in text
    assert "5,100 cycles (rtl, verilator)" in text


# ---- grading: per-tier metrics and advisory tiers ------------------------------------------


def _tier(tmp_path, name, verdict=None, body=None, **kw):
    script = tmp_path / f"{name}.py"
    script.write_text(body or f"import json; print(json.dumps({verdict!r}))")
    return CommandGrader(GradeTier(name, (sys.executable, str(script)), tmp_path, timeout_s=10, **kw))


def test_two_tiers_reporting_cycles_keep_their_own_metrics(tmp_path):
    passed = {"passed": True, "checks": [{"name": "ok", "passed": True}]}
    tiers = [
        _tier(tmp_path, "qualify", {**passed, "metrics": {"sites_total": 3}}),
        _tier(tmp_path, "probe", {**passed, "metrics": PROBE}),
        _tier(tmp_path, "rtl", {**passed, "metrics": RTL}),
    ]
    v = Ladder(tiers).grade(tmp_path, 0, tmp_path)
    assert v.metrics_by_tier == {"qualify": {"sites_total": 3}, "probe": PROBE, "rtl": RTL}
    # The flat view keeps one tier's measurement whole: the rtl tier's, with nothing left from the probe tier.
    assert v.metrics == {"sites_total": 3, **RTL} and "profile_by_program" not in v.metrics
    assert Verdict.from_dict(v.to_dict()) == v
    old = Verdict.from_dict({"passed": True, "metrics": {"cycles": 9}})  # recorded before per-tier metrics
    assert old.metrics_by_tier == {} and old.advisory == {}


def test_advisory_tiers_run_after_an_early_stop_and_never_gate(tmp_path):
    half = {"passed": False, "checks": [{"name": "a", "passed": True}, {"name": "b", "passed": False}]}
    gating = [_tier(tmp_path, "public", half), _tier(tmp_path, "never", body="raise SystemExit('must not run')")]
    lint = _tier(tmp_path, "lint", {"passed": True, "checks": [{"name": "x", "passed": True}], "metrics": RTL})
    alone = Ladder(gating).grade(tmp_path, 0, tmp_path)
    v = Ladder(gating, advisory=[lint]).grade(tmp_path, 0, tmp_path)
    assert (v.passed, v.checks, v.score, v.tier, v.error, v.metrics) == (
        alone.passed, alone.checks, alone.score, alone.tier, alone.error, alone.metrics
    )  # fmt: skip
    assert v.progress_key() == alone.progress_key() and v.advisory["lint"]["passed"] is True
    assert v.advisory["lint"]["tier"] == "lint" and v.advisory["lint"]["metrics"] == RTL


def test_an_advisory_grader_error_is_noted_not_a_round_error(tmp_path):
    passing = _tier(tmp_path, "public", {"passed": True, "checks": [{"name": "a", "passed": True}]})
    broken = _tier(tmp_path, "lint", body="raise RuntimeError('checker crashed')")
    v = Ladder([passing], advisory=[broken]).grade(tmp_path, 0, tmp_path)
    assert v.passed and v.error is None and "checker crashed" in v.advisory["lint"]["error"]
    record = RoundRecord(0, "completed", "T", v.to_dict(), {"clean": True}, None, None, 1.0)
    assert after_round(RunState("x"), _budget(), record).value == "solved"


def test_advisory_results_do_not_move_the_plateau(tmp_path):
    state, budget = RunState("x"), _budget(plateau_rounds=2)
    for i, lint in enumerate((_advisory(False), _advisory(True), _advisory(True))):
        verdict = _verdict(advisory={"lint": lint})
        reason = after_round(state, budget, RoundRecord(i, "completed", "T", verdict, {"clean": True}, None, None, 1.0))
    assert reason is not None and reason.value == "plateau"


def test_ladder_from_tiers_runs_advisory_tiers_after_the_gating_ones(tmp_path):
    tiers = [GradeTier("public", ("x",), tmp_path), GradeTier("lint", ("y",), tmp_path, advisory=True)]
    ladder = ladder_from_tiers(tiers)
    assert [g.tier.name for g in ladder.graders] == ["public"] and [g.tier.name for g in ladder.advisory] == ["lint"]


def _budget(**kw):
    from merlin.agent.config import Budget

    return Budget(**kw)


@pytest.mark.parametrize("level", list(FEEDBACK_LEVELS))
def test_every_level_keeps_the_report_and_the_error_note(level):
    v = _verdict(error="tier rtl timed out")
    record = RoundRecord(0, "completed", "T", v, {"clean": True}, {"summary": "tiled by 16"}, None, 1.0)
    text = build(RunState("x", rounds=[record]), level)
    assert "## Your last report\n\ntiled by 16" in text and "could not be computed" in text


def test_each_program_shows_its_share_of_the_hardware_peak():
    timed = {"cycles": 700, "engine": "spike-timing", "fidelity": "cycle-approx", "cycles_by_program": {"a": 1000, "b": 490},
             "peak_percent_by_program": {"a": 25.0}, "speedup_by_program": {"a": 2.0}}
    text = build(_state(_verdict(by_tier={"perf": timed})), "performance")
    assert "`a` 1,000 (2x, 25% of peak); `b` 490" in text and "share of peak: " in text


def test_service_diagnosis_needs_a_correct_scored_window_but_no_reservation_counters(tmp_path):
    from pathlib import Path

    from merlin.agent.config import Objective
    from merlin.agent.nodes.steps.brief import diagnosis_brief

    def profile(demand):
        return {"activity": {
            "service": {"limit": "dram.read", "service_cycles": {"dram.read": demand}},
            "intensity_macs_per_byte": {"dram": 3},
            "streams": {f"{level}.read": {"unit": "B", "amount": amount}
                        for level, amount in [("dma", 80), ("device", 96), ("dram", 128)]},
        }}

    timed = {**PROBE, "cycles_by_program": {"small": 20, "large": 100, "inconsistent": 10},
             "profile_by_program": {"small": profile(8), "large": profile(76),
                                    "wrong": profile(80), "inconsistent": profile(125)}}
    other = {**PROBE, "cycles_by_program": {"unscored": 200}, "profile_by_program": {"unscored": profile(150)}}
    state = _state(_verdict(by_tier={"perf": timed, "check": other}))
    design = Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec"
    text = diagnosis_brief(state, design, tmp_path, objective=Objective("perf"))
    assert "`small` — dram.read 8 of 20 cycles (40%), gap 12 cycles" in text
    assert "3 MAC/DRAM byte" in text and "dma 80, device 96, dram 128" in text
    assert "Check 1 timing window" in text
    assert all(f"`{case}`" not in text for case in ("large", "wrong", "unscored", "inconsistent"))


def test_selected_region_does_not_imply_low_host_traffic():
    from merlin.agent.nodes.steps.brief import Measure, _priorities

    activity = {
        "cycles": 400,
        "service": {"limit": "compute", "service_cycles": {"compute": 100}},
        "reservations": {"host_exceeds_service": True, "host_resource": "cpu.issue",
                         "host_reservation_cycles": 300},
        "traffic_bytes": {"host_data": {"read": 7000, "write": 50},
                          "device": {"read": 123, "write": 0}},
        "placement": {"fusion": [
            {"unit": "core", "mode": "unused", "selected": 0},
            {"unit": "core", "mode": "window", "selected": 1},
        ]},
    }
    profile = {"activity": activity}
    measure = Measure("perf", {"cycles_by_program": {"op": 400},
                               "profile_by_program": {"op": profile}})
    text = _priorities("roofline", [measure])
    assert "Static selection includes `core.window`" in text and "unused" not in text
    assert "host data 7,000 B read / 50 B written" in text
    assert "device 123 B read / 0 B written" in text
    for mode in ("cycles-only", "nominal-utilization"):
        assert "core.window" not in _priorities(mode, [measure])
    profile["timing_complete"] = False
    assert "core.window" not in _priorities("roofline", [measure])
    profile["timing_complete"] = True
    activity["cycles"] = 401
    assert "core.window" not in _priorities("roofline", [measure])


def test_low_attainment_and_costly_gaps_share_the_brief_and_assignments():
    from merlin.agent.nodes.steps.brief import Measure, _service_lines
    from merlin.agent.stages import Objective, assign_performance_cases

    def profile(compute, transfer):
        return {"activity": {"service": {
            "limit": "compute" if compute > transfer else "link",
            "service_cycles": {"compute": compute, "link": transfer},
        }}}

    metrics = {
        "cycles": 100,
        "cycles_by_program": {"busy": 2000, "costly": 1000, "idle": 100, "tiny": 10},
        "profile_by_program": {"busy": profile(1950, 40), "costly": profile(50, 400),
                               "idle": profile(5, 2), "tiny": profile(1, 8)},
        "peak_percent_by_program": {"tiny": 0.01, "idle": 5, "costly": 5, "busy": 97.5},
    }
    verdict = Verdict(True, measured={"perf": {"metrics": metrics}})
    assignments, = assign_performance_cases(verdict, Objective("perf"), 1)
    assert [row["case"] for row in assignments] == ["idle", "costly", "tiny", "busy"]
    text = build(_state(verdict.to_dict()), "performance")
    assert text.index("`idle`") < text.index("`costly`") < text.index("`busy`")
    evidence = "\n".join(_service_lines([Measure("perf", metrics)]))
    assert evidence.index("`idle`") < evidence.index("`costly`")
    assert "gap 600 cycles" in evidence
    assert "`busy`" not in evidence and "`tiny`" not in evidence


def test_peak_only_priority_preserves_missing_timings_and_regressions():
    from merlin.agent.priorities import ranked_programs, service_window

    metrics = {"cycles_by_program": {"low": 100, "high": 200, "slower": 50},
               "peak_percent_by_program": {"low": 1, "high": 70, "slower": 85},
               "speedup_by_program": {"slower": 0.9}}
    assert ranked_programs(metrics, missing=["lost"]) == ["lost", "slower", "low", "high"]
    for demand in (float("nan"), True, 120):
        service = {"limit": "unit", "service_cycles": {"unit": demand}}
        assert service_window(100, {"service": service}) is None
    service = {"limit": "unit", "service_cycles": {"unit": 11, "link": 22}}
    assert service_window(100, {"service": service}) is None
    service["limit"] = "link"
    assert service_window(100, {"service": service, "cycles": 101}) is None


def test_measured_routes_use_the_selected_cover_and_only_timed_programs():
    from merlin.agent.nodes.steps.brief import Measure, _host_gap_lines
    from merlin.oot.repository.forms import host_gaps

    search = {
        "selected": ["fallback"], "baseline": ["other"],
        "alternatives": [dict(id="fallback", unit="host", sites=["add", "tail"]), dict(id="other", unit="host", sites=["x"])],
        "refusals": [dict(code="backend_capability", unit="vpu", mapping="sum",
                          parameters={"elementwise": {"operation": "add", "shape": list(shape)}}, sites=[site])
                     for site, shape in (("add", (4, 9)), ("x", (64,)), ("tail", (2, 1)), ("add", (4, 9)))],
    }
    placement = {"host_gaps": host_gaps(search, cover="selected")}
    profile = {"activity": {"placement": placement}}
    measure = Measure("speed", dict(cycles_by_program={"correct": 110},
                                    profile_by_program={"incorrect": profile, "correct": profile}))
    report = "\n".join(_host_gap_lines([measure]))
    assert "`correct`" in report and "incorrect" not in report
    assert "`vpu.sum` via `dispatch_elementwise / add`, including `add`" in report
    assert "4×9" in report and "38 static output elements" in report
    search["refusals"].append(dict(search["refusals"][-1], sites=["tail"]))
    assert "static_output_elements" not in host_gaps(search, cover="selected")[0]


def test_route_feedback_separates_activations_and_reports_the_largest_timed_example():
    from merlin.agent.nodes.steps.brief import Measure, _host_gap_lines
    from merlin.oot.repository.forms import host_gaps

    profiles = {}
    for name, size, relu in (("a", 32, False), ("b", 512, True), ("c", 256, False)):
        search = {
            "selected": ["host"],
            "alternatives": [dict(id="host", unit="host", sites=[name])],
            "refusals": [dict(code="backend_capability", unit="array", mapping="sum", sites=[name],
                              parameters={"elementwise": dict(operation="add", shape=[size], relu=relu)})],
        }
        gaps = host_gaps(search, cover="selected")
        profiles[name] = {"activity": {"placement": {"host_gaps": gaps}}}
    measure = Measure("speed", dict(cycles_by_program={name: 100 for name in profiles}, profile_by_program=profiles))
    common, activated = _host_gap_lines([measure, measure])[-2:]
    assert "2 timed programs" in common and "`c`" in common and "256 static output elements" in common
    assert "1 timed program" in activated and "`b`" in activated and "add / ReLU" in activated


def test_the_library_treatment_names_what_the_time_goes_to_and_the_passes_that_fit(tmp_path):
    from pathlib import Path

    from functools import partial

    from merlin.agent.config import Objective
    from merlin.agent.nodes.steps.brief import diagnosis_brief

    library_brief = partial(diagnosis_brief, passes=True)

    designs = Path(__file__).resolve().parents[4] / "examples" / "designs"
    timed = {"cycles": 700, "engine": "spike-timing", "fidelity": "cycle-approx",
             "cycles_by_program": {"mm_small": 637, "mm_wide": 9000},
             "profile_by_program": {
                 "mm_small": {"busy_cycles": {"accelerator.controller.execute": 105, "memory.dram.read": 120}},
                 "mm_wide": {"busy_cycles": {"accelerator.controller.execute": 900, "memory.dram.read": 7000}},
                 "mm_wrong": {"busy_cycles": {"cpu.issue": 9}}}}  # fmt: skip
    state = _state(_verdict(by_tier={"perf": timed}))
    text = library_brief(state, designs / "gemmini" / "spec", tmp_path)
    movement, waiting = text.index("### Movement: `mm_wide`"), text.index("### Waiting: `mm_small`")
    assert movement < waiting and "mm_wrong" not in text  # the slowest first; only correct programs are timed
    assert "`memory.dram.read` (movement) is busy 78% of the time" in text
    assert "`memory.dram.read`, is busy 19% of the time" in text
    assert "`contract.accumulate` (checked)" in text[movement:waiting] and "oot_compare" not in text
    assert "oot_compare(without=" in library_brief(state, designs / "gemmini" / "spec", tmp_path, ablation=True)
    diagnosis = diagnosis_brief(state, designs / "gemmini" / "spec", tmp_path)
    assert "`memory.dram.read` (movement) is busy 78% of the time" in diagnosis and "accumulate" not in diagnosis
    # A correctness tier's programs are not what the run optimizes.
    checked = {**timed, "cycles_by_program": {"op": 90000}, "profile_by_program": {"op": {"busy_cycles": {"cpu.issue": 80000}}}}
    both = _state(_verdict(by_tier={"panel": checked, "perf": timed}))
    assert "`op`" in library_brief(both, designs / "gemmini" / "spec", tmp_path)
    assert library_brief(both, designs / "gemmini" / "spec", tmp_path, objective=Objective("perf")) == text
    # Before round 0, and after a round that was not timed, the seed's grade is the last timed one.
    seeded = RunState("x", seed={"verdict": _verdict(by_tier={"perf": timed})}, rounds=_state(_verdict(error="x")).rounds)
    assert library_brief(seeded, designs / "gemmini" / "spec", tmp_path) == text
    # Another engine's units mean nothing here, and an untimed round suggests nothing.
    other = {**timed, "engine": "gsim"}
    assert library_brief(_state(_verdict(by_tier={"rtl": other})), designs / "gemmini" / "spec", tmp_path) is None


def test_refused_timing_keeps_correctness_and_does_not_leak_simulator_text():
    metrics = dict(PROBE, cycles=None, cycles_by_program={}, untimed=["conv"], lost_timing=["conv"],
                   profile_by_program={"dot": {"timeout_s": 60},
                                       "conv": {"timing_refusal": "write_epoch_shared_cache",
                                                "unresolved": ["/private/simulator/input"]}})
    text = build(_state(_verdict(by_tier={"probe": metrics})), "profile")
    assert "`conv` (correct, timing unavailable)" in text
    assert "`dot` (simulation timed out)" in text
    assert "1 correct program" in text and "no correct program" not in text
    assert "paired speedup unavailable" in text and "store ranges" in text
    assert "/private" not in text

    metrics["profile_by_program"]["conv"]["timing_refusal"] = "load_packet_mapping"
    text = build(_state(_verdict(by_tier={"probe": metrics})), "profile")
    assert "load width" in text and "store ranges" not in text and "/private" not in text

    paired = dict(PROBE, untimed=["mm_8x8"], baseline_cycles_by_program={"mm_8x8": None, "mm_16x16": 400})
    text = build(_state(_verdict(by_tier={"probe": paired})), "profile")
    assert "candidate timed but baseline timing unavailable" in text
    assert "no cycle estimate" not in text and "correct, timing unavailable" not in text


def test_unavailable_checks_do_not_hide_compiler_errors_or_count_as_regressions():
    from merlin.agent.nodes.steps.brief import MAX_FAILURES

    skipped = [Check(f"proof/{i}", False, "not run: no declared passes") for i in range(MAX_FAILURES)]
    mount = Check("proof/mount", False, "compile: bwrap: Can't bind mount /private/run")
    error = Check("proof/build", False, "undeclared identifier")
    before = _verdict(checks=[Check(c.name, True) for c in [*skipped, mount]])
    state = _state(before, _verdict(checks=[*skipped, mount, error]))
    text = build(state)
    assert text.index("undeclared identifier") < text.index("Sandbox launch failures") < text.index("Checks not run")
    assert "no declared passes" in text and "/private" not in text
    assert "Regressions" not in text and "Regressions" not in build(state, "verdict")
    assert not state.rounds[-1].verdict_obj.passed


# ---- programs nobody measured ---------------------------------------------------------------


def test_the_brief_keeps_an_unmeasured_check_apart_from_the_failures():
    printed = {"passed": False, "checks": [{"name": "a", "passed": False, "detail": "3 elements wrong"},
                                           {"name": "b", "passed": None, "detail": "not measured: spike"}]}  # fmt: skip
    argv = (sys.executable, "-c", f"print({json.dumps(json.dumps(printed))})")
    verdict = ladder_from_tiers([GradeTier("run", argv, Path.cwd(), 30)]).grade(Path.cwd(), 0, Path.cwd())
    before = Verdict(True, (Check("run/a", True), Check("run/b", True)))
    state = _state(before.to_dict(), json.loads(json.dumps(verdict.to_dict())))
    text = build(state)
    failing, _, unmeasured = text.partition("## Not measured after round 1")
    assert "| 1 | no | 0/2 (1 not measured) |" in text and "| 1 | no | 0/2 (1 not measured) |" in build(state, "verdict")
    assert "`run/a`: 3 elements wrong" in failing and "run/b" not in failing
    unmeasured, _, regressions = unmeasured.partition("## Regressions")
    assert "`run/b`: not measured: spike" in unmeasured and "nobody saw a wrong answer" in unmeasured
    assert "`run/a`" in regressions and "run/b" not in regressions
    assert not verdict.passed


def test_only_matched_distinct_trials_reduce_priority_temporarily():
    from merlin.agent.nodes.steps.brief import Measure
    from merlin.agent.priorities import recent_stalls
    from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL

    def trial(binary, cycles=100, *, protocol=FIRST_PROTOCOL, scope="window", model="v1"):
        activity = {"elf_sha256": binary, "scope_sha256": scope, "cycles": cycles,
                    "service": {"limit": "read", "service_cycles": {"read": 25}}}
        return Measure("perf", {**PROBE, "invocation_protocol": protocol, "cycles_by_program": {"op": cycles},
                                "engine_build": {"sha256": {"model": model}},
                                "profile_by_program": {"op": {"activity": activity}}})

    first, second, third = trial("a"), trial("b"), trial("c", 120)
    assert recent_stalls(third, [second, second, first]) == {"op": 2}
    assert not recent_stalls(third, [third, third, third, second, first])
    assert not recent_stalls(trial("d", 80), [third, second, first])
    for difference in ({"protocol": WARM_PROTOCOL}, {"scope": "elsewhere"}, {"model": "v2"}):
        assert not recent_stalls(trial("b", **difference), [first])


def test_frequency_uses_only_matching_anchors_and_keeps_boundary_probes():
    from merlin.agent.nodes.steps.brief import Measure, _service_lines
    from merlin.agent.priorities import ranked_programs
    from merlin.oot.grading.panel import application_counts

    data = {"idle": (50, 1), "costly": (500, 100), "frequent": (40, 25), "edge": (100, 70)}
    panel = {"cases": {"frequent": {"application_occurrences": 35, "application_sites": ["private"]},
                       "edge": {"application_occurrences": 0}, "held": {"application_occurrences": 99}}}
    counts = application_counts(panel, data)
    assert counts == {"frequent": 35}
    metrics = {
        "cycles_by_program": {name: c for name, (c, _) in data.items()},
        "application_occurrences_by_program": counts,
        "profile_by_program": {name: {"activity": {"service": {"limit": name, "service_cycles": {name: d}}}}
                               for name, (_, d) in data.items()},
    }
    assert ranked_programs(metrics) == ["idle", "costly", "frequent", "edge"]
    assert ranked_programs(metrics, stalls={"idle": 2})[0] == "costly"
    text = "\n".join(_service_lines([Measure("perf", metrics)]))
    assert "35 captured occurrences" in text and "private" not in text and "held" not in text
    with pytest.raises(ValueError, match="nonnegative"):
        application_counts({"cases": {"edge": {"application_occurrences": True}}}, ["edge"])


def test_feedback_separates_running_near_a_bound_from_changing_it():
    from merlin.agent.config import Objective
    from merlin.agent.nodes.steps.brief import priority_brief
    from merlin.agent.priorities import service_window

    def activity(read, compute):
        return {
            "service": {"limit": "compute" if compute > read else "read",
                        "service_cycles": {"compute": compute, "read": read}},
            "useful_macs": 400, "roofline": {"peak_macs_per_cycle": 4},
            "streams": {"read": {"unit": "B", "amount": read * 2, "capacity_per_cycle": 2},
                        "compute": {"unit": "MAC", "amount": compute * 4, "capacity_per_cycle": 4}},
        }

    fast = activity(950, 100)
    idle = activity(110, 100)
    idle["issue"] = {"other_per_custom": 8, "other_per_mac": 0.04, "comment": "private-path"}
    idle["output_cost"] = {"write_ratio": 4, "interior_positions": 9, "positions_per_image": 25}
    padded = activity(20, 200)
    assert service_window(1000, fast).sensitivity == 850
    assert service_window(250, padded).sensitivity == 100
    assert service_window(250, activity(20, 100)).sensitivity == 0
    assert service_window(250, activity(150, 150)).sensitivity == 0
    assert service_window(250, {**padded, "streams": {}}).sensitivity == 0
    metrics = {"cycles": 300, "cycles_by_program": {"busy": 1000, "idle": 2000},
               "peak_percent_by_program": {"busy": 10, "idle": 5},
               "profile_by_program": {"busy": {"activity": fast}, "idle": {"activity": idle}}}
    state = _state(_verdict(by_tier={"perf": metrics, "unscored": metrics}))
    objective = Objective("perf")
    common = build(state, "performance", cycle_report=True)
    assert "of peak" not in common and "attainment" not in common
    cycles, nominal, roof = [priority_brief(state, mode, objective)
                             for mode in ("cycles-only", "nominal-utilization", "roofline")]
    assert "2,000 cycles" in cycles and "peak" not in cycles
    assert "5% of peak" in nominal and "attainment" not in nominal
    assert "8 other instructions/custom" in roof and "4 × output bytes" in roof
    assert "9/25 interior" in roof and "private-path" not in roof
    assert "instructions/custom" not in cycles + nominal
    assert "95% attainment" in roof and "950 → 100 cycles" in roof
    assert "1,900 bytes" in roof and "unscored" not in cycles + nominal + roof


def test_live_feedback_respects_treatment_and_snapshot_without_waiting_for_every_case(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.agent.config import Experiment, GradeSchedule, Objective, RunConfig
    from merlin.agent.nodes.steps.brief import live_brief, pending_brief, provisional
    from merlin.agent.telemetry import _first_cases
    from merlin.oot.engines import Outcome
    from merlin.oot.grading import measurement, panel

    config = RunConfig("train", "", "", tmp_path, tmp_path, objective=Objective("speed"),
                       grading=GradeSchedule(background=True), experiment=Experiment(1, feedback_level="performance"))
    assert not config.early_tuning and config.live_feedback
    assert not replace(config, objective=None).live_feedback
    assert not replace(config, experiment=Experiment(1, feedback_level="checks")).live_feedback
    directory = tmp_path / "rounds/000"
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "speed")
    monkeypatch.setenv("MERLIN_ROUND_DIR", str(directory))
    monkeypatch.setenv("MERLIN_SNAPSHOT_DIGEST", "tree")
    engine = SimpleNamespace(engine=SimpleNamespace(fidelity="cycle-approx", name="pinned"),
                             engine_build={"pinned": True})
    profile = dict(estimated_cycles=80, timing_complete=True, report="private",
                   activity=dict(cycles=80, useful_macs=20, secret="private",
                                 resources={"cpu.issue": dict(busy_unit_cycles=120, capacity=2, trace="private")},
                                 groups={"accelerator": dict(active_lower=12, active_upper=35, trace="private")},
                                 service=dict(limit="read", service_cycles={"read": 40, "compute": 10})))
    profile["activity"].update(issue=dict(other_per_custom=19, trace="private"),
                               output_cost=dict(write_ratio="private", instructions_per_output=14,
                                                full_window_bytes=96, source_bytes=24),
                               static_device=dict(division_sites=5, stack_bytes=float("inf"), largest_asm_buffer_bytes=96))
    result = Outcome("projection", "op", {}, True, cycles=80, peak_cycles=10, profile=profile)
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "functional")
    panel._publish_timing(engine, 0, result, measurement.FIRST_PROTOCOL)
    early = pending_brief(directory, "tree", config.objective, "roofline")
    record = replace(_state(_verdict()).rounds[0], digest="tree")
    assert early in live_brief(tmp_path, [record], config.objective, "roofline")
    assert "grade pending" in live_brief(tmp_path, [replace(record, pending=True)], config.objective, "roofline")
    for verdict in (_verdict(error="grader failure"), _verdict(by_tier={"speed": PROBE})):
        settled = replace(record, verdict=verdict)
        assert not live_brief(tmp_path, [settled], config.objective, "roofline")
    assert "Unscored checks" in early and "first call" in early
    assert "19 other instructions/custom" in early and "14 instructions/output" in early
    assert "matches full window expansion (4× input)" in early
    assert "window expansion" not in pending_brief(directory, "tree", config.objective, "cycles-only")
    assert "5 static division" in early and "private" not in early
    assert "instructions" not in pending_brief(directory, "tree", config.objective, "cycles-only")
    assert "instructions" not in pending_brief(directory, "tree", config.objective, "nominal-utilization")
    assert all("private" not in file.read_text() for file in (directory / "progress").glob("*.json"))
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "speed")
    panel._publish_timing(engine, 0, result, measurement.WARM_PROTOCOL, 3)
    assert "functional" not in pending_brief(directory, "tree", config.objective, "roofline")
    assert "private" not in next((directory / "progress").glob("*.json")).read_text()
    assert not provisional(directory, "other")
    assert _first_cases(tmp_path, {"digest": "tree", "index": 0})["speed"]["program"] == "projection"
    assert not _first_cases(tmp_path, {"digest": "other", "index": 0})
    def brief(mode):
        return pending_brief(directory, "tree", config.objective, mode)

    assert "80 cycles" in brief("cycles-only") and "peak" not in brief("cycles-only")
    assert "after one warmup" in brief("nominal-utilization") and "12.5% of peak" in brief("nominal-utilization")
    assert "gap" not in brief("nominal-utilization")
    assert "gap 40 cycles" in brief("roofline") and "3 captured occurrences" in brief("roofline")
    assert "cpu.issue reserved 60 of 80" in brief("roofline")
    assert "accelerator active 12–35" in brief("roofline")
    assert "cpu.issue" not in brief("cycles-only") + brief("nominal-utilization")
    assert not pending_brief(directory, "other", config.objective, "roofline")


def test_readout_counts_only_the_selected_variant_and_same_timing_window():
    from merlin.agent.nodes.steps.brief import Measure, _readout_lines
    from merlin.compiler.semantic.work import selected_readouts

    grouped = {"columns": 4, "values": [0.25, 0.125]}
    routes = [dict(unit="unit", variant=i, parameters=dict(scale=value)) for i, value in enumerate([1, grouped])]
    site = dict(placed="unit", variant=1, alternatives=routes)
    selected = selected_readouts([site, dict(site, placed="host"), dict(site, variant=3)])
    assert selected == {"grouped": 1}
    activity = dict(placement={"selected_readouts": selected}, cycles=20)
    classes = {"cpu.int_to_fp": 8, "cpu.fp_multiply": 8, "cpu.fp_to_int": 8, "cpu.fp_to_int.f32": 8}
    profile = dict(activity=activity, instruction_classes=classes)
    measure = Measure("timing", dict(cycles_by_program={"ok": 20, "stale": 40},
                                     profile_by_program={"ok": profile, "wrong": profile, "stale": profile}))
    note = " ".join(_readout_lines(measure))
    assert "`ok`" in note and "1 grouped" in note and "float to integer 8" in note
    assert "stale" not in note and "wrong" not in note and "0.125" not in note
    del classes["cpu.fp_to_int"]
    assert not _readout_lines(measure)


def test_round_deltas_bind_inputs_engine_and_window_without_leaking_counters_to_controls():
    from merlin.oot.grading.measurement import WARM_PROTOCOL

    def metrics(costs, dispatches, digest="a"):
        profiles = {}
        for name, cycles in costs.items():
            profiles[name] = dict(
                activity=dict(cycles=cycles, placement=dict(dispatches=dispatches),
                              traffic_bytes={"device": {"read": 2048 * dispatches}}),
                timing_complete=True, target_commands={"load": dispatches, "fence": dispatches * 2},
            )
        return dict(PROBE, cycles_by_program=costs, profile_by_program=profiles,
                    workload_sha256=digest * 64, invocation_protocol=WARM_PROTOCOL,
                    engine_build={"pinned": True, "sha256": {"model": "x"}})

    def compare(then, now, **kwargs):
        state = _state(*[_verdict(by_tier={"panel": entry}) for entry in (then, now)])
        return build(state, "performance", **kwargs)

    then = metrics({"gain": 400, "loss": 100}, 4)
    now = metrics({"gain": 200, "loss": 200}, 1)
    text = compare(then, now)
    assert "`gain` -200 cycles" in text and "`loss` +100 cycles" in text
    assert "device read B 8,192 → 2,048" in text and "fence 8 → 2" in text
    assert "static dispatches" not in compare(then, now, cycle_report=True)
    assert "Workload identity changed" in compare(then, dict(now, workload_sha256="b" * 64))
    now["profile_by_program"]["gain"]["activity"]["cycles"] = 1
    assert "`gain` -200 cycles" not in compare(then, now)
