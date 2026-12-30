"""Feedback levels, per-tier measurements and advisory tiers: what the brief tells the author, and what never gates."""

import sys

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
    tiers = [
        _tier(tmp_path, "qualify", {"passed": True, "metrics": {"sites_total": 3}}),
        _tier(tmp_path, "probe", {"passed": True, "metrics": PROBE}),
        _tier(tmp_path, "rtl", {"passed": True, "metrics": RTL}),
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
    assert "`large` — dram.read 76 of 100 cycles (76%)" in text
    assert "3 MAC/DRAM byte" in text and "dma 80, device 96, dram 128" in text
    assert "Check 1 timing window" in text
    assert all(f"`{case}`" not in text for case in ("small", "wrong", "unscored", "inconsistent"))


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
