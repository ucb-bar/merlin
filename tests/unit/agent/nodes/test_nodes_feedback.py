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
    assert "- `p1` (output not correct): instructions {compute 2, mvin 1}" in text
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
                   profile_by_program={"conv": {"timing_refusal": "write_epoch_shared_cache",
                                                "unresolved": ["/private/simulator/input"]}})
    text = build(_state(_verdict(by_tier={"probe": metrics})), "performance")
    assert "1 correct program" in text and "no correct program" not in text
    assert "paired speedup unavailable" in text and "store ranges" in text
    assert "/private" not in text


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
