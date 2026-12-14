"""Feedback levels and advisory tiers end to end: the requantize example, scripted turns, fake measuring tiers."""

import dataclasses
import json
import sys

import pytest

from tests.assertions import raises
from scripted import EXAMPLE, RIGHT, WRONG, ScriptedRunner, report

from merlin.agent import Architect, ConfigError, Experiment, StopReason, load_config
from merlin.agent.codex import TurnStatus
from merlin.agent.config import GradeTier
from merlin.agent.experiments import resolve
from merlin.oot.repository import provenance

# A gating tier that always passes and measures on an approximate engine; its cycles fall each round.
PERF = """import json, os
r = int(os.environ["MERLIN_LOOP_ROUND"])
cycles = {"mm_8x8": 2000 - 100 * r, "mm_16x16": 8000 - 400 * r}
print(json.dumps({"passed": True, "checks": [{"name": p, "passed": True} for p in cycles],
                  "metrics": {"cycles": (cycles["mm_8x8"] * cycles["mm_16x16"]) ** 0.5, "cycles_by_program": cycles,
                              "engine": "spike-timing", "fidelity": "approximate", "untimed": ["mm_loop"],
                              "profile_by_program": {"mm_8x8": {"busy_cycles": {"mesh": 900}}}}}))
"""
# An advisory tier that always fails one check and measures on RTL.
LINT = """import json
print(json.dumps({"passed": False, "summary": "1/2 RTL checks",
                  "checks": [{"name": "fence_overlap", "passed": False, "detail": "a fence after every tile"},
                             {"name": "dma_width", "passed": True}],
                  "metrics": {"cycles": 9100, "cycles_by_program": {"mm_8x8": 9100}, "engine": "verilator",
                              "fidelity": "rtl"}}))
"""


@pytest.fixture(autouse=True)
def _no_codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


def _script(tmp_path, name, body):
    folder = tmp_path / "graders"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(body)
    return folder


def _run(tmp_path, *, level="performance", lint=LINT, steps=None):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    public, final = config.tiers
    perf = GradeTier("perf", (sys.executable, "perf.py"), _script(tmp_path, "perf", PERF), 30.0)
    advisory = GradeTier(
        "rtl-checks", (sys.executable, "lint.py"), _script(tmp_path, "lint", lint), 30.0, advisory=True
    )
    config = dataclasses.replace(
        config, tiers=(perf, public, advisory, final), experiment=Experiment(1, feedback_level=level)
    )
    config.validate()
    steps = steps or [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report())]
    runner = ScriptedRunner(config.workspace, steps)
    arch = Architect(config, runners={"author": runner}, sleep=lambda s: None)
    return arch, arch.run(), runner


def test_a_performance_run_briefs_labelled_cycles_and_advisory_results(tmp_path):
    arch, result, runner = _run(tmp_path)
    # Solved although the advisory tier failed in every round.
    assert result.reason is StopReason.SOLVED and len(result.state.rounds) == 2 and result.grant.id == "EL1@performance"
    first = result.state.rounds[0].verdict
    # Round 0 stopped at the failing public tier, and the advisory tier still ran.
    assert first["tier"] == "perf" and not first["passed"] and set(first["metrics_by_tier"]) == {"perf", "public"}
    assert first["advisory"]["rtl-checks"]["passed"] is False
    assert not any(c["name"].startswith("rtl-checks/") for c in first["checks"])
    brief = (arch.run_dir / "rounds" / "001" / "brief.md").read_text()
    assert brief.strip() in runner.requests[1].prompt
    assert "| round | passed | checks | score | top tier | perf cycles | rtl-checks cycles (advisory) |" in brief
    assert "- geomean: 4,000 cycles (approximate, spike-timing) over 2 correct programs" in brief
    assert "- geomean: 9,100 cycles (rtl, verilator) over 1 correct program" in brief
    assert "- no cycle estimate for 1 correct program(s): `mm_loop`. The engine could not time them" in brief
    assert "## Advisory tiers (do not gate)" in brief and "`rtl-checks/fence_overlap`" in brief
    assert "final/" not in brief and "Engine profile" not in brief
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    assert grant["feedback_level"] == "performance" and grant["id"] == "EL1@performance"


def test_the_profile_level_adds_the_engine_profile(tmp_path):
    arch, result, _ = _run(tmp_path, level="profile")
    brief = (arch.run_dir / "rounds" / "001" / "brief.md").read_text()
    assert result.grant.id == "EL1@profile" and "- `mm_8x8`: busy_cycles {mesh 900}" in brief


def test_the_verdict_level_names_no_check_and_no_advisory_tier(tmp_path):
    arch, result, _ = _run(tmp_path, level="verdict")
    brief = (arch.run_dir / "rounds" / "001" / "brief.md").read_text()
    assert result.reason is StopReason.SOLVED and "| 0 | no | 4/5 |" in brief
    assert "zero_point" not in brief and "rtl-checks" not in brief and "cycles" not in brief


def test_an_advisory_tier_that_errors_is_noted_and_the_run_goes_on(tmp_path):
    arch, result, _ = _run(tmp_path, level="checks", lint="raise SystemExit('checker crashed')")
    assert result.reason is StopReason.SOLVED  # not grader_error
    entry = result.state.rounds[0].verdict["advisory"]["rtl-checks"]
    assert "checker crashed" in entry["error"] and result.state.rounds[0].verdict["error"] is None
    brief = (arch.run_dir / "rounds" / "001" / "brief.md").read_text()
    assert "- `rtl-checks`: could not be computed (grader error); it does not affect the run." in brief
    assert "checker crashed" not in brief


def test_advisory_failures_never_stop_or_extend_a_run(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 3
    with_lint = _run(tmp_path / "a", steps=steps)[1]
    without = _run(tmp_path / "b", steps=steps, lint="import json; print(json.dumps({'passed': True}))")[1]
    assert with_lint.reason is without.reason is StopReason.PLATEAU
    assert len(with_lint.state.rounds) == len(without.state.rounds) == 3


# ---- config, grant id, provenance ----------------------------------------------------------


def _config(tmp_path, *, tiers=None, **experiment):
    raw = json.loads(EXAMPLE.read_text())
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(EXAMPLE.parent / "grader")
    if tiers is not None:
        raw["grader"]["tiers"] = tiers(raw["grader"]["tiers"])
    raw["experiment"].update(experiment)
    raw.update(workspace_template=None, task={"prompt": "do it"})
    (tmp_path / "run.json").write_text(json.dumps(raw))
    return load_config(tmp_path / "run.json")


def test_config_validates_feedback_levels_and_advisory_tiers(tmp_path):
    assert _config(tmp_path).experiment.feedback_level == "checks"
    assert _config(tmp_path, feedback_level="profile").experiment.feedback_level == "profile"
    with raises(ConfigError, contains="unknown experiment.feedback_level 'cycles'"):
        _config(tmp_path, feedback_level="cycles")
    lint = {"name": "lint", "argv": ["true"], "cwd": str(EXAMPLE.parent / "grader"), "advisory": True}
    config = _config(tmp_path, tiers=lambda t: [*t, lint])
    assert [t.advisory for t in config.tiers] == [False, False, True]
    with raises(ConfigError, contains="both final and advisory"):
        _config(tmp_path, tiers=lambda t: [t[0], {**t[1], "advisory": True}])
    with raises(ConfigError, contains="not final and not advisory"):
        _config(tmp_path, tiers=lambda t: [{**t[0], "advisory": True}, t[1]])


def test_the_feedback_level_is_named_in_the_grant_id_only_when_not_the_default():
    assert resolve(3).id == "EL3" and resolve(3, feedback_level="checks").id == "EL3"
    grant = resolve(3, drop=["cca"], feedback=["unused-tools"], feedback_level="verdict")
    assert grant.id == "EL3-cca@verdict~unused-tools" and grant.to_dict()["feedback_level"] == "verdict"


def test_the_report_records_the_feedback_level_and_each_final_tiers_labelled_cycles():
    rec = {
        "created_at": "now", "run": {"name": "r"},
        "experiment": {"grant": "EL3@performance", "feedback_level": "performance", "feedback": ["unused-tools"]},
        "final": {"passed": True, "verdict": {
            "metrics": {"cycles": 5100},
            "metrics_by_tier": {"spike": {"cycles": 4627, "engine": "spike-timing", "fidelity": "approximate"},
                                "verilator": {"cycles": 5100, "engine": "verilator", "fidelity": "rtl"}}}},
    }  # fmt: skip
    text = provenance.report_markdown(rec, [], {})
    assert "| feedback | level `performance`, treatments `unused-tools` |" in text
    assert "| cycles (geomean) `spike` (approximate, spike-timing) | 4,627 |" in text
    assert "| cycles (geomean) `verilator` (rtl, verilator) | 5,100 |" in text
    assert "| feedback | level `checks`, treatments none |" in provenance.report_markdown({"created_at": "now"}, [], {})
