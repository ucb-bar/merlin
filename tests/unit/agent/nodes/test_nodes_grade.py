import sys

from merlin.agent.config import GradeTier
from merlin.agent.nodes.steps.grade import CommandGrader, Ladder, parse_verdict


def _tier(tmp_path, name, body):
    script = tmp_path / f"{name}.py"
    script.write_text(body)
    return CommandGrader(GradeTier(name, (sys.executable, str(script)), tmp_path, timeout_s=10))


def _prints(verdict, preamble=""):
    return f"import json; {preamble}print(json.dumps({verdict!r}))"


PASS = _prints({"passed": True, "checks": [{"name": "a", "passed": True}]})
HALF = _prints(
    {
        "passed": False,
        "checks": [{"name": "a", "passed": True}, {"name": "b", "passed": False, "detail": "off by one"}],
    },
    preamble='print("log line"); ',
)


def test_parse_verdict_defaults_score_to_check_fraction():
    v = parse_verdict(
        'noise\n{"passed": false, "checks": [{"name": "x", "passed": true}, {"name": "y", "passed": false}]}'
    )
    assert v.score == 0.5 and v.n_passed == 1


def test_ladder_stops_at_first_failing_tier(tmp_path):
    never = _tier(tmp_path, "never", "raise SystemExit('should not run')")
    v = Ladder([_tier(tmp_path, "fast", PASS), _tier(tmp_path, "slow", HALF), never]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and v.error is None
    assert v.tier == "fast"
    assert v.score == 1.5  # one tier passed plus half of the next
    assert [c.name for c in v.failing()] == ["slow/b"]


def test_a_complete_ladder_runs_every_tier_and_keeps_metrics_and_artifacts(tmp_path):
    measured = _prints({"passed": True, "metrics": {"cycles": 9}, "artifacts": [{"path": "a.elf", "run": "r"}]})
    v = Ladder([_tier(tmp_path, "slow", HALF), _tier(tmp_path, "fpga", measured)], complete=True).grade(
        tmp_path, 0, tmp_path
    )
    assert not v.passed and v.tier is None and v.score == 1.5  # half of the first tier plus the second
    assert [c.name for c in v.checks] == ["slow/a", "slow/b"] and v.metrics == {"cycles": 9}
    assert v.artifacts == ({"path": str(tmp_path / "a.elf"), "run": "r"},)  # relative to the tier's directory


def test_grader_crash_is_an_error_not_a_fail(tmp_path):
    v = Ladder([_tier(tmp_path, "broken", "raise RuntimeError('oops')")]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and "oops" in v.error


def test_grader_sees_workspace_env(tmp_path):
    body = (
        "import json, os\n"
        'ok = os.environ["MERLIN_LOOP_WORKSPACE"].endswith("snap") and os.environ["MERLIN_LOOP_ROUND"] == "4"\n'
        'print(json.dumps({"passed": ok}))\n'
    )
    v = Ladder([_tier(tmp_path, "env", body)]).grade(tmp_path / "snap", 4, tmp_path)
    assert v.passed


def test_python_placeholder_runs_the_architects_interpreter(tmp_path):
    script = tmp_path / "which.py"
    script.write_text("import json, sys; print(json.dumps({'passed': True, 'summary': sys.executable}))")
    verdict = CommandGrader(GradeTier("t", ("{python}", str(script)), tmp_path, timeout_s=10)).grade(
        tmp_path, 0, tmp_path
    )
    assert verdict.passed and verdict.summary == sys.executable


def test_python_graders_can_import_merlin_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "src")  # relative, as when launched from the repository root
    script = tmp_path / "imports.py"
    script.write_text("import json, merlin; print(json.dumps({'passed': True, 'summary': merlin.__file__}))")
    verdict = CommandGrader(GradeTier("t", ("{python}", str(script)), tmp_path, timeout_s=30)).grade(
        tmp_path, 0, tmp_path
    )
    assert verdict.passed and verdict.summary.endswith("merlin/__init__.py")
