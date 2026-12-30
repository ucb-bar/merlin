import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from tests.assertions import raises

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


@pytest.mark.parametrize("text", [
    '{"passed": true, "checks": [{"passed": "false"}]}',
    '{"passed": true, "checks": [{"passed": false}]}',
    '{"passed": true, "checks": ["ok"]}',
    '{"passed": true, "checks": null}',
    '{"passed": false, "checks": [{"name": "a"}]}',
    '{"passed": true, "score": Infinity}',
])
def test_inconsistent_or_malformed_grades_cannot_pass(text):
    with pytest.raises(ValueError):
        parse_verdict(text)


def test_broken_verifier_stops_running_gates(tmp_path):
    tree = tmp_path / "candidate"
    tree.mkdir()
    marker = tmp_path / "slow-finished"
    slow = _tier(tmp_path, "slow", f"import time; time.sleep(9); open({str(marker)!r}, 'w').close(); " + PASS)
    broken = _tier(tmp_path, "broken", _prints({"passed": False, "error": "broken verifier"}))
    for tier in (slow, broken):
        tier.tier = replace(tier.tier, gate_group="correctness")
    never = _tier(tmp_path, "later", "raise AssertionError('not reached')")
    result = Ladder([slow, broken, never], parallel_gates=2).grade(tree, 0, tmp_path)
    assert not marker.exists()
    assert result.error == "broken verifier" and not result.passed and not result.checks
    negative = _tier(tmp_path, "negative", HALF + "\nraise SystemExit(1)")
    assert negative.grade(tree, 0, tmp_path).error is None
    crashed = _tier(tmp_path, "crash", PASS + "\nraise SystemExit(2)")
    assert "exit 2" in crashed.grade(tmp_path, 1, tmp_path).error
    measured = Ladder([_tier(tmp_path, "ok", PASS)], measure=[slow, crashed], parallel_measures=2).grade(tree, 1, tmp_path)
    assert not marker.exists()
    assert not measured.passed and "measurement crash" in measured.error


def test_ladder_stops_at_first_failing_tier(tmp_path):
    never = _tier(tmp_path, "never", "raise SystemExit('should not run')")
    v = Ladder([_tier(tmp_path, "fast", PASS), _tier(tmp_path, "slow", HALF), never]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and v.error is None
    assert v.tier == "fast"
    assert v.score == 1.5  # one tier passed plus half of the next
    assert [c.name for c in v.failing()] == ["slow/b"]


def test_failed_group_grades_peers_and_suppresses_later_gates_and_measurement(tmp_path):
    first, peer = [_tier(tmp_path, name, HALF) for name in ("public", "functional")]
    for grader in (first, peer):
        grader.tier = replace(grader.tier, gate_group="coverage")
    never = _tier(tmp_path, "never", "raise SystemExit('should not run')")
    ladder = Ladder([_tier(tmp_path, "fast", PASS), first, peer, never], measure=[never])
    verdict = ladder.grade(tmp_path, 0, tmp_path)
    assert verdict.error is None and not verdict.passed and not verdict.measured
    assert verdict.tier == "fast"
    assert [c.name for c in verdict.failing()] == ["public/b", "functional/b"]


def test_parallel_measurements_use_isolated_trees_after_the_gate(tmp_path):
    tree = tmp_path / "snapshot"
    tree.mkdir()
    (tree / "input.txt").write_text("source")
    marker = tmp_path / "gate-passed"
    gate = _tier(tmp_path, "gate", f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" + PASS)
    script = """
import json
import os
import time
from pathlib import Path

tree = Path(os.environ["MERLIN_LOOP_WORKSPACE"])
directory = Path(os.environ["MERLIN_LOOP_RUN_DIR"])
peer = directory.with_name({peer!r})
assert Path({marker!r}).is_file()
assert str(peer) in os.environ["MERLIN_LOOP_DENY"].split(os.pathsep)
assert (tree / "input.txt").read_text() == "source"
(tree / "input.txt").write_text(directory.name)
(directory / "started").touch()
deadline = time.monotonic() + 5
while not (peer / "started").exists() and time.monotonic() < deadline:
    time.sleep(0.01)
assert (peer / "started").exists()
assert (tree / "input.txt").read_text() == directory.name
print(json.dumps({{"passed": True, "checks": [{{"name": "ok", "passed": True}}]}}))
"""
    measures = [_tier(tmp_path, name, script.format(peer=peer, marker=str(marker)))
                for name, peer in (("dense", "phase"), ("phase", "dense"))]
    verdict = Ladder([gate], measure=measures, parallel_measures=2).grade(tree, 3, tmp_path / "run")
    assert verdict.passed
    assert all(row["passed"] and row["wall_seconds"] > 0 for row in verdict.measured.values())
    assert (tree / "input.txt").read_text() == "source"


def test_parallel_grader_keeps_cpu_receipts_after_pruning_builds(tmp_path):
    from merlin.agent import telemetry
    from merlin.agent.nodes.steps.snapshot import prune

    tree = tmp_path / "candidate"
    tree.mkdir()
    script = """
import sys
from merlin.infra import phase_usage
phase_usage.run("simulate", [sys.executable, "-c", "print(42)"], check=True)
""" + PASS
    if not hasattr(os, "wait4") or not hasattr(subprocess.Popen, "_try_wait"):
        pytest.skip("per-child wait4 unavailable")
    gates = [_tier(tmp_path, name, script) for name in ("first", "second")]
    for gate in gates:
        gate.tier = replace(gate.tier, gate_group="checks")
    run = tmp_path / "run"
    ladder = Ladder(gates, measure=[_tier(tmp_path, name, script) for name in ("third", "fourth")],
                    parallel_gates=2, parallel_measures=2)
    assert ladder.grade(tree, 3, run).passed
    before = telemetry.phase_totals(run)
    assert before["simulate"]["count"] == 4
    prune(run / "rounds/003", run, 3)
    assert not any((run / kind / "round-003").exists() for kind in ("gates", "measure"))
    assert telemetry.phase_totals(run) == before


def test_parallel_gates_overlap_but_cannot_promote_a_partial_result(tmp_path):
    tree = tmp_path / "snapshot"
    tree.mkdir()
    start = """
import os
import time
from pathlib import Path
root = Path(os.environ["MERLIN_LOOP_RUN_DIR"])
tree = Path(os.environ["MERLIN_LOOP_WORKSPACE"])
(tree / "private").write_text(root.name)
(root / "started").touch()
peer = root.with_name({peer!r})
assert str(peer) in os.environ["MERLIN_LOOP_DENY"].split(os.pathsep)
deadline = time.monotonic() + 5
while not (peer / "started").exists() and time.monotonic() < deadline:
    time.sleep(.01)
assert (peer / "started").exists()
assert (tree / "private").read_text() == root.name
"""
    gates = [_tier(tmp_path, "one", start.format(peer="two") + HALF),
             _tier(tmp_path, "two", start.format(peer="one") + PASS)]
    for gate in gates:
        gate.tier = replace(gate.tier, gate_group="checks")
    never = _tier(tmp_path, "never", "raise RuntimeError()")
    verdict = Ladder([*gates, never], measure=[never], parallel_gates=2).grade(tree, 4, tmp_path / "run")
    assert not verdict.error and not verdict.passed and not verdict.measured
    assert [c.name for c in verdict.checks] == ["one/a", "one/b", "two/a"]
    assert not (tree / "private").exists()


def test_a_complete_ladder_runs_every_tier_and_keeps_metrics_and_artifacts(tmp_path):
    measured = _prints({"passed": True, "checks": [{"name": "c", "passed": True}], "metrics": {"cycles": 9},
                        "artifacts": [{"path": "a.elf", "run": "r"}]})
    v = Ladder([_tier(tmp_path, "slow", HALF), _tier(tmp_path, "fpga", measured)], complete=True).grade(
        tmp_path, 0, tmp_path
    )
    assert not v.passed and v.tier is None and v.score == 1.5  # half of the first tier plus the second
    assert [c.name for c in v.checks] == ["slow/a", "slow/b", "fpga/c"] and v.metrics == {"cycles": 9}
    assert v.artifacts == ({"path": str(tmp_path / "a.elf"), "run": "r"},)  # relative to the tier's directory


def test_grader_crash_is_an_error_not_a_fail(tmp_path):
    v = Ladder([_tier(tmp_path, "broken", "raise RuntimeError('oops')")]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and "oops" in v.error


def test_a_pass_with_a_check_that_did_not_pass_is_an_error(tmp_path):
    claim = {"passed": True, "checks": [{"name": "a", "passed": True}, {"name": "b", "passed": False}]}
    v = Ladder([_tier(tmp_path, "claims", _prints(claim))]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and "checks that did not pass: b" in v.error
    unmeasured = {"passed": True, "checks": [{"name": "a", "passed": True}, {"name": "b", "passed": None}]}
    v = Ladder([_tier(tmp_path, "claims", _prints(unmeasured))]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and "checks that did not pass: b" in v.error
    with raises(ValueError, contains="checks that did not pass: b"):
        parse_verdict(json.dumps(claim | {"advisory": True}))


@pytest.mark.parametrize("claim", [{}, {"checks": []}, {"gate": ["a"]}])
def test_a_pass_without_a_check_is_an_error_unless_the_tier_is_advisory(tmp_path, claim):
    claim = {"passed": True} | claim
    v = Ladder([_tier(tmp_path, "empty", _prints(claim))]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and "without a check" in v.error
    assert parse_verdict(json.dumps(claim | {"advisory": True})).passed
    advisory = _tier(tmp_path, "note", _prints(claim))
    advisory.tier = replace(advisory.tier, advisory=True)
    assert advisory.grade(tmp_path, 0, tmp_path).passed


def test_a_pass_from_a_tier_that_then_crashes_is_an_error(tmp_path):
    never = _tier(tmp_path, "never", "raise SystemExit('should not run')")
    crashed = _tier(tmp_path, "crashed", PASS + "; raise SystemExit(3)")
    v = Ladder([crashed, never]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and v.tier is None and "exit 3" in v.error


def test_a_failing_verdict_with_a_nonzero_exit_is_a_grade(tmp_path):
    v = Ladder([_tier(tmp_path, "public", HALF + "; raise SystemExit(1)")]).grade(tmp_path, 0, tmp_path)
    assert not v.passed and v.error is None and [c.name for c in v.failing()] == ["public/b"]


def test_grader_sees_workspace_env(tmp_path):
    body = (
        "import json, os\n"
        'ok = os.environ["MERLIN_LOOP_WORKSPACE"].endswith("snap") and os.environ["MERLIN_LOOP_ROUND"] == "4"\n'
        'print(json.dumps({"passed": ok, "checks": [{"name": "env", "passed": ok}]}))\n'
    )
    v = Ladder([_tier(tmp_path, "env", body)]).grade(tmp_path / "snap", 4, tmp_path)
    assert v.passed


def test_python_placeholder_runs_the_architects_interpreter(tmp_path):
    script = tmp_path / "which.py"
    script.write_text("import json, sys\nprint(json.dumps({'passed': True, 'summary': sys.executable, "
                      "'checks': [{'name': 'ok', 'passed': True}]}))")
    verdict = CommandGrader(GradeTier("t", ("{python}", str(script)), tmp_path, timeout_s=10)).grade(
        tmp_path, 0, tmp_path
    )
    assert verdict.passed and verdict.summary == sys.executable


def test_python_graders_can_import_merlin_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "src")  # relative, as when launched from the repository root
    script = tmp_path / "imports.py"
    script.write_text("import json, merlin\nprint(json.dumps({'passed': True, 'summary': merlin.__file__, "
                      "'checks': [{'name': 'ok', 'passed': True}]}))")
    verdict = CommandGrader(GradeTier("t", ("{python}", str(script)), tmp_path, timeout_s=30)).grade(
        tmp_path, 0, tmp_path
    )
    assert verdict.passed and verdict.summary.endswith("merlin/__init__.py")


def test_failed_tier_with_only_partial_positive_checks_cannot_admit_a_specialist(tmp_path):
    from merlin.agent.recovery import passed_gates

    partial = _prints({"passed": False, "checks": [{"name": "outputs", "passed": True}]})
    failed = _tier(tmp_path, "partial", partial)
    verdict = Ladder([_tier(tmp_path, "ready", PASS), failed]).grade(tmp_path, 0, tmp_path)
    assert passed_gates(verdict) == {"ready"}


def test_authoring_cannot_inherit_frozen_evaluation(tmp_path, monkeypatch):
    keys = ("MERLIN_ALLOW_FPGA", "MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION")
    for key in keys:
        monkeypatch.setenv(key, "1")
    grader = _tier(tmp_path, "development", _prints({"passed": True, "checks": [{"name": "a", "passed": True}]},
                   f"import os; assert not set({keys!r}).intersection(os.environ); "))
    assert grader.grade(tmp_path, 0, tmp_path).passed


def test_a_pass_that_exits_with_one_is_an_error(tmp_path):
    assert _tier(tmp_path, "t", PASS + "\nraise SystemExit(1)").grade(tmp_path, 0, tmp_path / "run").error
