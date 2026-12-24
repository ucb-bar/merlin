"""The operator's operation suite: how its verdict reaches an author and gates a loop grade."""

import json
import sys

import pytest
from merlin_experiments.phase1.feedback import operation_tier as T
from test_compiler_profile_execution import execution as execution  # noqa: F401
from test_inrun_execution import lean as lean  # noqa: F401


@pytest.fixture
def suite(monkeypatch, tmp_path):
    def select(body, timeout=20):
        script = tmp_path / "tier.py"
        script.write_text(body)
        tier = {"name": "operations", "argv": [sys.executable, str(script)], "cwd": str(tmp_path), "timeout_s": timeout}
        monkeypatch.setenv(T.ENV, json.dumps(tier))

    return select


def _verdict(*outcomes):
    checks = [{"name": name, "passed": passed, "detail": detail} for name, passed, detail in outcomes]
    document = {"passed": all(row["passed"] for row in checks), "score": 0.0, "summary": "", "checks": checks}
    return f"import json; print(json.dumps({document!r}))"


def test_no_selected_suite_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv(T.ENV, raising=False)
    verdict = {"all_pass": True}
    T.attach(verdict, T.grade(tmp_path, work_root=tmp_path))
    assert verdict == {"all_pass": True}


def test_a_failing_operation_blocks_clean_capsules_and_is_named(lean, suite, tmp_path):
    suite(_verdict(("add", True, ""), ("div", False, "declined")))
    verdict = {"all_pass": True}
    with lean.scope():
        T.attach(verdict, T.grade(lean.candidate, work_root=tmp_path / "w"))
    assert verdict["all_pass"] is False
    assert verdict["operations"]["n_passed"] == 1
    assert verdict["operations"]["failing"] == [{"case": "div", "detail": "declined"}]


def test_a_clean_suite_keeps_the_capsule_outcome(lean, suite, tmp_path):
    suite(_verdict(("add", True, "")))
    for outcome in (True, False, None):
        verdict = {"all_pass": outcome}
        with lean.scope():
            T.attach(verdict, T.grade(lean.candidate, work_root=tmp_path / "w"))
        assert verdict["all_pass"] is outcome
        assert verdict["operations"]["all_pass"] is True


@pytest.mark.parametrize(
    "body, timeout",
    [
        ("print('no verdict')", 20),
        ("import time; time.sleep(60)", 1),
        (_verdict(("add", True, "")) + "; raise SystemExit(3)", 20),
        (_verdict(), 20),
        (_verdict(("add", False, "")).replace("'passed': False, 'score'", "'passed': True, 'score'"), 20),
    ],
    ids=["no verdict", "timeout", "pass then crash", "pass without checks", "pass over a failed check"],
)
def test_a_suite_fault_is_never_a_pass(lean, suite, tmp_path, body, timeout):
    suite(body, timeout)
    with lean.scope():
        result = T.grade(lean.candidate, work_root=tmp_path / "w")
    assert result["all_pass"] is False
    assert result["error"]


def test_the_first_check_of_a_run_accepts_a_relative_package(lean, suite, monkeypatch, tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from merlin_experiments.phase1.feedback import compiler_profile_runtime as R

    suite(_verdict(("add", True, "")))
    seen = []

    @contextmanager
    def execution(manifest, *, context, submission, work_root):
        seen.append(submission)
        with lean.scope():
            yield

    monkeypatch.setattr(R, "selfcheck_execution", execution)
    monkeypatch.chdir(lean.candidate.parent)
    args = SimpleNamespace(out=tmp_path / "v.json", submission=lean.candidate.name, compiler_bundle_manifest=None)
    assert T.cli(args, context=None) == 0
    assert seen == [lean.candidate.resolve()]


def test_the_suite_refuses_a_grade_without_the_recorded_sandbox(suite, tmp_path):
    suite(_verdict(("add", True, "")))
    with pytest.raises(ValueError, match="recorded compiler sandbox"):
        T.run(tmp_path, work_root=tmp_path / "w")
