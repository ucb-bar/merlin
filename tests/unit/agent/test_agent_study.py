"""Studies: arms differ only in their grant; reruns skip finished runs and resume interrupted ones."""

import json

import pytest
from scripted import EXAMPLE

from merlin.agent import ConfigError, RunError
from merlin.agent.state import RunState
from merlin.agent.study import load_study, plan, run_study


def _study(tmp_path, arms, **extra):
    run = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    run["task"] = {
        **run["task"],
        "prompt_file": str(base / "task.md"),
        "instructions_file": str(base / "instructions.md"),
    }
    run["task"]["skills"] = [str(base / "skills" / "public-check")]
    run["workspace_template"] = str(base / "starter")
    run["codex"]["deny_read"] = [str(base / "grader")]
    run["codex"]["model"] = "pinned-model"
    for tier in run["grader"]["tiers"]:
        tier["cwd"] = str(base / "grader")
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "study.json").write_text(json.dumps({"name": "s", "run": "run.json", "arms": arms, **extra}))
    return load_study(tmp_path / "study.json", out=tmp_path / "out")


class FakeArchitect:
    """Records which runs were started and finishes each with the given stop reason."""

    calls = []
    denied = []

    def __init__(self, config, reason="solved", extra_deny=()):
        self.config, self.reason, self.extra_deny = config, reason, list(extra_deny)
        FakeArchitect.denied.append(self.extra_deny)

    def run(self, resume=False):
        FakeArchitect.calls.append((self.config.experiment, resume))
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        RunState("s", stop_reason=self.reason).save(run_dir)
        usage = {"input_tokens": 100, "output_tokens": 10}
        summary = {"converged": self.reason == "solved", "rounds": 1, "usage": usage, "active_wall_s": 2.0,
                   "usage_complete": True, "stop_reason": self.reason}  # fmt: skip
        (run_dir / "summary.json").write_text(json.dumps(summary))


def test_plan_lists_every_run_by_grant_and_repeat(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], repeats=2)
    runs, problems = plan(study)
    assert [(r.grant, r.repeat) for r in runs] == [
        ("EL1", 0),
        ("EL1", 1),
        ("EL1-public-check", 0),
        ("EL1-public-check", 1),
    ]
    assert all(r.status == "new" for r in runs) and runs[1].run_dir == tmp_path / "out" / "EL1" / "rep-1"
    assert problems == []


def test_plan_reports_what_makes_a_study_invalid(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "with": []}, {"level": 2, "with": ["nope"]}])
    _, problems = plan(study)
    assert any("grant the same tools (EL1)" in p for p in problems)
    assert any("unknown tool 'nope'" in p for p in problems)
    with pytest.raises(RunError, match="unknown tool"):
        run_study(study, architect=FakeArchitect)


def test_unpinned_model_is_a_warning(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    run = json.loads(study.run_config.read_text())
    run["codex"].pop("model")
    study.run_config.write_text(json.dumps(run))
    assert any("model is not pinned" in p for p in plan(study)[1])


def test_run_study_skips_finished_runs_and_writes_results(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}])
    FakeArchitect.calls = []
    rows = run_study(study, architect=FakeArchitect)
    assert [c[0].drop for c in FakeArchitect.calls] == [(), ("public-check",)]
    assert rows[0] == {"grant": "EL1", "planned": 1, "finished": 1, "solved": 1, "mean_rounds": 1.0,
                       "mean_tokens": 110.0, "mean_active_wall_s": 2.0, "usage_complete": True,
                       "stop_reasons": {"solved": 1}}  # fmt: skip
    assert "| EL1-public-check | 1/1 | 1 |" in (study.out / "results.md").read_text()
    FakeArchitect.calls = []
    run_study(study, architect=FakeArchitect)
    assert FakeArchitect.calls == []  # everything was done


def test_interrupted_runs_are_resumed(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    run_study(study, architect=lambda config, **kw: FakeArchitect(config, reason="quota_exhausted", **kw))
    assert plan(study)[0][0].status == "resume"
    FakeArchitect.calls = []
    run_study(study, architect=FakeArchitect)
    assert FakeArchitect.calls[0][1] is True


def test_a_study_needs_arms(tmp_path):
    (tmp_path / "study.json").write_text(json.dumps({"name": "empty", "arms": []}))
    with pytest.raises(ConfigError, match="at least one arm"):
        load_study(tmp_path / "study.json")


def test_every_arm_is_hidden_from_every_other(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], repeats=2)
    FakeArchitect.calls, FakeArchitect.denied = [], []
    run_study(study, architect=FakeArchitect)
    runs = [r.run_dir for r in plan(study)[0]]
    for own, denied in zip(runs, FakeArchitect.denied, strict=True):
        assert own not in denied and set(denied) == set(runs) - {own}
