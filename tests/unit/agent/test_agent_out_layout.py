"""Agent runs and studies land in out/experiments/<design>/<name>/runs/<run id> and record themselves there."""

import dataclasses
import json

import pytest
from scripted import EXAMPLE, RIGHT, ScriptedRunner, report
from test_agent_study import FakeArchitect

from merlin.agent import Architect
from merlin.agent.codex import TurnStatus
from merlin.agent.config import load_config
from merlin.agent.study import load_study, plan, run_study
from merlin.common import experiment, paths


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_OUT_ROOT", str(tmp_path / "out"))
    return tmp_path / "out"


def _configs(folder):
    """The requantize example as run.json and study.json in ``folder``, with absolute paths."""
    folder.mkdir(parents=True, exist_ok=True)
    run = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    run["task"] = {**run["task"], "prompt_file": str(base / "task.md"),
                   "instructions_file": str(base / "instructions.md"),
                   "skills": [str(base / "skills" / "public-check")]}
    run["workspace_template"] = str(base / "starter")
    run["codex"]["deny_read"] = [str(base / "grader")]
    for tier in run["grader"]["tiers"]:
        tier["cwd"] = str(base / "grader")
    run.pop("run_dir", None)
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "study.json").write_text(json.dumps({"name": "s", "run": "run.json", "arms": [{"level": 1}]}))
    return folder / "run.json", folder / "study.json"


def test_a_run_goes_to_its_experiment_and_resume_finds_it(root, tmp_path):
    config_path, _ = _configs(tmp_path / "examples/designs/gemmini/experiments/compiler")
    config = load_config(config_path)
    assert config.run_dir.parent == root / "experiments/gemmini/compiler/runs" and config.run_dir.name.endswith("-run")
    assert not config.run_dir.exists() and config.workspace == config.run_dir / "workspace"
    assert load_config(config_path, latest=True).run_dir.parent == config.run_dir.parent  # nothing yet: a new one
    started = experiment.start("gemmini", "compiler", config_path, label="run")
    assert load_config(config_path, latest=True).run_dir == started


def test_a_config_elsewhere_is_misc_and_an_old_run_still_resumes(root, tmp_path):
    config_path, _ = _configs(tmp_path / "loose")
    config = load_config(config_path)
    assert config.run_dir.parent == root / f"experiments/misc/{config.name}/runs"
    legacy = root / "agent" / config.name
    legacy.mkdir(parents=True)
    assert load_config(config_path, latest=True).run_dir == legacy
    assert load_config(config_path, run_dir=tmp_path / "mine").run_dir == tmp_path / "mine"


def test_a_study_is_one_run_resumed_until_done_then_a_new_one(root, tmp_path):
    _, study_path = _configs(tmp_path / "examples/designs/gemmini/experiments/raw-matmul")
    study = load_study(study_path)
    assert study.out.parent == root / "experiments/gemmini/raw-matmul/runs" and study.out.name.endswith("-study")
    run_study(study, architect=lambda config, **kw: FakeArchitect(config, reason="quota_exhausted", **kw))
    record = json.loads((study.out / "run.json").read_text())
    assert record["status"] == "partial" and record["config"].endswith("study.json")
    manifest = json.loads((root / "experiments/gemmini/raw-matmul/experiment.json").read_text())
    assert manifest["last_run"] == study.out.name
    again = load_study(study_path)
    assert again.out == study.out and plan(again)[0][0].status == "resume"
    run_study(again, architect=FakeArchitect)
    assert json.loads((study.out / "run.json").read_text())["status"] == "done"
    assert load_study(study_path, latest=True).out == study.out  # --report reads the finished one
    fresh = load_study(study_path)
    assert fresh.out != study.out and not fresh.out.exists()
    assert paths.experiment_dir("gemmini", "raw-matmul") in fresh.out.parents


def test_an_architect_run_records_its_outcome(root, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    run_dir = paths.run_dir("misc", "requantize", "run")
    config = load_config(EXAMPLE, run_dir=run_dir)
    config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, max_rounds=1))
    runners = {"author": ScriptedRunner(config.workspace, [(RIGHT, TurnStatus.COMPLETED, report("done"))])}
    Architect(config, runners=runners, sleep=lambda s: None).run()
    record = json.loads((run_dir / "run.json").read_text())
    assert (record["status"], record["detail"], record["label"]) == ("done", "solved", "run")
    assert record["config"].endswith("requantize/run.json") and record["ended"] and record["bytes"] > 0
    assert json.loads((root / "experiments/misc/requantize/experiment.json").read_text())["last_run"] == run_dir.name
