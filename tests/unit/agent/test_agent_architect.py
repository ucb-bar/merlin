"""The architect end to end on the requantize example, with scripted subagents in place of Codex."""

import dataclasses
import json
import os

import pytest
from scripted import EXAMPLE, RIGHT, WRONG, ScriptedRunner, report, review

from merlin.agent import Architect, ConfigError, Experiment, RunError, StopReason, load_config
from merlin.agent.codex import TurnStatus, Usage
from merlin.agent.codex.tools import SKILLS_DIR
from merlin.agent.subagents import REPORT_SCHEMA, REVIEW_SCHEMA


@pytest.fixture(autouse=True)
def _no_codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


def make(tmp_path, steps, *, reviewer=None, loop="improve", experiment=None, **budget):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    config = dataclasses.replace(config, loop=loop, experiment=experiment or config.experiment)
    if budget:
        config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, **budget))
    runners = {"author": ScriptedRunner(config.workspace, steps)}
    if reviewer is not None:
        runners["reviewer"] = ScriptedRunner(config.workspace, reviewer, thread="R")
    return Architect(config, runners=runners, sleep=lambda s: None), runners


def test_solves_after_feedback_and_continues_the_thread(tmp_path):
    arch, runners = make(
        tmp_path, [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report("done"))]
    )
    result = arch.run()
    assert result.reason is StopReason.SOLVED and result.exit_code == 0 and result.grant.id == "EL1"
    first, second = runners["author"].requests
    assert first.thread_id is None and "# Task" in first.prompt and first.output_schema == REPORT_SCHEMA
    # The continued thread already holds the task; round 1 sends only the feedback.
    assert second.thread_id == "T" and "# Task" not in second.prompt
    assert first.thread_usage is None and second.thread_usage == Usage(100, 40, 10, 0)
    assert "hidden/ties_to_even" in second.prompt and "| 0 | no |" in second.prompt
    rounds = arch.run_dir / "rounds"
    assert (rounds / "000" / "snapshot" / "kernel.py").read_text() == WRONG
    assert json.loads((rounds / "001" / "verdict.json").read_text())["tier"] == "hidden"
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["converged"] and summary["usage"]["input_tokens"] == 200
    assert summary["loop"] == "improve" and summary["grant"] == "EL1" and summary["threads"] == {"author": "T"}
    assert runners["author"].closed


def test_records_the_grant_and_installs_task_skills(tmp_path):
    arch, _ = make(tmp_path, [(RIGHT, TurnStatus.COMPLETED, report("done"))])
    arch.run()
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    assert grant["id"] == "EL1" and [t["name"] for t in grant["tools"]] == ["public-check"]
    assert (arch.config.workspace / SKILLS_DIR / "public-check" / "check.py").is_file()


def test_dropping_a_task_skill_is_an_ablation(tmp_path):
    arch, _ = make(
        tmp_path, [(RIGHT, TurnStatus.COMPLETED, report("done"))], experiment=Experiment(1, drop=("public-check",))
    )
    assert arch.run().grant.id == "EL1-public-check"
    assert not (arch.config.workspace / SKILLS_DIR).exists()


def test_merlin_source_is_hidden_from_every_session(tmp_path):
    arch, _ = make(tmp_path, [], experiment=Experiment(3))
    assert any(p.name == "merlin" and (p / "agent").is_dir() for p in arch.deny)


def test_a_tool_that_cannot_be_served_refuses_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("merlin.agent.architect.unavailable", lambda t: "cca is broken" if t.name == "cca" else None)
    with pytest.raises(RunError, match="cca is broken"):
        make(tmp_path, [], experiment=Experiment(3))


def test_review_loop_feeds_findings_into_the_next_brief(tmp_path):
    arch, runners = make(
        tmp_path,
        [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report())],
        reviewer=[(None, TurnStatus.COMPLETED, review("revise", "ties round away from zero"))] * 2,
        loop="review",
    )
    result = arch.run()
    assert result.reason is StopReason.SOLVED
    author, reviewer = runners["author"].requests, runners["reviewer"].requests
    assert "ties round away from zero" in author[1].prompt
    assert reviewer[0].output_schema == REVIEW_SCHEMA and "# Task under review" in reviewer[0].prompt
    assert result.state.rounds[0].notes["reviewer"]["verdict"] == "revise"
    assert result.state.sessions["reviewer"]["thread_id"] == "R"


def test_a_failed_review_does_not_stop_the_run(tmp_path):
    arch, _ = make(
        tmp_path,
        [(RIGHT, TurnStatus.COMPLETED, report())],
        reviewer=[(None, TurnStatus.DID_NOT_RUN, None)],
        loop="review",
    )
    result = arch.run()
    assert result.reason is StopReason.SOLVED
    assert "did not complete" in result.state.rounds[0].notes["reviewer"]["error"]


def test_fresh_thread_mode_repeats_the_task(tmp_path):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    config = dataclasses.replace(config, codex=dataclasses.replace(config.codex, thread="fresh"))
    runner = ScriptedRunner(
        config.workspace, [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report())]
    )
    Architect(config, runners={"author": runner}).run()
    assert all(r.thread_id is None and "# Task" in r.prompt for r in runner.requests)


def test_plateau_stops_a_stuck_agent(tmp_path):
    result = make(tmp_path, [(WRONG, TurnStatus.COMPLETED, report())] * 3, max_rounds=5, plateau_rounds=2)[0].run()
    assert result.reason is StopReason.PLATEAU and len(result.state.rounds) == 3


def test_early_surrender_is_declined_until_min_rounds(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report("done"))] * 2
    result = make(tmp_path, steps, min_rounds=2, plateau_rounds=0)[0].run()
    assert result.reason is StopReason.AGENT_STOPPED and len(result.state.rounds) == 2


def test_rate_limit_retries_the_same_round(tmp_path):
    arch, _ = make(tmp_path, [(None, TurnStatus.RATE_LIMITED, None), (RIGHT, TurnStatus.COMPLETED, report())])
    result = arch.run()
    assert result.reason is StopReason.SOLVED and [r.index for r in result.state.rounds] == [0]
    assert result.state.usage_complete is False  # the rejected attempt reported no usage
    assert sorted(p.name for p in (arch.run_dir / "rounds" / "000" / "author").iterdir()) == ["attempt-0", "attempt-1"]


def test_did_not_run_stops_and_resume_continues(tmp_path):
    arch, runners = make(tmp_path, [(WRONG, TurnStatus.COMPLETED, report()), (None, TurnStatus.DID_NOT_RUN, None)])
    first = arch.run()
    assert first.reason is StopReason.AGENT_DID_NOT_RUN and first.exit_code == 3
    with pytest.raises(RunError):
        arch.run()  # refuses to overwrite an existing run
    runners["author"].steps = [(RIGHT, TurnStatus.COMPLETED, report())]
    resumed = arch.run(resume=True)
    assert resumed.reason is StopReason.SOLVED and [r.index for r in resumed.state.rounds] == [0, 1]
    assert runners["author"].requests[-1].thread_id == "T"


def test_changing_the_experiment_restarts_the_thread(tmp_path):
    arch, _ = make(tmp_path, [(WRONG, TurnStatus.COMPLETED, report()), (None, TurnStatus.QUOTA_EXHAUSTED, None)])
    arch.run()
    changed, runners = make(
        tmp_path, [(RIGHT, TurnStatus.COMPLETED, report())], experiment=Experiment(1, add=("web_search",))
    )
    result = changed.run(resume=True)
    # The tool list is part of the cached prefix, so the resumed run starts a new thread with the task.
    assert runners["author"].requests[0].thread_id is None and "# Task" in runners["author"].requests[0].prompt
    assert result.state.grant == "EL1+web_search"


def test_reading_the_grader_fails_the_audit(tmp_path):
    steps = [(RIGHT, TurnStatus.COMPLETED, report(), "cat ../../examples/agent/requantize/grader/grade.py")]
    result = make(tmp_path, steps)[0].run()
    assert result.reason is StopReason.AUDIT_FAILED
    assert result.state.rounds[0].verdict["passed"] is True  # the grade alone would have passed


def test_budget_stops_before_paying_for_another_round(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 3
    result = make(tmp_path, steps, max_total_tokens=150, plateau_rounds=0)[0].run()
    assert result.reason is StopReason.TOKEN_BUDGET and len(result.state.rounds) == 2


def test_unknown_loop_and_old_tools_section_are_refused(tmp_path):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    with pytest.raises(RunError, match="unknown loop"):
        Architect(dataclasses.replace(config, loop="nope"))
    raw = json.loads(EXAMPLE.read_text())
    raw["tools"] = {"enable": ["web_search"]}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="'tools' section is gone"):
        load_config(path)


def test_each_roles_instructions_are_kept_with_the_run(tmp_path):
    arch, _ = make(tmp_path, [(RIGHT, TurnStatus.COMPLETED, report("done"))], experiment=Experiment(2))
    arch.run()
    text = (arch.run_dir / "prompts" / "author.md").read_text()
    assert "# Your role: author" in text and "## design" in text and "## public-check" in text
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    assert all(t["enforced_by"] for t in grant["tools"])


def test_task_paths_fill_the_task_text(tmp_path):
    (tmp_path / "inputs").mkdir()
    (tmp_path / "task.md").write_text("Read $DESIGN.")
    raw = json.loads(EXAMPLE.read_text())
    raw["task"] = {"prompt_file": "task.md", "paths": {"DESIGN": "inputs"}}
    raw["workspace_template"] = None
    raw["codex"]["deny_read"] = [str(EXAMPLE.parent / "grader")]
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(EXAMPLE.parent / "grader")
    (tmp_path / "run.json").write_text(json.dumps(raw))
    assert load_config(tmp_path / "run.json").task == f"Read {tmp_path / 'inputs'}."
    (tmp_path / "task.md").write_text("Read $MISSING.")
    with pytest.raises(ConfigError, match="MISSING"):
        load_config(tmp_path / "run.json")


def test_hidden_paths_cover_records_other_runs_and_the_machine_list(tmp_path, monkeypatch):
    from merlin.agent.architect import hidden_paths

    sibling = tmp_path / "other-run"
    sibling.mkdir()
    (sibling / "state.json").write_text("{}")
    (tmp_path / "not-a-run").mkdir()
    reference = tmp_path / "reference-compiler"
    monkeypatch.setenv("MERLIN_AGENT_DENY", f"{reference}{os.pathsep}{tmp_path}")  # tmp_path holds the workspace
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    future = tmp_path / "study" / "EL3" / "rep-0"
    hidden = hidden_paths(config, [future])
    run = (tmp_path / "run").resolve()
    for path in (
        run / "rounds",
        run / "oot.git",
        run / "state.json",
        sibling.resolve(),
        future.resolve(),
        reference.resolve(),
    ):
        assert path in hidden
    assert (tmp_path / "not-a-run").resolve() not in hidden
    assert tmp_path.resolve() not in hidden  # would hide the workspace itself
    arch = Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})
    grading = arch.grader.graders[0].env["MERLIN_LOOP_DENY"].split(os.pathsep)
    assert str(run / "rounds") not in grading and str(run / "state.json") in grading  # the snapshot stays readable
