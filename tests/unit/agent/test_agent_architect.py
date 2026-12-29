"""The architect end to end on the requantize example, with scripted subagents in place of Codex."""

import dataclasses
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.assertions import raises
from scripted import EXAMPLE, RIGHT, TRUNCATES, WRONG, ScriptedRunner, report, review

from merlin.agent import Architect, ConfigError, Experiment, RunError, StopReason, doctor, load_config
from merlin.agent.architect import bindings, hidden_paths, resolve_grant, tool_input_problems
from merlin.agent.codex import TurnStatus, Usage
from merlin.agent.codex.tools import SKILLS_DIR
from merlin.agent.config import Objective, Seed
from merlin.agent.nodes.steps.grade import Grade
from merlin.agent.nodes.tools import TOOLS
from merlin.agent.nodes.tools.broker import Broker, _run as run_tool
from merlin.agent.prices import Price
from merlin.agent.state import RoundRecord, RunState
from merlin.agent.subagents import REPORT_SCHEMA, REVIEW_SCHEMA
from merlin.common.digest import sha256_file
from merlin.oot.repository import versions
from merlin.oot.repository.prepared_kernels import fingerprint


@pytest.fixture(autouse=True)
def _no_codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


class Counting:
    """Wraps the final ladder to count how often, and on what, it grades."""

    def __init__(self, ladder):
        self.ladder, self.calls = ladder, []

    @property
    def graders(self):
        return self.ladder.graders

    def grade(self, workspace, round_index, run_dir):
        self.calls.append((workspace, round_index))
        return self.ladder.grade(workspace, round_index, run_dir)


def make(tmp_path, steps, *, reviewer=None, loop="improve", experiment=None, tool_calls=(), price=None, **budget):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    config = dataclasses.replace(config, loop=loop, experiment=experiment or config.experiment, price=price)
    if budget:
        config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, **budget))
    runners = {"author": ScriptedRunner(config.workspace, steps, tool_calls=tool_calls)}
    if reviewer is not None:
        runners["reviewer"] = ScriptedRunner(config.workspace, reviewer, thread="R")
    arch = Architect(config, runners=runners, sleep=lambda s: None)
    arch.final_grader = Counting(arch.final_grader)
    return arch, runners


def test_release_preserves_best_fully_timed_round_below_promotion_floor(tmp_path):
    arch, _ = make(tmp_path, [])
    arch.config = dataclasses.replace(arch.config, objective=Objective("timing", minimums={"timing": 0.99}))
    state = RunState("compiler")
    for i, score in enumerate((0.75, 0.95, 0.98)):
        state.rounds.append(RoundRecord(i, "completed", None,
            {"passed": True, "measured": {"timing": {"passed": False, "metrics": {
                "speedup": None, "below_floor_paired_speedup": score,
            }}}}, {"clean": i != 2}, None, None, 1.0))
    assert arch._best(state).index == 1
    assert state.best_round is None


def test_grade_checks_original_kernel_fixture_bytes_even_if_the_index_is_rewritten(tmp_path):
    folder = tmp_path / "kernels/example"
    folder.mkdir(parents=True)
    (folder.parent / "README.md").write_text("Prepared fixtures")
    files = {}
    for part in ("source", "input", "lift"):
        path = folder / part
        path.write_text(part)
        files[part] = {"path": f"example/{part}", "sha256": sha256_file(path)}
    index = folder.parent / "index.json"
    record = {"target": "demo", "kernels": {"example": {"files": files}}}
    index.write_text(json.dumps(record))
    original = fingerprint(tmp_path)
    (folder / "source").write_text("changed")
    files["source"]["sha256"] = sha256_file(folder / "source")
    index.write_text(json.dumps(record))
    assert fingerprint(tmp_path) != original
    state = RunState("compiler", kernels_sha256=original)
    context = SimpleNamespace(graded_path=tmp_path, state=state, config=SimpleNamespace(workspace=tmp_path))
    Grade().run(context)
    assert not context.verdict.passed and context.verdict.checks[0].name == "lifted-kernel-fixtures"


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
    assert "public/zero_point" in second.prompt and "| 0 | no |" in second.prompt
    rounds = arch.run_dir / "rounds"
    assert (rounds / "000" / "snapshot" / "kernel.py").read_text() == WRONG
    assert json.loads((rounds / "001" / "verdict.json").read_text())["tier"] == "public"
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["converged"] and summary["usage"]["input_tokens"] == 200
    assert summary["loop"] == "improve" and summary["grant"] == "EL1" and summary["threads"] == {"author": "T"}
    assert summary["starts_from"] == "template"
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
    with raises(RunError, contains="cca is broken"):
        make(tmp_path, [], experiment=Experiment(4))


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
    steps = [(RIGHT, TurnStatus.COMPLETED, report(), f"cat {EXAMPLE.parent / 'grader/grade.py'}")]
    result = make(tmp_path, steps)[0].run()
    assert result.reason is StopReason.AUDIT_FAILED
    assert result.state.rounds[0].verdict["passed"] is True  # the grade alone would have passed


def test_an_ordinary_path_outside_the_allow_list_is_hidden_and_not_a_breach(tmp_path, monkeypatch):
    for name in ("tools", "tmp"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("MERLIN_AGENT_ALLOW", str(tmp_path / "tools"))
    build = f"cc -c a.c -o {tmp_path}/tmp/a.o && size {tmp_path}/tmp/a.o"
    arch, _ = make(tmp_path, [(RIGHT, TurnStatus.COMPLETED, report(), build)])
    assert tmp_path / "tmp" in arch.deny
    assert arch.run().reason is StopReason.SOLVED


def test_budget_stops_before_paying_for_another_round(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 3
    result = make(tmp_path, steps, max_total_tokens=150, plateau_rounds=0)[0].run()
    assert result.reason is StopReason.TOKEN_BUDGET and len(result.state.rounds) == 2


def test_unknown_loop_and_old_tools_section_are_refused(tmp_path):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    with raises(RunError, contains="unknown loop"):
        Architect(dataclasses.replace(config, loop="nope"))
    raw = json.loads(EXAMPLE.read_text())
    raw["tools"] = {"enable": ["web_search"]}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(raw))
    with raises(ConfigError, contains="'tools' section is gone"):
        load_config(path)


def test_each_roles_instructions_are_kept_with_the_run(tmp_path):
    arch, _ = make(tmp_path, [(RIGHT, TurnStatus.COMPLETED, report("done"))], experiment=Experiment(2))
    arch.run()
    text = (arch.run_dir / "prompts" / "author.md").read_text()
    assert "# Your role: author" in text and "## design" in text and "## public-check" in text
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    assert all(t["enforced_by"] for t in grant["tools"])


def test_task_paths_fill_the_task_text(tmp_path, monkeypatch):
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
    raw["task"]["paths"]["DESIGN"] = "$MERLIN_TEST_PUBLIC_ROOT/inputs"
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="MERLIN_TEST_PUBLIC_ROOT"):
        load_config(tmp_path / "run.json")
    monkeypatch.setenv("MERLIN_TEST_PUBLIC_ROOT", str(tmp_path))
    assert load_config(tmp_path / "run.json").task == f"Read {tmp_path / 'inputs'}."
    (tmp_path / "task.md").write_text("Read $MISSING.")
    with raises(ConfigError, contains="MISSING"):
        load_config(tmp_path / "run.json")


def test_an_allow_list_hides_everything_else_on_the_machine(tmp_path, monkeypatch):
    from merlin.agent.architect import unlisted

    for name in ("usr/lib", "data/me/tools/llvm", "data/me/answers", "data/you", "scratch"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "data/me/notes.txt").touch()
    (tmp_path / "data/link").symlink_to(tmp_path / "data/me")
    hidden = {str(p.relative_to(tmp_path)) for p in unlisted([tmp_path / "data/me/tools"], tmp_path)}
    assert hidden == {"data/me/answers", "data/me/notes.txt", "data/you", "scratch"}

    config = load_config(EXAMPLE, run_dir=tmp_path / "scratch/run")
    monkeypatch.setenv("MERLIN_AGENT_ALLOW", str(tmp_path / "data/me/tools"))
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "scratch/not-made-yet"))
    paths = hidden_paths(config)
    assert {tmp_path / "data/me/answers", tmp_path / "scratch/run/rounds", tmp_path / "scratch/not-made-yet"} <= set(paths)
    readable = (tmp_path / "data/me/tools/llvm", config.workspace, Path(sys.prefix), Path("/usr"))
    assert not any(p == q or p in q.parents for p in paths for q in readable)


def test_hidden_paths_cover_records_other_runs_and_the_machine_list(tmp_path, monkeypatch):
    sibling = tmp_path / "other-run"
    (sibling / "checkpoint").mkdir(parents=True)
    (sibling / "checkpoint/state.json").write_text("{}")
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
        run / "checkpoint",
        run / "final",
        sibling.resolve(),
        future.resolve(),
        reference.resolve(),
    ):
        assert path in hidden
    assert (tmp_path / "not-a-run").resolve() not in hidden
    assert tmp_path.resolve() not in hidden  # would hide the workspace itself
    arch = Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})
    grading = arch.grader.graders[0].env["MERLIN_LOOP_DENY"].split(os.pathsep)
    assert str(run / "rounds") not in grading and str(run / "checkpoint") in grading  # the snapshot stays readable


# ---- final tiers --------------------------------------------------------------------------


def test_final_tiers_grade_once_after_the_run_stops(tmp_path):
    arch, _ = make(tmp_path, [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report())])
    result = arch.run()
    assert result.reason is StopReason.SOLVED
    # Never in a round: the round verdicts hold only public checks, and no brief names a final check.
    for r in result.state.rounds:
        assert all(c["name"].startswith("public/") for c in r.verdict["checks"])
    assert "final/" not in (arch.run_dir / "rounds" / "001" / "brief.md").read_text()
    # Once, after the stop, on the last round's snapshot.
    assert arch.final_grader.calls == [(arch.run_dir / "rounds" / "001" / "snapshot", 1)]
    final = result.state.final
    assert final["passed"] is True and final["fraction"] == 1.0 and final["seed"] == 1 and final["round"] == 1
    assert set(final["graders"]) == {"final"} and len(final["graders"]["final"]) == 64
    assert len(final["verdict"]["checks"]) == 24 and (arch.run_dir / "final" / "verdict.json").is_file()
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["final_passed"] is True and summary["final_fraction"] == 1.0 and summary["final_skipped"] is None
    assert result.final_passed is True


def test_solved_means_the_non_final_tiers_pass_whatever_the_final_grade(tmp_path):
    result = make(tmp_path, [(TRUNCATES, TurnStatus.COMPLETED, report())])[0].run()
    assert result.reason is StopReason.SOLVED and result.converged and result.exit_code == 0
    assert result.final_passed is False and 0 < result.final_fraction < 1
    assert "final/ties_to_even" in [c["name"] for c in result.state.final["verdict"]["checks"] if not c["passed"]]


def test_hidden_tiers_are_refused_and_a_config_needs_a_non_final_tier(tmp_path):
    raw = json.loads(EXAMPLE.read_text())
    tiers = raw["grader"]["tiers"]
    tiers[1] = {**tiers[1], "final": False, "hidden": True}
    for tier in tiers:
        tier["cwd"] = str(EXAMPLE.parent / "grader")
    raw["workspace_template"] = None
    raw["task"] = {"prompt": "do it"}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw))
    with raises(ConfigError, contains='"final": true'):
        load_config(path)
    raw["grader"]["tiers"] = [{**t, "hidden": False, "final": True} for t in tiers]
    path.write_text(json.dumps(raw))
    with raises(ConfigError, contains="not final"):
        load_config(path)


def test_resume_does_not_grade_the_final_tiers_again(tmp_path):
    arch, _ = make(tmp_path, [(WRONG, TurnStatus.COMPLETED, report()), (None, TurnStatus.DID_NOT_RUN, None)])
    assert arch.run().reason is StopReason.AGENT_DID_NOT_RUN
    assert [i for _, i in arch.final_grader.calls] == [0]
    again, _ = make(tmp_path, [], max_rounds=1)  # nothing new is graded before the run stops again
    result = again.run(resume=True)
    assert result.reason is StopReason.MAX_ROUNDS and again.final_grader.calls == []
    assert result.state.final["round"] == 0 and result.final_passed is False


def test_final_grading_is_skipped_when_no_round_was_graded(tmp_path):
    arch, _ = make(tmp_path, [(None, TurnStatus.DID_NOT_RUN, None)])
    result = arch.run()
    assert arch.final_grader.calls == [] and result.state.final["skipped"] == "no round was graded"
    assert json.loads((arch.run_dir / "summary.json").read_text())["final_skipped"] == "no round was graded"


def test_final_tiers_get_the_seed_and_their_artifacts_are_kept(tmp_path):
    grader = tmp_path / "held-out"
    grader.mkdir()
    (grader / "grade.py").write_text(
        "import hashlib, json, os, pathlib\n"
        "pathlib.Path('result.bin').write_bytes(b'cycles 42')\n"
        "env = {k: os.environ.get(k) for k in ('MERLIN_EVAL_SEED', 'MERLIN_FINAL', 'MERLIN_LOOP_DENY')}\n"
        "ok = env['MERLIN_EVAL_SEED'] == '7' and env['MERLIN_FINAL'] == '1' and bool(env['MERLIN_LOOP_DENY'])\n"
        "art = {'path': 'result.bin', 'sha256': hashlib.sha256(b'cycles 42').hexdigest(), 'run': 'fpga-run-elf x'}\n"
        "print(json.dumps({'passed': ok, 'checks': [{'name': 'env', 'passed': ok, 'detail': str(env)}],\n"
        "                  'metrics': {'cycles': 42}, 'artifacts': [art]}))\n"
    )
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    held_out = dataclasses.replace(config.tiers[1], argv=(sys.executable, "grade.py"), cwd=grader)
    config = dataclasses.replace(config, tiers=(config.tiers[0], held_out), eval_seed=7)
    arch = Architect(
        config, runners={"author": ScriptedRunner(config.workspace, [(RIGHT, TurnStatus.COMPLETED, report())])}
    )
    final = arch.run().state.final
    assert final["passed"], final["verdict"]
    assert final["verdict"]["metrics"] == {"cycles": 42} and final["seed"] == 7
    [artifact] = final["artifacts"]
    assert artifact["path"] == "final/artifacts/result.bin" and artifact["run"] == "fpga-run-elf x"
    assert (arch.run_dir / artifact["path"]).read_bytes() == b"cycles 42"
    assert artifact["sha256"] == hashlib.sha256(b"cycles 42").hexdigest()


def test_the_final_command_grades_a_stopped_run_again(tmp_path, capsys):
    from merlin.agent import cli

    arch, _ = make(tmp_path, [(TRUNCATES, TurnStatus.COMPLETED, report())])
    arch.run()
    state = RunState.load(arch.run_dir)
    state.final = None
    state.save(arch.run_dir)
    assert cli.main(["final", str(EXAMPLE), "--run-dir", str(arch.run_dir)]) == 1  # graded, and failed
    assert RunState.load(arch.run_dir).final["passed"] is False
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["final_passed"] is False and summary["stop_reason"] == "solved"
    state.stop_reason = None
    state.save(arch.run_dir)
    assert cli.main(["final", str(EXAMPLE), "--run-dir", str(arch.run_dir)]) == 2  # refuses a run that has not stopped
    assert "has not stopped" in capsys.readouterr().err


# ---- budgets, records and feedback --------------------------------------------------------


def test_the_spend_cap_stops_before_paying_for_another_round(tmp_path):
    # Each scripted turn is 60 fresh input tokens: 0.6 USD at 10,000 USD per million.
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 3
    arch, _ = make(tmp_path, steps, price=Price(10_000, 0, 0), max_cost_usd=1.0, plateau_rounds=0)
    result = arch.run()
    assert result.reason is StopReason.COST_BUDGET and len(result.state.rounds) == 2 and result.exit_code == 1
    assert json.loads((arch.run_dir / "summary.json").read_text())["cost_usd"] == 1.2
    raw = json.loads(EXAMPLE.read_text())
    raw["budget"]["max_cost_usd"] = 5
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(EXAMPLE.parent / "grader")
    raw.update(workspace_template=None, task={"prompt": "do it"})
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="needs a price"):
        load_config(tmp_path / "run.json")


@pytest.fixture
def functional(tmp_path, monkeypatch):
    """The functional experiment with a small derived suite, a held-out bundle and a seeded draw."""
    support = tmp_path / "support"
    for name in ("support/programs/bundle.json", "support/tests/case-000/program.mlir", "held-out/bundle.json",
                 "draw/programs/bundle.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name.removeprefix("support/"))
    (support / "support.json").write_text("{}")
    (tmp_path / "draw/support.json").write_text('{"seed": 90210}')
    monkeypatch.setenv("MERLIN_OPERATOR_PROGRAMS", str(support / "programs"))
    monkeypatch.setenv("MERLIN_FRESH_OPERATOR_PROGRAMS", str(tmp_path / "draw/programs"))
    experiment = Path(__file__).resolve().parents[3] / "examples/experiments/gemmini/functional"
    return load_config(experiment / "run.json", run_dir=tmp_path / "run"), support


def test_a_suite_made_from_a_held_out_model_is_refused(tmp_path, functional):
    config, support = functional
    held_out = tmp_path / "held-out"
    config = dataclasses.replace(config, private_inputs=(*config.private_inputs, held_out))
    seen = {hashlib.sha256((held_out / "bundle.json").read_bytes()).hexdigest(): "model"}
    (support / "support.json").write_text(json.dumps({"observations": {"bundles": seen}}))
    with raises(RunError, contains="which the author may not read"):
        Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})


def test_the_functional_experiment_starts_with_the_derived_operator_tests(tmp_path, functional):
    config, _ = functional
    arch = Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})
    arch._init_workspace(RunState("functional"))
    started = config.workspace / "tests/capsules/operators"
    assert (started / "tests/case-000/program.mlir").read_text() == "tests/case-000/program.mlir"
    assert not (started / "programs").exists()
    assert (tmp_path / "draw").resolve() in arch.deny


@pytest.mark.parametrize("runner", ["exec", "claude"])
def test_the_author_is_not_given_the_run_directory(tmp_path, functional, runner):
    config, _ = functional
    config = dataclasses.replace(config, codex=dataclasses.replace(config.codex, runner=runner, cli_version=None))
    config.run_dir.mkdir()
    author = Architect(config)._sessions(RunState("functional"))["author"].runner.settings
    run = config.run_dir.resolve()
    assert author.read == tuple(config.inputs.values())
    assert not any(path.resolve() == run or path.resolve() in run.parents for path in author.read)
    assert run / "rounds" in author.deny_read and author.temp == config.run_dir / "scratch"


def test_a_seeded_run_gets_its_own_operator_tests_and_not_those_of_the_seed(tmp_path, functional):
    config, _ = functional
    old = tmp_path / "old"
    (old / "tests/capsules/operators/tests/case-009").mkdir(parents=True)
    (old / "tests/capsules/operators/tests/case-009/program.mlir").write_text("old")
    versions.init(tmp_path / "seed/oot.git")
    versions.commit(tmp_path / "seed/oot.git", old, "old")
    config = dataclasses.replace(config, seed=Seed(tmp_path / "seed"))
    Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})._init_workspace(RunState("functional"))
    assert [case.name for case in (config.workspace / "tests/capsules/operators/tests").iterdir()] == ["case-000"]


@pytest.mark.parametrize("mistake", ["unset", "empty", "a seeded public suite", "no seed", "absent"])
def test_a_run_without_a_seeded_draw_is_refused(tmp_path, functional, monkeypatch, mistake):
    config, support = functional
    draw = tmp_path / "draw"
    if mistake in ("unset", "empty"):
        monkeypatch.delenv(config.operator_draw_env)
        if mistake == "empty":
            monkeypatch.setenv(config.operator_draw_env, "")
    elif mistake == "a seeded public suite":
        (support / "support.json").write_text('{"seed": 90210}')
        shutil.copytree(support, draw, dirs_exist_ok=True)
    elif mistake == "no seed":
        (draw / "support.json").write_text('{"seed": null}')
    else:
        shutil.rmtree(draw)
    config = load_config(config.source, run_dir=config.run_dir)
    (problem,) = tool_input_problems(config, resolve_grant(config))
    assert problem.startswith(f"${config.operator_draw_env}: ") and "90210" not in problem
    with raises(RunError, contains=problem):
        Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})


def test_the_doctor_refuses_a_host_without_the_simulators_of_the_tiers(tmp_path, functional, monkeypatch):
    config, _ = functional
    monkeypatch.setenv("MERLIN_EXT_CHIPYARD", str(tmp_path / "missing"))
    failed = {check.name for check in doctor._config_checks(config, [], 1) if check.status == "fail"}
    assert {"functional engine", "cycle-accurate engine"} <= failed


@pytest.fixture
def operator_check(tmp_path, functional, monkeypatch):
    """The author's operator check in a run whose ``b`` and ``c`` fail; ``graded`` lists what reached the grader."""
    config, support = functional
    bundle = support / "programs"
    for directory, names in ((bundle, "abc"), (tmp_path / "draw/programs", "xyz")):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "bundle.json").write_text(json.dumps({"programs": [{"name": name, "slow": name == "b"} for name in names]}))
    arch = Architect(config, runners={"author": ScriptedRunner(config.workspace, [])})
    arch.run_dir.mkdir()
    server, = arch._sessions(RunState("functional"))["author"].toolset.mcp
    config.workspace.mkdir()
    broker = Broker([TOOLS["oot"]], config.workspace, arch.deny, None, arch.bindings, scratch=tmp_path / "scratch")
    graded, wrong = [], {"b": "2 wrong elements", "c": "9.00 bytes of data (limit 0.5)"}

    def qualify_phase(repo, bundle, *, program=None, out=None, **options):
        names = [p["name"] for p in json.loads((bundle / "bundle.json").read_text())["programs"]]
        names = [name for name in names if program is None or name in program]
        graded.append((repo, bundle, names, options))
        checks = [{"name": name, "passed": name not in wrong, "detail": wrong.get(name, "")} for name in names]
        cycles = {name: 100 * i for i, name in enumerate(names)}
        return {"passed": all(c["passed"] for c in checks), "summary": "", "checks": checks,
                "metrics": {"cycles_by_program": cycles}}

    monkeypatch.setattr("merlin.oot.grading.phase.qualify_phase", qualify_phase)

    def check(cases):
        argv = ["operators", str(config.workspace), "--cases", cases, "--gate", str(arch.bindings["oot"]["gate"])]
        code, text = run_tool(TOOLS["oot"], argv)
        return code, json.loads(text) if text.startswith("{") else text

    return SimpleNamespace(arch=arch, server=server, broker=broker, check=check, graded=graded, wrong=wrong,
                           bundle=bundle)


def test_the_authors_operator_check_is_the_operator_gate(operator_check, capsys):
    from merlin.oot.cli import main

    code, reply = operator_check.check("all")
    assert code == 1 and reply["failing"] == operator_check.wrong
    assert list(reply["most_cycles"].items()) == [("c", 200), ("a", 0)]
    (tier,) = [t for t in operator_check.arch.config.tiers if t.name == "operators"]
    assert main([*tier.argv[3:], str(operator_check.arch.config.workspace)]) == 0
    assert operator_check.graded[0] == operator_check.graded[1]
    assert operator_check.graded[0][3]["limit_host_work"] and operator_check.graded[0][3]["exact_float"]


def test_the_operator_check_confines_the_compiler_whatever_the_gate_says(operator_check):
    gate = operator_check.arch.bindings["oot"]["gate"]
    gate.write_text(json.dumps([word for word in json.loads(gate.read_text()) if word != "--sandbox"]))
    operator_check.check("a")
    assert operator_check.graded[0][3]["sandbox"]


def test_the_operator_check_repeats_what_failed(operator_check):
    assert "no case failed" in operator_check.check("failed")[1]
    operator_check.check("all")
    del operator_check.wrong["b"]
    assert operator_check.check("a,b")[0] == 0
    code, reply = operator_check.check("failed")
    assert code == 1 and list(reply["failing"]) == ["c"]
    assert [names for *_, names, _ in operator_check.graded] == [["a", "b", "c"], ["a", "b"], ["c"]]


def test_the_operator_check_cannot_reach_the_fresh_draw(tmp_path, operator_check):
    draw = tmp_path / "draw/programs"
    assert draw.parent in operator_check.arch.deny
    assert str(draw) not in operator_check.arch.bindings["oot"]["gate"].read_text()
    assert not any(str(draw) in value for value in operator_check.server.env.values())
    for name in ("x", str(draw), f"a,{draw / 'x'}"):
        code, text = operator_check.check(name)
        assert code == 2 and "no operator program" in text
    for argument in ({"gate": str(draw)}, {"bundle": str(draw)}, {"repo": str(draw)}):
        text, error = operator_check.broker.call("oot_operators", {"cases": "all", **argument})
        assert error and text.startswith("refused")
    assert not operator_check.graded
    config = operator_check.arch.config
    final_first = dataclasses.replace(config, tiers=config.tiers[::-1])
    assert final_first.operator_gate == config.operator_gate
    only_final = dataclasses.replace(config, tiers=tuple(t for t in config.tiers if t.final))
    assert only_final.operator_gate is None


def test_the_operator_check_is_served_as_a_job_when_the_run_has_the_programs(operator_check):
    assert "oot_operators" in operator_check.server.tools
    broker = operator_check.broker
    tools = {t["name"]: t for t in broker.handle({"id": 1, "method": "tools/list"})["result"]["tools"]}
    assert set(tools["oot_operators"]["inputSchema"]["properties"]) == {"repo", "cases"}
    broker.jobs.command = lambda tool, argv: [sys.executable, "-c", "print('graded')"]
    try:
        text, error = broker.call("oot_operators", {"cases": "a"})
        assert not error and json.loads(text)["state"] in ("queued", "running")
        assert "graded" in broker.call("oot_result", {"job": json.loads(text)["job"], "wait_s": 20})[0]
    finally:
        broker.close()
    config = dataclasses.replace(operator_check.arch.config, operator_programs=None)
    assert "gate" not in bindings(config, operator_check.arch.grant).get("oot", {})


def test_an_operator_notice_is_delivered_once_and_kept_with_its_round(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 2 + [(RIGHT, TurnStatus.COMPLETED, report())]
    arch, runners = make(tmp_path, steps)
    arch.run_dir.mkdir(parents=True)
    (arch.run_dir / "notice.md").write_text("The grader now runs on Python 3.12.\n")
    arch.run()
    prompts = [r.prompt for r in runners["author"].requests]
    assert "## Note from the operator" in prompts[0] and "Python 3.12" in prompts[0]
    assert not any("Python 3.12" in p for p in prompts[1:])
    assert not (arch.run_dir / "notice.md").exists()
    assert "Python 3.12" in (arch.run_dir / "rounds" / "000" / "notice.md").read_text()
    assert "Python 3.12" in (arch.run_dir / "rounds" / "000" / "brief.md").read_text()


def test_the_summary_names_checks_never_passed_and_splits_agent_and_grading_time(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 2
    arch, _ = make(tmp_path, steps, max_rounds=2, plateau_rounds=0, tool_calls=[{"shell": 3}])
    result = arch.run()
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["never_passed"] == ["public/zero_point"]  # basic and saturate_high passed
    assert summary["agent_s"] == 2.0 and summary["grade_s"] > 0 and summary["cost_usd"] is None
    assert all(r.grade_s and r.grade_s > 0 for r in result.state.rounds)
    assert [r.tool_calls for r in result.state.rounds] == [{"shell": 3}, {}]


def test_the_unused_tools_treatment_lists_granted_tools_not_called(tmp_path):
    steps = [(WRONG, TurnStatus.COMPLETED, report()), (RIGHT, TurnStatus.COMPLETED, report())]
    treated = Experiment(2, feedback=("unused-tools",))
    arch, runners = make(tmp_path / "a", steps, experiment=treated, tool_calls=[{"merlin.design_inspect": 2}])
    assert arch.run().grant.id == "EL2~unused-tools"
    prompt = runners["author"].requests[1].prompt
    assert "Granted Merlin tools you did not call last round: `frontend`, `oot`." in prompt
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    assert grant["feedback"] == ["unused-tools"] and grant["id"] == "EL2~unused-tools"
    control, runners = make(tmp_path / "b", steps, experiment=Experiment(2), tool_calls=[{"merlin.design_inspect": 2}])
    assert control.run().grant.id == "EL2"
    assert "did not call" not in runners["author"].requests[1].prompt
    raw = json.loads(EXAMPLE.read_text())
    raw["experiment"]["feedback"] = ["hints"]
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(EXAMPLE.parent / "grader")
    raw.update(workspace_template=None, task={"prompt": "do it"})
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="unknown experiment.feedback"):
        load_config(tmp_path / "run.json")
    raw["experiment"]["feedback"] = ["library"]  # this run's author cannot read the library
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="feedback diagnosis and library need oot.design_input"):
        load_config(tmp_path / "run.json")


def test_cli_install_beside_checkout_keeps_other_task_inputs_hidden(tmp_path, monkeypatch):
    from merlin.agent import architect

    task = tmp_path / "tasks" / "development"
    root = task / "checkout"
    install = task / "tools" / "cli"
    for path in (tmp_path / "repos", root, install, install.parent / "archives", task / "other"):
        path.mkdir(parents=True)
    binary = install / "codex"
    binary.touch()
    monkeypatch.setattr(architect, "repo_root", lambda: root)
    monkeypatch.setattr(architect.shutil, "which", lambda name: str(binary))
    config = dataclasses.replace(load_config(EXAMPLE, run_dir=root / "run"),
                                 compiler_profile="dispatch", native_target="test")
    hidden = architect.hidden_paths(config)
    assert all(path not in binary.parents for path in hidden)
    assert install.parent / "archives" in hidden
    assert task / "other" in hidden
    assert install in architect.hidden_paths(config, [install])
