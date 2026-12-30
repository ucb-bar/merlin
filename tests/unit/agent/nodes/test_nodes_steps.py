"""Steps and loops: what the brief carries, and loops are validated when defined."""

from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.agent.codex import TurnStatus
from merlin.agent.codex.events import Usage
from merlin.agent.config import Budget
from merlin.agent.loops import LOOPS, Loop
from merlin.agent.nodes.steps import brief
from merlin.agent.nodes.steps.brief import build, take_notice, unused_tools
from merlin.agent.nodes.steps.decide import Decide, StopReason
from merlin.agent.nodes.steps.grade import Check, Grade, Verdict
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.turn import Turn, run_turn
from merlin.agent.state import RoundRecord, RunState


def _record(index, *, notes=None):
    verdict = Verdict(False, (Check("public/ties", False, "wrong"),), 0.0, None, "1 failing")
    return RoundRecord(index, "completed", "T", verdict.to_dict(), {"clean": True}, None, None, 1.0, notes=notes or {})


def test_brief_includes_reviewer_findings():
    state = RunState("x", rounds=[_record(0, notes={"reviewer": {"verdict": "revise", "findings": ["check ties"]}})])
    text = build(state)
    assert "## Reviewer findings" in text and "- check ties" in text and "public/ties" in text


def test_round_brief_reports_live_stage_deadline_and_agent_cap(monkeypatch):
    config = SimpleNamespace(early_tuning=True, authoring_deadline=112, budget=Budget(max_wall_s=14_400))
    state = RunState("x", active_wall_s=45)
    monkeypatch.setattr(brief, "time", lambda: 100)
    lines = brief._budget_lines(state, config, 0)
    assert "at most 12 s" in lines[0]
    assert any("Submit a coherent compiler change" in line for line in lines)
    assert "- About 12 seconds remain on the stage authoring wall clock." in lines
    assert "- About 14,355 seconds remain under the agent-active time cap." in lines
    monkeypatch.setattr(brief, "time", lambda: 114)
    assert "- About 0 seconds remain on the stage authoring wall clock." in brief._budget_lines(state, config, 0)


def test_each_round_without_an_objective_says_how_much_time_is_left(tmp_path, monkeypatch):
    config = SimpleNamespace(authoring_deadline=112, budget=Budget(), objective=None, stage_brief="",
                             early_tuning=False, live_feedback=False, prioritize_checks=False,
                             grading=SimpleNamespace(group_failures=False),
                             experiment=SimpleNamespace(feedback_level="checks", feedback=()))
    monkeypatch.setattr(brief, "time", lambda: 100)
    ctx = SimpleNamespace(config=config, state=RunState("x", rounds=[_record(0)]), grades=None, index=1,
                          run_dir=tmp_path, round_dir=tmp_path / "round")
    brief.Brief().run(ctx)
    assert "About 12 seconds remain" in ctx.brief


def test_a_turn_ends_when_the_agent_active_time_runs_out(tmp_path):
    given = []

    def session_turn(prompt, directory, timeout):
        given.append(timeout)
        return SimpleNamespace(duration_s=timeout, usage=Usage(), usage_complete=True, status=TurnStatus.COMPLETED, thread_id=None)

    session = SimpleNamespace(subagent=SimpleNamespace(role="author"), thread_id=None, turn=session_turn, keep=lambda outcome: None)
    ctx = SimpleNamespace(config=SimpleNamespace(authoring_deadline=None, budget=Budget(max_wall_s=100, round_timeout_s=60)),
                          state=RunState("x"), index=0, round_dir=tmp_path)
    while run_turn(ctx, session, "go") is not StopReason.WALL_BUDGET:
        pass
    assert given == [60, 40]


def test_regular_tuning_brief_reports_the_individual_turn_limit():
    config = SimpleNamespace(early_tuning=False, authoring_deadline=None, budget=Budget(round_timeout_s=420))
    assert "at most 420 s" in brief._budget_lines(RunState("x"), config, 0)[0]


def test_no_attempt_when_the_brief_exhausts_the_authoring_window(monkeypatch, tmp_path):
    from merlin.agent.nodes.steps import turn
    from merlin.agent.nodes.steps.decide import StopReason

    config = SimpleNamespace(early_tuning=False, authoring_deadline=110, budget=Budget(max_wall_s=60))
    state = RunState("x", active_wall_s=56)
    monkeypatch.setattr(brief, "time", lambda: 100)
    assert "at most 4 s" in brief._budget_lines(state, config, 0)[0]
    monkeypatch.setattr(turn, "time", lambda: 109.2)
    ctx = SimpleNamespace(config=config, state=state, round_dir=tmp_path)
    assert turn.run_turn(ctx, None, "unused") == StopReason.WALL_BUDGET
    assert not list(tmp_path.iterdir())
    assert state.active_wall_s == 56 and state.usage_complete


def test_every_defined_loop_is_valid():
    assert {"improve", "review"} <= set(LOOPS)
    assert LOOPS["review"].roles == ("author", "reviewer")


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ((Turn(), Grade()), "needs a Record step"),
        ((Turn(), Record(), Grade()), "'record' needs 'grade' before it"),
        ((Turn("ghost"), Grade(), Record()), "unknown roles"),
        ((Record(), Turn(), Grade(), Decide()), "'record' needs 'turn' before it"),
    ],
)
def test_bad_loops_are_refused(steps, message):
    with raises(ValueError, contains=message):
        Loop("bad", "test", steps).validate()


def test_unused_tools_accepts_tool_action_and_qualified_names():
    tools = {"design": ("design_inspect", "design_generate"), "cca": ("cca_lift",), "circt": ("circt_show",)}
    record = _record(0)
    record.tool_calls = {"mcp__merlin__design_inspect": 1, "cca": 2}
    text = unused_tools(RunState("x", rounds=[record]), tools)
    assert text.endswith("did not call last round: `circt`.\n")
    record.tool_calls = {"merlin.circt_show": 1, "design_generate": 1, "cca_lift": 1}
    assert unused_tools(RunState("x", rounds=[record]), tools) is None
    assert unused_tools(RunState("x"), tools) is None  # nothing to report before the first round


def test_a_notice_moves_into_the_round_and_survives_a_retry(tmp_path):
    run_dir, round_dir = tmp_path, tmp_path / "rounds" / "000"
    assert take_notice(run_dir, round_dir) is None
    (run_dir / "notice.md").write_text("pause the probe tier\n")
    assert "pause the probe tier" in take_notice(run_dir, round_dir)
    assert not (run_dir / "notice.md").exists()
    assert "pause the probe tier" in take_notice(run_dir, round_dir)  # the retried round sees it again


@pytest.mark.parametrize("blocked", [True, False])
def test_stalled_turns_checkpoint_on_blocked_or_identical_snapshots(tmp_path, blocked):
    from merlin.agent.nodes.steps.decide import StopReason, before_round

    budget = Budget(max_rounds=None, max_wall_s=3600, accept_author_stop=False, plateau_rounds=0, stagnation_rounds=3)
    state = RunState("x", next_round=101)
    assert before_round(state, budget) is None
    state.active_wall_s = 3600
    assert before_round(state, budget) == StopReason.WALL_BUDGET
    config = SimpleNamespace(budget=budget, objective=None, early_gates=())
    for i in range(3):
        row = _record(i)
        row.digest = str(i) if blocked else "unchanged"
        row.report = {"status": "blocked" if blocked else "continue"}
        state.rounds.append(row)
        ctx = SimpleNamespace(state=state, index=i, config=config, run_dir=tmp_path)
        assert Decide().run(ctx) == (StopReason.STAGNATED if i == 2 else None)


@pytest.mark.parametrize("early", [True, False])
def test_failed_obligations_trigger_checkpoint_even_when_edits_keep_changing(tmp_path, early):
    from merlin.agent.nodes.steps.decide import StopReason, repeated_failures

    budget = Budget(max_rounds=None, max_wall_s=3600, plateau_rounds=0, stagnation_rounds=3)
    config = SimpleNamespace(budget=budget, objective=None, early_gates=(), early_tuning=early)
    state = RunState("x")
    for i in range(4):
        row = _record(i)
        row.digest = str(i)
        row.report = {"status": "continue"}
        if i == 0:
            row.verdict = Verdict(False, (Check("other/family", False),)).to_dict()
        state.rounds.append(row)
        ctx = SimpleNamespace(state=state, index=i, config=config, run_dir=tmp_path)
        assert Decide().run(ctx) == (StopReason.STAGNATED if i == 3 else None)
    assert repeated_failures(state.rounds) == 3
    row.verdict["error"] = "infrastructure"
    assert repeated_failures(state.rounds) == 0


def test_first_family_checkpoint_requires_positive_evidence(tmp_path):
    from merlin.agent.nodes.steps.decide import StopReason
    from merlin.agent.recovery import passed_gates

    failed = Verdict(False, (Check("a/x", True), Check("b/y", False), Check("b/z", True)))
    assert passed_gates(failed) == {"a"}
    assert not passed_gates(Verdict(False, failed.checks, error="infra"))
    config = SimpleNamespace(budget=Budget(), objective=None, early_gates=(("a",),))
    state = RunState("x")
    for i in range(2):
        row = _record(i)
        row.verdict = failed.to_dict()
        state.rounds.append(row)
        ctx = SimpleNamespace(state=state, index=i, config=config, run_dir=tmp_path)
        assert Decide().run(ctx) == StopReason.FAMILY_READY


def test_correctness_author_sees_turn_clock_and_concurrent_handoff(tmp_path):
    config = SimpleNamespace(
        early_tuning=True, concurrent_tuning=True, authoring_deadline=None,
        budget=Budget(round_timeout_s=420), stage_brief="Functional stage",
        experiment=SimpleNamespace(feedback=(), feedback_level="profile"),
        grading=SimpleNamespace(group_failures=False), objective=None, live_feedback=False,
        prioritize_checks=False,
    )
    ctx = SimpleNamespace(config=config, grades=None, state=RunState("x"), run_dir=tmp_path,
                          round_dir=tmp_path / "rounds/000", index=0)
    brief.Brief().run(ctx)
    assert "at most 420 s" in ctx.brief and "first verified public device case" in ctx.brief
