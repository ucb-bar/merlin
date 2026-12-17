"""Steps and loops: what the brief carries, and loops are validated when defined."""

from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.agent.config import Budget
from merlin.agent.loops import LOOPS, Loop
from merlin.agent.nodes.steps import brief
from merlin.agent.nodes.steps.brief import build, take_notice, unused_tools
from merlin.agent.nodes.steps.decide import Decide
from merlin.agent.nodes.steps.grade import Check, Grade, Verdict
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.turn import Turn
from merlin.agent.state import RoundRecord, RunState


def _record(index, *, notes=None):
    verdict = Verdict(False, (Check("public/ties", False, "wrong"),), 0.0, None, "1 failing")
    return RoundRecord(index, "completed", "T", verdict.to_dict(), {"clean": True}, None, None, 1.0, notes=notes or {})


def test_brief_includes_reviewer_findings():
    state = RunState("x", rounds=[_record(0, notes={"reviewer": {"verdict": "revise", "findings": ["check ties"]}})])
    text = build(state)
    assert "## Reviewer findings" in text and "- check ties" in text and "public/ties" in text


def test_round_brief_reports_live_stage_deadline_and_agent_cap(monkeypatch):
    config = SimpleNamespace(authoring_deadline=112, budget=Budget(max_wall_s=14_400))
    state = RunState("x", active_wall_s=45)
    monkeypatch.setattr(brief, "time", lambda: 100)
    lines = brief._budget_lines(state, config, 0)
    assert "- About 12 seconds remain on the stage authoring wall clock." in lines
    assert "- About 14,355 seconds remain under the agent-active time cap." in lines
    monkeypatch.setattr(brief, "time", lambda: 114)
    assert "- About 0 seconds remain on the stage authoring wall clock." in brief._budget_lines(state, config, 0)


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
