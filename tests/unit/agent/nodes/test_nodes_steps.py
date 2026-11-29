"""Steps and loops: the brief carries reviewer findings, loops are validated when defined."""

import pytest

from merlin.agent.loops import LOOPS, Loop
from merlin.agent.nodes.steps.brief import build
from merlin.agent.nodes.steps.decide import Decide
from merlin.agent.nodes.steps.grade import Check, Grade, Verdict
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.turn import Turn
from merlin.agent.state import RoundRecord, RunState


def _record(index, *, notes=None):
    verdict = Verdict(False, (Check("hidden/ties", False, "wrong"),), 0.0, None, "1 failing")
    return RoundRecord(index, "completed", "T", verdict.to_dict(), {"clean": True}, None, None, 1.0, notes=notes or {})


def test_brief_includes_reviewer_findings():
    state = RunState("x", rounds=[_record(0, notes={"reviewer": {"verdict": "revise", "findings": ["check ties"]}})])
    text = build(state)
    assert "## Reviewer findings" in text and "- check ties" in text and "hidden/ties" in text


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
    with pytest.raises(ValueError, match=message):
        Loop("bad", "test", steps).validate()


def test_hidden_tiers_are_counted_not_named():
    verdict = Verdict(False, (Check("public/ok", True), Check("hidden/ties", False, "want 3 got 2")), 1.0, "public",
                      "public: 1/1\nhidden: 0/1")  # fmt: skip
    record = RoundRecord(0, "completed", "T", verdict.to_dict(), {"clean": True}, None, None, 1.0)
    text = build(RunState("x", rounds=[record]), frozenset({"hidden"}))
    assert "hidden/ties" not in text and "want 3" not in text and "hidden: 0/1" not in text
    assert "1 check(s) of hidden tiers fail" in text and "public: 1/1" in text
    assert "hidden/ties" in build(RunState("x", rounds=[record]))  # visible when the tier is not hidden
