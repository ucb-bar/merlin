"""Review: a read-only subagent reads the graded workspace and lists problems for the author.

The review is advice. It never changes the grade or the stop decision; its
findings reach the author through the next round's brief. A review turn that
fails is noted and the round goes on. With background grading the reviewer runs
before the round's grade is in, and is told so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from merlin.agent import prompts
from merlin.agent.codex import TurnOutcome
from merlin.agent.nodes.steps.base import RoundContext, StepResult
from merlin.agent.nodes.steps.turn import run_turn
from merlin.agent.subagents import parse_reply


def review_prompt(ctx: RoundContext, *, first_in_thread: bool) -> str:
    parts = [prompts.render("review/task", task=ctx.config.task.strip())] if first_in_thread else []
    verdict = ctx.verdict
    if verdict is not None:
        state = "passed" if verdict.passed else f"failed ({verdict.n_passed}/{len(verdict.checks)} checks)"
        parts.append(prompts.render("review/grade", round=ctx.index, state=state))
    elif ctx.grades is not None and ctx.grades.background:  # graded in the background: not in yet
        parts.append(prompts.render("review/pending", round=ctx.index))
    report = parse_reply(ctx.outcome.final_message) if ctx.outcome else None
    if report:
        parts.append(prompts.render("review/report", report=json.dumps(report, indent=2)))
    parts.append(prompts.text("review/ask"))
    return "\n\n".join(parts) + "\n"


@dataclass(frozen=True)
class Review:
    role: str = "reviewer"
    name: str = "review"

    def run(self, ctx: RoundContext) -> StepResult:
        session = ctx.sessions[self.role]
        result = run_turn(ctx, session, review_prompt(ctx, first_in_thread=session.thread_id is None))
        if isinstance(result, TurnOutcome):
            ctx.notes[self.role] = parse_reply(result.final_message) or {"error": "no review returned"}
        else:
            ctx.notes[self.role] = {"error": f"review turn did not complete: {getattr(result, 'value', result)}"}
        return None
