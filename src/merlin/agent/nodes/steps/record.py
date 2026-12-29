"""Record: append the round to the run state and write its verdict and audit next to it.

With background grading the verdict is usually not in yet: the round is recorded as pending, and
its verdict is filled in (and ``verdict.json`` written) when the grade finishes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.base import RoundContext, StepResult, log
from merlin.agent.state import RoundRecord
from merlin.agent.subagents import parse_reply


@dataclass(frozen=True)
class Record:
    name: str = "record"

    def run(self, ctx: RoundContext) -> StepResult:
        outcome, verdict, audit = ctx.outcome, ctx.verdict, ctx.audit
        pending = verdict is None and ctx.grades is not None and ctx.grades.background
        if outcome is None or (verdict is None and not pending) or audit is None:
            raise RuntimeError("Record needs a Turn, a Grade and an Audit step before it")
        if verdict is not None:
            write_json(ctx.round_dir / "verdict.json", verdict.to_dict())
        write_json(ctx.round_dir / "audit.json", audit.to_dict())
        ctx.state.rounds.append(
            RoundRecord(
                index=ctx.index,
                turn_status=outcome.status.value,
                thread_id=outcome.thread_id,
                verdict={} if verdict is None else verdict.to_dict(),
                audit=audit.to_dict(),
                report=parse_reply(outcome.final_message),
                usage=outcome.usage.to_dict() if outcome.usage else None,
                duration_s=round(outcome.duration_s, 3),
                error=outcome.error,
                notes=dict(ctx.notes),
                grade_s=ctx.grade_s,
                graded_at=time.time() if verdict is not None else None,
                tool_calls=dict(outcome.tool_calls),
                helper_threads=outcome.helper_threads,
                usage_complete=outcome.usage is not None and outcome.usage_complete,
                pending=pending,
                digest=ctx.digest,
            )
        )
        ctx.state.next_round = ctx.index + 1
        ctx.state.save(ctx.run_dir)
        if verdict is None:
            log.info("round %d: %s, grade pending, %s tokens, %.0fs", ctx.index, outcome.status.value,
                     "?" if outcome.usage is None else f"{outcome.usage.total_tokens:,}", outcome.duration_s)  # fmt: skip
            return None
        log.info(
            "round %d: %s, %s, %d/%d checks, tier %s, %s tokens, %.0fs",
            ctx.index,
            outcome.status.value,
            "error" if verdict.error else ("PASS" if verdict.passed else "fail"),
            verdict.n_passed,
            len(verdict.checks),
            verdict.tier or "-",
            "?" if outcome.usage is None else f"{outcome.usage.total_tokens:,}",
            outcome.duration_s,
        )
        return None
