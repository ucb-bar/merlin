"""Record: append the round to the run state and write its verdict and audit next to it."""

from __future__ import annotations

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
        if outcome is None or verdict is None or audit is None:
            raise RuntimeError("Record needs a Turn, a Grade and an Audit step before it")
        write_json(ctx.round_dir / "verdict.json", verdict.to_dict())
        write_json(ctx.round_dir / "audit.json", audit.to_dict())
        ctx.state.rounds.append(
            RoundRecord(
                index=ctx.index,
                turn_status=outcome.status.value,
                thread_id=outcome.thread_id,
                verdict=verdict.to_dict(),
                audit=audit.to_dict(),
                report=parse_reply(outcome.final_message),
                usage=outcome.usage.to_dict() if outcome.usage else None,
                duration_s=round(outcome.duration_s, 3),
                error=outcome.error,
                notes=dict(ctx.notes),
                grade_s=ctx.grade_s,
                tool_calls=dict(outcome.tool_calls),
                helper_threads=outcome.helper_threads,
                usage_complete=outcome.usage is not None and outcome.usage_complete,
            )
        )
        ctx.state.next_round = ctx.index + 1
        ctx.state.save(ctx.run_dir)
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
