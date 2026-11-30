"""When a run stops, and why: the budget check before a round and the decision after it.

Every stop has a named reason. Only ``SOLVED`` means converged; budget and
plateau stops are honest non-convergence, and the resumable reasons mean the
run was interrupted from outside and can continue with ``--resume``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from merlin.agent.config import Budget
from merlin.agent.prices import Price, cost
from merlin.agent.state import RoundRecord, RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext


class StopReason(str, Enum):
    SOLVED = "solved"
    MAX_ROUNDS = "max_rounds"
    WALL_BUDGET = "wall_budget"
    TOKEN_BUDGET = "token_budget"
    COST_BUDGET = "cost_budget"
    PLATEAU = "plateau"
    AGENT_STOPPED = "agent_stopped"
    AUDIT_FAILED = "audit_failed"
    # Interrupted from outside the agent's work; the same round can be retried.
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    AGENT_DID_NOT_RUN = "agent_did_not_run"
    GRADER_ERROR = "grader_error"

    @property
    def resumable(self) -> bool:
        return self in _RESUMABLE

    @property
    def exit_code(self) -> int:
        if self is StopReason.SOLVED:
            return 0
        return 3 if self.resumable else 1


_RESUMABLE = frozenset(
    {StopReason.RATE_LIMITED, StopReason.QUOTA_EXHAUSTED, StopReason.AGENT_DID_NOT_RUN, StopReason.GRADER_ERROR}
)


def before_round(state: RunState, budget: Budget, price: Price | None = None) -> StopReason | None:
    """Budgets checked before paying for another turn."""
    if state.next_round >= budget.max_rounds:
        return StopReason.MAX_ROUNDS
    if budget.max_wall_s is not None and state.active_wall_s >= budget.max_wall_s:
        return StopReason.WALL_BUDGET
    if budget.max_total_tokens is not None and state.total_tokens >= budget.max_total_tokens:
        return StopReason.TOKEN_BUDGET
    spent = cost(state.usage, price)
    if budget.max_cost_usd is not None and spent is not None and spent >= budget.max_cost_usd:
        return StopReason.COST_BUDGET
    return None


def after_round(state: RunState, budget: Budget, record: RoundRecord) -> StopReason | None:
    """Decide from the graded round. Updates the plateau counters in ``state``.

    The verdict is the in-loop ladder's, so solved means every non-final tier passed;
    final tiers have not run yet and never take part in this decision.
    """
    verdict = record.verdict_obj
    if verdict.error:
        return StopReason.GRADER_ERROR
    if not record.audit.get("clean", True):
        return StopReason.AUDIT_FAILED
    if verdict.passed:
        return StopReason.SOLVED

    rounds_done = record.index + 1
    agent_status = (record.report or {}).get("status")
    # A "done" or "blocked" self-report on a failing grade is a surrender. It is
    # honoured only after min_rounds, so an early give-up cannot end the run.
    if agent_status in ("done", "blocked") and rounds_done >= budget.min_rounds:
        return StopReason.AGENT_STOPPED

    progress = list(verdict.progress_key())
    if state.best_progress is None or progress > state.best_progress:
        state.best_progress, state.stalled_rounds = progress, 0
    else:
        state.stalled_rounds += 1
        if budget.plateau_rounds and state.stalled_rounds >= budget.plateau_rounds:
            return StopReason.PLATEAU
    return None


def best_key(record: RoundRecord) -> tuple | None:
    """How good a graded round is (passed, then checks passed, then score); None if it cannot be the best.

    A grader error says nothing about the work, and a flagged audit's grade is not accepted.
    """
    verdict = record.verdict_obj
    if record.pending or verdict.error or not record.audit.get("clean", True):
        return None
    return (verdict.passed, *verdict.progress_key())


def track_best(state: RunState, record: RoundRecord) -> None:
    """Make ``record`` the run's best round if it beats the best so far (the earlier round wins ties)."""
    key = best_key(record)
    if key is None:
        return
    if state.best_round is None or key > best_key(state.round(state.best_round)):
        state.best_round = record.index


@dataclass(frozen=True)
class Decide:
    """Apply :func:`after_round` to the round being decided, and keep the best round."""

    name: str = "decide"

    def run(self, ctx: RoundContext) -> StopReason | None:
        try:
            record = ctx.state.round(ctx.index)
        except KeyError:
            raise RuntimeError("Decide needs a Record step before it") from None
        if record.pending:
            raise RuntimeError(f"round {ctx.index} is decided before its grade is in")
        track_best(ctx.state, record)
        reason = after_round(ctx.state, ctx.config.budget, record)
        ctx.state.save(ctx.run_dir)
        return reason
