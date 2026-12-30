"""When a run stops, and why: the budget check before a round and the decision after it.

Every stop has a named reason. Only ``SOLVED`` and ``TARGET_REACHED`` mean converged; budget and
plateau stops are honest non-convergence, and the resumable reasons mean the
run was interrupted from outside and can continue with ``--resume``.

With an objective (:class:`merlin.agent.config.Objective`) passing no longer stops the run:

- a round counts only if its gating ladder passed; its score is the measure tier's metric;
- the best round is the counting round with the highest score, the earlier round on ties;
- a round that does not count is a stalled round (the brief shows it as a regression);
- the plateau counter restarts only on a gain of at least ``min_gain`` over the best score so far;
- reaching ``target`` stops the run as ``TARGET_REACHED``;
- after ``budget.restore_after`` rounds in a row that do not count, the workspace gets the best
  round's files back.

Every decision reads only the decided round and the state, so background grading decides exactly
as blocking grading does.
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from merlin.agent.config import Budget, Objective
from merlin.agent.prices import Price, cost
from merlin.agent.state import RoundRecord, RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext

log = logging.getLogger("merlin.agent")


class StopReason(str, Enum):
    SOLVED = "solved"
    TARGET_REACHED = "target_reached"
    FAMILY_READY = "family_ready"
    STAGNATED = "stagnated"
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
    def converged(self) -> bool:
        return self in (StopReason.SOLVED, StopReason.TARGET_REACHED)

    @property
    def exit_code(self) -> int:
        if self.converged:
            return 0
        return 3 if self.resumable else 1


_RESUMABLE = frozenset(
    {StopReason.RATE_LIMITED, StopReason.QUOTA_EXHAUSTED, StopReason.AGENT_DID_NOT_RUN, StopReason.GRADER_ERROR}
)


def stagnation(records):
    """Lengths of trailing blocked and identical runs.

    Pass only settled rounds. An audit failure or infrastructure
    error ends a streak. A missing digest never identifies an unchanged tree.
    """
    blocked = identical = 0
    last_digest = None
    for row in records:
        if row.pending or row.verdict.get("error") or not row.audit.get("clean", True):
            blocked = identical = 0
            last_digest = None
            continue
        identical = (identical + 1 if row.digest == last_digest else 1) if row.digest else 0
        last_digest = row.digest
        blocked = blocked + 1 if (row.report or {}).get("status") == "blocked" else 0
    return blocked, identical


def repeated_failures(records):
    """Count settled rounds with the same failing obligations despite source edits."""
    previous = None
    count = 0
    for row in reversed(records):
        if row.pending or row.verdict.get("error") or not row.audit.get("clean", True):
            break
        failures = sorted(c.name for c in row.verdict_obj.failing())
        if not failures or (previous is not None and previous != failures):
            break
        previous = failures
        count += 1
    return count


def turn_seconds(state: RunState, budget: Budget, remaining: float | None) -> float:
    """Apply both clocks. A stage with no whole second left goes straight to draining grades."""
    timeout = budget.round_timeout_s
    if remaining is not None:
        timeout = min(timeout, math.floor(remaining))
    if budget.max_wall_s is not None:
        timeout = min(timeout, budget.max_wall_s - state.active_wall_s)
    return max(0, timeout)


def before_round(state: RunState, budget: Budget, price: Price | None = None) -> StopReason | None:
    """Budgets checked before paying for another turn."""
    if budget.max_rounds is not None and state.next_round >= budget.max_rounds:
        return StopReason.MAX_ROUNDS
    if budget.max_wall_s is not None and state.active_wall_s >= budget.max_wall_s:
        return StopReason.WALL_BUDGET
    if budget.max_total_tokens is not None and state.total_tokens >= budget.max_total_tokens:
        return StopReason.TOKEN_BUDGET
    spent = cost(state.usage, price)
    if budget.max_cost_usd is not None and spent is not None and spent >= budget.max_cost_usd:
        return StopReason.COST_BUDGET
    return None


def after_round(
    state: RunState, budget: Budget, record: RoundRecord, objective: Objective | None = None
) -> StopReason | None:
    """Decide from the graded round. Updates the plateau counters in ``state``.

    The verdict is the in-loop ladder's, so solved means every non-final tier passed;
    final tiers have not run yet and never take part in this decision. With an ``objective``
    the decision is :func:`_after_scored_round`'s, and it also keeps the best round.
    """
    verdict = record.verdict_obj
    if verdict.error:
        return StopReason.GRADER_ERROR
    if not record.audit.get("clean", True):
        return StopReason.AUDIT_FAILED
    if objective is not None:
        return _after_scored_round(state, budget, record, objective)
    if verdict.passed:
        return StopReason.SOLVED

    rounds_done = record.index + 1
    agent_status = (record.report or {}).get("status")
    # A "done" or "blocked" self-report on a failing grade is a surrender. It is
    # honoured only after min_rounds, so an early give-up cannot end the run.
    if budget.accept_author_stop and agent_status in ("done", "blocked") and rounds_done >= budget.min_rounds:
        return StopReason.AGENT_STOPPED

    progress = list(verdict.progress_key())
    if state.best_progress is None or progress > state.best_progress:
        state.best_progress, state.stalled_rounds = progress, 0
    else:
        state.stalled_rounds += 1
        if budget.plateau_rounds and state.stalled_rounds >= budget.plateau_rounds:
            return StopReason.PLATEAU
    return None


def _figure(verdict, tier: str, metric: str) -> float | None:
    value = ((verdict.measured.get(tier) or {}).get("metrics") or {}).get(metric)
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _timing_only(row) -> bool:
    """Only the grader can distinguish a timeout from a wrong result."""
    return (row.get("passed") is False and not row.get("error")
            and (row.get("metrics") or {}).get("incorrect") == [])


def missed(verdict, objective: Objective) -> list[str]:
    """The measured tiers where the version lacks a complete figure, or one at its required minimum."""
    def short(tier, minimum):
        row = verdict.measured.get(tier) or {}
        if row.get("error") or (row.get("metrics") or {}).get("incorrect"):
            return True
        if row.get("passed") is not True:
            return True
        value = _figure(verdict, tier, objective.metric)
        return value is None or value < minimum or (bool(objective.also) and value <= 0)

    return [t for t in objective.tiers if short(t, objective.minimums.get(t, -math.inf))]


def objective_value(verdict, objective: Objective) -> float | None:
    if missed(verdict, objective) or (objective.also and incorrect(verdict)):
        return None
    if not objective.also:
        return _figure(verdict, objective.tier, objective.metric)
    return statistics.geometric_mean(_figure(verdict, t, objective.metric) for t in (objective.tier, *objective.also))


def incorrect(verdict) -> bool:
    """Whether a measured program failed for any reason but time; a failing tier that does not say why counts."""
    return any(row.get("error") or (row.get("metrics") or {}).get("incorrect")
               or (row.get("passed") is not True and not _timing_only(row))
               for row in verdict.measured.values())


def shortfall_key(verdict, objective: Objective) -> tuple:
    """Ranks versions that miss a required figure: correct ones first, then the fewest misses, then the objective."""
    figures = [_figure(verdict, objective.tier, metric) for metric in
               (objective.metric, *(["below_floor_paired_speedup"] if objective.metric == "speedup" else []))]
    return (not incorrect(verdict), -len(missed(verdict, objective)),
            *(-math.inf if value is None else value for value in figures))


def score(record: RoundRecord, objective: Objective) -> float | None:
    """The round's score under ``objective``; None when the round does not count.

    It counts only when graded, clean, and its gating ladder passed, and its measure tier
    reported the metric as a finite number.
    """
    verdict = record.verdict_obj
    if record.pending or verdict.error or not verdict.passed or not record.audit.get("clean", True):
        return None
    return objective_value(verdict, objective)


def improves(value: float, best: float | None, min_gain: float) -> bool:
    """A gain of at least ``min_gain`` relative to ``best`` (any first score is one)."""
    return best is None or (value > best and value - best >= min_gain * abs(best))


def _after_scored_round(state: RunState, budget: Budget, record: RoundRecord, objective: Objective) -> StopReason | None:
    verdict = record.verdict_obj
    if verdict.passed and any((verdict.measured.get(t) or {}).get("error") for t in objective.tiers):
        return StopReason.GRADER_ERROR
    value = score(record, objective)
    if value is None:
        # A failing round. A surrender on it ends the run after min_rounds, as without an objective.
        agent_status = (record.report or {}).get("status")
        if (budget.accept_author_stop and not verdict.passed and agent_status in ("done", "blocked")
                and record.index + 1 >= budget.min_rounds):
            return StopReason.AGENT_STOPPED
        state.failing_rounds += 1
        state.stalled_rounds += 1
    else:
        state.failing_rounds = 0
        best = state.best_objective["score"] if state.best_objective else None
        state.stalled_rounds = 0 if improves(value, best, objective.min_gain) else state.stalled_rounds + 1
        if best is None or value > best:  # the earlier round keeps a tie
            state.best_objective = {"round": record.index, "score": value}
            state.best_round = record.index
        if objective.target is not None and value >= objective.target:
            return StopReason.TARGET_REACHED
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


def restore_best(ctx: RoundContext) -> None:
    """``budget.restore_after``: after that many rounds in a row that did not count, put the best round back."""
    state, after = ctx.state, ctx.config.budget.restore_after
    if after is None or state.failing_rounds < after or state.best_round is None:
        return
    from merlin.agent.nodes.steps import snapshot as snapshots  # the steps' base imports this module

    best = state.round(state.best_round)
    if snapshots.restore_round(ctx.run_dir, best.index, best.commit, ctx.config.workspace):
        state.restores.append({"after": ctx.index, "to": best.index})
        log.info("round %d: %d rounds in a row did not count; workspace back at round %d (the best)",
                 ctx.index, state.failing_rounds, best.index)  # fmt: skip
    state.failing_rounds = 0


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
        objective = ctx.config.objective
        if objective is None:
            track_best(ctx.state, record)
            reason = after_round(ctx.state, ctx.config.budget, record)
        else:
            reason = after_round(ctx.state, ctx.config.budget, record, objective)
            if reason is None:
                restore_best(ctx)
        if (ctx.config.early_gates and not getattr(ctx.config, "concurrent_tuning", False)
                and reason is None and not record.verdict_obj.passed):
            from merlin.agent.recovery import passed_gates

            verified = passed_gates(record.verdict_obj)
            if any(set(group) <= verified for group in ctx.config.early_gates):
                reason = StopReason.FAMILY_READY
        limit = ctx.config.budget.stagnation_rounds
        if limit and reason is None and ctx.index + 1 >= ctx.config.budget.min_rounds:
            rows = [r for r in ctx.state.rounds if r.index <= ctx.index]
            blocked, identical = stagnation(rows)
            repeated = repeated_failures(rows) if getattr(ctx.config, "early_tuning", False) and objective is None else 0
            if identical >= limit or (max(blocked, repeated) >= limit and ctx.state.stalled_rounds >= limit - 1):
                reason = StopReason.STAGNATED
                log.warning("checkpoint after %d blocked decisions, %d identical snapshots, %d repeated failures",
                            blocked, identical, repeated)
        ctx.state.save(ctx.run_dir)
        return reason
