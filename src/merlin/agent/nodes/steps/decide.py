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
from dataclasses import dataclass
from enum import Enum
from collections.abc import Sequence
from typing import TYPE_CHECKING

from merlin.agent.config import Budget, Objective
from merlin.agent.prices import Price, cost
from merlin.agent.state import RoundRecord, RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext
    from merlin.agent.nodes.steps.grade import Verdict

log = logging.getLogger("merlin.agent")


class StopReason(str, Enum):
    SOLVED = "solved"
    TARGET_REACHED = "target_reached"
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


def score(record: RoundRecord, objective: Objective) -> float | None:
    """The round's score under ``objective``; None when the round does not count.

    It counts only when graded, clean, and its gating ladder passed, and its measure tier
    reported the metric as a finite number.
    """
    verdict = record.verdict_obj
    if record.pending or verdict.error or not verdict.passed or not record.audit.get("clean", True):
        return None
    metrics = (verdict.measured.get(objective.tier) or {}).get("metrics") or {}
    value = metrics.get(objective.metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def improves(value: float, best: float | None, min_gain: float) -> bool:
    """A gain of at least ``min_gain`` relative to ``best`` (any first score is one)."""
    return best is None or (value > best and value - best >= min_gain * abs(best))


def on_shared_programs(values: Sequence[float | None], verdicts: Sequence[Verdict],
                       objective: Objective) -> tuple[list[float | None], int | None]:
    """``values`` (each verdict's ``objective.metric``) taken again over the programs every scored verdict timed.

    A correct program the engine gave no cycle estimate (``metrics.untimed``) counts for correctness only. Each
    verdict's own speedup covers just the programs it timed, so comparing those numbers directly would let an
    untimed program move the comparison: a version whose slowest programs went untimed would be scored on an
    easier set. When the scored verdicts timed different programs, each speedup becomes the geomean of its
    ``speedup_by_program`` over the programs all of them timed, and the count of those programs comes second.
    Otherwise (the same programs, another metric, or a verdict without per-program speedups) the values come
    back as given, with None.
    """
    values = list(values)
    if objective.metric != "speedup":
        return values, None
    scored = [i for i, value in enumerate(values) if value is not None]
    per = [((verdicts[i].measured.get(objective.tier) or {}).get("metrics") or {}).get("speedup_by_program")
           for i in scored]  # fmt: skip
    if len(scored) < 2 or not all(isinstance(p, dict) and p for p in per):
        return values, None
    timed = [{name for name, x in p.items() if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0}
             for p in per]  # fmt: skip
    shared = set.intersection(*timed)
    if not shared or all(t == shared for t in timed):
        return values, None
    for i, p in zip(scored, per):
        values[i] = round(math.exp(sum(math.log(p[name]) for name in shared) / len(shared)), 4)
    return values, len(shared)


def incumbent(records: Sequence[RoundRecord], objective: Objective) -> tuple[RoundRecord, float] | None:
    """The best scored round of ``records`` and its score, as :func:`_after_scored_round` keeps it.

    A round replaces the incumbent when it scores higher on the programs both timed; a tie keeps the earlier.
    """
    best: tuple[RoundRecord, float] | None = None
    for record in records:
        value = score(record, objective)
        if value is None:
            continue
        if best is None:
            best = (record, value)
            continue
        (now, then), _ = on_shared_programs([value, best[1]], [record.verdict_obj, best[0].verdict_obj], objective)
        if now > then:
            best = (record, value)
    return best


def _after_scored_round(state: RunState, budget: Budget, record: RoundRecord, objective: Objective) -> StopReason | None:
    verdict = record.verdict_obj
    measured = verdict.measured.get(objective.tier) or {}
    if verdict.passed and measured.get("error"):  # the measure tier failed to run: it says nothing about the work
        return StopReason.GRADER_ERROR
    value = score(record, objective)
    if value is None:
        # A failing round. A surrender on it ends the run after min_rounds, as without an objective.
        agent_status = (record.report or {}).get("status")
        if not verdict.passed and agent_status in ("done", "blocked") and record.index + 1 >= budget.min_rounds:
            return StopReason.AGENT_STOPPED
        state.failing_rounds += 1
        state.stalled_rounds += 1
    else:
        state.failing_rounds = 0
        best = state.best_objective["score"] if state.best_objective else None
        now = value
        if best is not None:  # on the programs both rounds timed: an untimed program counts for correctness only
            try:
                held = state.round(state.best_objective["round"]).verdict_obj
            except KeyError:
                held = None
            if held is not None:
                (now, best), _ = on_shared_programs([value, best], [verdict, held], objective)
        state.stalled_rounds = 0 if improves(now, best, objective.min_gain) else state.stalled_rounds + 1
        if best is None or now > best:  # the earlier round keeps a tie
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
        ctx.state.save(ctx.run_dir)
        return reason
