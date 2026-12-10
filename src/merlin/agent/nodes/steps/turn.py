"""Turn: one subagent turn, with the handling every turn needs.

- A rate-limited turn that did no work is retried after a wait, up to the budget.
- A turn that never ran, or hit a quota, stops the run with a resumable reason.
- Otherwise the thread is kept for the role's next turn, and the first time a
  thread is seen, the tools Codex actually exposed are recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import time

from merlin.agent import prompts
from merlin.agent.codex import EventKind, TurnOutcome, TurnStatus
from merlin.agent.codex.sandbox import codex_home
from merlin.agent.codex.session import find_session_file, observe
from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.base import RETRY, RoundContext, StepResult, log
from merlin.agent.nodes.steps.decide import StopReason
from merlin.agent.subagents import Session


def turn_prompt(task: str, brief: str | None, *, first_in_thread: bool) -> str:
    """The user message for one round.

    The first turn of a thread carries the whole task. A continued thread already
    holds it, so later turns carry only the new feedback.
    """
    parts = [prompts.render("turns/task", task=task.strip())] if first_in_thread else []
    if brief:
        parts.append(brief.strip())
    if not first_in_thread:
        parts.append(prompts.text("turns/continue"))
    return "\n\n".join(parts) + "\n"


def run_turn(ctx: RoundContext, session: Session, prompt: str) -> TurnOutcome | StepResult:
    """Run a turn for ``session``; return the outcome, or a step result that ends the round."""
    role_dir = ctx.round_dir / session.subagent.role
    turn_dir = role_dir / f"attempt-{len(list(role_dir.glob('attempt-*')))}"
    turn_dir.mkdir(parents=True)  # claims the attempt number even if the turn writes nothing
    log.info("round %d: %s (%s thread)", ctx.index, session.subagent.role, "continued" if session.thread_id else "new")
    timeout = ctx.config.budget.round_timeout_s
    if ctx.config.authoring_deadline is not None:
        timeout = min(timeout, ctx.config.authoring_deadline - time())
        if timeout <= 0:
            return StopReason.WALL_BUDGET
    outcome = session.turn(prompt, turn_dir, timeout)
    ctx.state.active_wall_s += outcome.duration_s
    ctx.state.add_usage(outcome.usage)
    if not outcome.usage_complete:
        # A helper thread's usage could not be read: what was added is a lower bound.
        ctx.state.usage_complete = False
        log.warning("round %d: helper usage could not be read; token totals are a lower bound", ctx.index)
    budget = ctx.config.budget
    if outcome.status is TurnStatus.RATE_LIMITED:
        if ctx.state.rate_limit_waits >= budget.max_rate_limit_waits:
            return StopReason.RATE_LIMITED
        ctx.state.rate_limit_waits += 1
        log.warning("round %d: rate limited; waiting %.0fs, then retrying", ctx.index, budget.rate_limit_wait_s)
        ctx.state.save(ctx.run_dir)
        wait = budget.rate_limit_wait_s
        if ctx.config.authoring_deadline is not None:
            wait = min(wait, max(0, ctx.config.authoring_deadline - time()))
        ctx.sleep(wait)
        return RETRY
    if not outcome.status.graded:
        log.error("round %d: %s: %s", ctx.index, outcome.status.value, outcome.error or "no detail")
        quota = outcome.status is TurnStatus.QUOTA_EXHAUSTED
        return StopReason.QUOTA_EXHAUSTED if quota else StopReason.AGENT_DID_NOT_RUN
    session.keep(outcome)
    if outcome.thread_id:
        record_toolset(ctx, session, outcome.thread_id, outcome)
    return outcome


def record_toolset(ctx: RoundContext, session: Session, thread_id: str, outcome: TurnOutcome | None = None) -> None:
    """Write what the agent was given in this thread to ``toolsets/<thread>.json``, once per thread.

    Codex's list is read back from its session file; the claude runner reports it in the stream's
    init message, carried on the THREAD_STARTED event.
    """
    path = ctx.run_dir / "toolsets" / f"{thread_id}.json"
    if path.exists():
        return
    reported = next((e.extra for e in (outcome.events if outcome else ())
                     if e.kind is EventKind.THREAD_STARTED and "tools" in e.extra), None)  # fmt: skip
    if reported is not None:
        servers = [s.get("name") for s in reported.get("mcp_servers") or [] if isinstance(s, dict)]
        write_json(path, {"thread_id": thread_id, "role": session.subagent.role, "tools": reported["tools"],
                          "skills": [], "unexpected": [], "mcp_servers": reported.get("mcp_servers") or [],
                          "mcp_connected": servers, "model": reported.get("model")})  # fmt: skip
        failed = [s for s in reported.get("mcp_servers") or [] if isinstance(s, dict) and s.get("status") != "connected"]
        if failed:
            log.warning("thread %s: MCP servers not connected: %s", thread_id, failed)
        return
    found = find_session_file(codex_home(), thread_id)
    seen = observe(found, session.toolset) if found else None
    if seen is None:
        log.info("thread %s: tool list not found in the Codex session files", thread_id)
        return
    write_json(path, {"thread_id": thread_id, "role": session.subagent.role, **seen})
    if seen["unexpected"]:
        log.warning("thread %s exposes tools that are switched off: %s", thread_id, ", ".join(seen["unexpected"]))


@dataclass(frozen=True)
class Turn:
    """The working turn of a round: ``role`` gets the task (once per thread) and the brief."""

    role: str = "author"
    name: str = "turn"

    def run(self, ctx: RoundContext) -> StepResult:
        session = ctx.sessions[self.role]
        prompt = turn_prompt(ctx.config.task, ctx.brief, first_in_thread=session.thread_id is None)
        result = run_turn(ctx, session, prompt)
        if not isinstance(result, TurnOutcome):
            return result
        ctx.outcome = result
        return None
