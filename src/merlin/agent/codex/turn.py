"""One turn: what a runner takes, what it returns, and how the turn's ending is classified."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from merlin.agent.codex.events import WORK_KINDS, AgentEvent, Usage, completed_items


class TurnStatus(str, Enum):
    COMPLETED = "completed"  # the turn ended normally: grade it
    TIMED_OUT = "timed_out"  # cut off by the round timeout: edits stay, grade them
    FAILED = "failed"  # ended with an error after doing work: grade it
    RATE_LIMITED = "rate_limited"  # rejected before doing work: wait and retry the same round
    QUOTA_EXHAUSTED = "quota_exhausted"  # usage or spend limit: stop, resume later
    DID_NOT_RUN = "did_not_run"  # never started (binary, auth, arguments): stop, do not grade

    @property
    def graded(self) -> bool:
        return self in (TurnStatus.COMPLETED, TurnStatus.TIMED_OUT, TurnStatus.FAILED)


@dataclass(frozen=True)
class TurnRequest:
    prompt: str
    thread_id: str | None
    turn_dir: Path
    timeout_s: float
    # The thread's token total before this turn, when known. ``codex exec resume``
    # reports thread totals, so the turn's own spend is the difference.
    thread_usage: Usage | None = None
    # JSON schema the final message must match, or None for free text.
    output_schema: dict[str, Any] | None = None


@dataclass
class TurnOutcome:
    status: TurnStatus
    thread_id: str | None
    events: list[AgentEvent] = field(default_factory=list)
    final_message: str | None = None
    usage: Usage | None = None  # this turn alone, helper threads included; None when unknown
    thread_usage: Usage | None = None  # the thread's running total after this turn
    error: str | None = None
    context_exhausted: bool = False
    duration_s: float = 0.0
    # Tool calls in this turn by tool name, helper threads included.
    tool_calls: dict[str, int] = field(default_factory=dict)
    # Helper threads (Codex sub-agents) that worked in this turn.
    helper_threads: int = 0
    # False when ``usage`` is a lower bound: a helper ran whose usage could not be read.
    usage_complete: bool = True


class Runner(Protocol):
    """Runs one agent turn in the workspace and returns how it ended."""

    # The Codex CLI version the runner launches (``codex --version``), when known.
    cli_version: str | None

    def run_turn(self, request: TurnRequest) -> TurnOutcome: ...

    def confined(self, argv: Sequence[str]) -> str:
        """The output of ``argv``, run in the sandbox of the agent's shell commands. No model takes part."""
        ...

    def close(self) -> None: ...


# ---- classification ---------------------------------------------------------------------------

_QUOTA_CODES = {
    "usageLimitExceeded",
    "sessionBudgetExceeded",
    "apiKeySpendLimitExceeded",
    "projectSpendLimitExceeded",
    "organizationSpendLimitExceeded",
}
_RATE_CODES = {"rateLimitExceeded", "serverOverloaded"}
_QUOTA_TEXT = ("usage limit", "quota", "spend limit", "too many tokens per day")
_RATE_TEXT = ("rate limit", "ratelimit", "rate_limit", "rate-limit", "too many requests", "overloaded")
_CONTEXT_TEXT = ("context window", "context_length_exceeded", "contextwindowexceeded")


def _status_429(text: str) -> bool:
    return any(token.strip("()[]{}:,.") == "429" for token in text.split())


def classify(
    events: list[AgentEvent],
    *,
    completed: bool,
    timed_out: bool,
    error: str | None,
    error_code: str | None = None,
) -> tuple[TurnStatus, bool]:
    """Return ``(status, context_exhausted)`` for a finished turn.

    Order matters: a timeout is never a rate limit, a quota stop wins over any
    work done, and a rate-limit error only means "retry" if no work happened.
    """
    did_work = any(i.kind in WORK_KINDS for i in completed_items(events))
    text = (error or "").casefold()
    context = error_code == "contextWindowExceeded" or any(phrase in text for phrase in _CONTEXT_TEXT)
    if timed_out:
        return TurnStatus.TIMED_OUT, context
    if error_code in _QUOTA_CODES or (error_code is None and any(phrase in text for phrase in _QUOTA_TEXT)):
        return TurnStatus.QUOTA_EXHAUSTED, context
    if not did_work and (error_code in _RATE_CODES or (error_code is None and (_status_429(text) or any(phrase in text for phrase in _RATE_TEXT)))):
        return TurnStatus.RATE_LIMITED, context
    if completed:
        return TurnStatus.COMPLETED, context
    if not did_work:
        return TurnStatus.DID_NOT_RUN, context
    return TurnStatus.FAILED, context
