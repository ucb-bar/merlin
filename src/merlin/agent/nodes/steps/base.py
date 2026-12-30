"""What every step receives and may return."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from merlin.agent.codex import TurnOutcome
from merlin.agent.config import RunConfig
from merlin.agent.nodes.steps.audit import AuditResult
from merlin.agent.nodes.steps.decide import StopReason
from merlin.agent.nodes.steps.grade import Ladder, Verdict
from merlin.agent.state import RunState
from merlin.agent.subagents import Session

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.background import Grades

log = logging.getLogger("merlin.agent")


class Retry:
    """Rerun the current round from its first step."""

    def __repr__(self) -> str:
        return "RETRY"


RETRY = Retry()
StepResult = StopReason | Retry | None


@dataclass
class RoundContext:
    """One round's working set. The architect builds it; steps fill it in order."""

    config: RunConfig
    state: RunState
    index: int
    round_dir: Path
    sessions: dict[str, Session]
    grader: Ladder
    answers: tuple[Path, ...]
    sleep: Callable[[float], None]
    # Merlin tools the grant serves through the broker, by name, with their action names.
    merlin_tools: dict[str, tuple[str, ...]] = field(default_factory=dict)
    brief: str | None = None
    outcome: TurnOutcome | None = None
    graded_path: Path | None = None
    # The snapshot's content digest (Snapshot), and the run's grading session (None: grade inline).
    digest: str | None = None
    grades: Grades | None = None
    verdict: Verdict | None = None
    grade_s: float | None = None
    audit: AuditResult | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def run_dir(self) -> Path:
        return self.config.run_dir


class Step(Protocol):
    name: str

    def run(self, ctx: RoundContext) -> StepResult: ...
