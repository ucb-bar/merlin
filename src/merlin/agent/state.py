"""Run state, checkpointed after every round so an interrupted run can resume.

With background grading a round is recorded before its grade is in (``pending``) and decided
later, in round order: ``decided`` counts the rounds whose decision has been applied. Rounds the
author ran after the decision that stopped the run move to ``overrun``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from merlin.agent.codex.events import Usage
from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.grade import Verdict

# A running grader masks this stable directory. Masking the file itself races
# with the atomic replace used to publish each new worker checkpoint.
CHECKPOINT = "checkpoint"
STATE_FILE = f"{CHECKPOINT}/state.json"


@dataclass
class RoundRecord:
    index: int
    turn_status: str
    thread_id: str | None
    verdict: dict[str, Any]
    audit: dict[str, Any]
    report: dict[str, Any] | None
    usage: dict[str, int] | None
    duration_s: float
    error: str | None = None
    # Replies of other roles in this round, by role (e.g. the reviewer's findings).
    notes: dict[str, Any] = field(default_factory=dict)
    # The commit of this round's graded snapshot in <run_dir>/oot.git, for compiler runs.
    commit: str | None = None
    # Seconds spent grading this round (duration_s is the agent's turn).
    grade_s: float | None = None
    # Wall clock at which this verdict became available to the loop.
    graded_at: float | None = None
    # Tool calls the agent made this round, by tool name (shows whether a granted tool was used).
    tool_calls: dict[str, int] = field(default_factory=dict)
    # Codex helper threads the agent spawned; their tokens are in usage. False: usage is a lower bound.
    helper_threads: int = 0
    usage_complete: bool = True
    # Background grading: the grade is not in yet (``verdict`` is empty until it is).
    pending: bool = False
    # A digest of the graded snapshot's content (merlin.agent.nodes.steps.snapshot.digest).
    digest: str | None = None
    # The earlier round whose grade this one shares: their snapshots were identical.
    same_as: int | None = None
    # Seconds the grade waited for a free grading lane (background grading).
    queued_s: float | None = None
    # Background worker finish time, before the loop collects the result.
    grader_finished_at: float | None = None

    @property
    def verdict_obj(self) -> Verdict:
        return Verdict.from_dict(self.verdict)


@dataclass
class RunState:
    name: str
    next_round: int = 0
    # One entry per subagent role: thread_id, thread_usage and the settings fingerprint of that thread.
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    grant: str | None = None
    # Content and permissions of the CCA fixtures provisioned before any author turn.
    kernels_sha256: str | None = None
    # Where a seeded run started: source, ref, commit, and the grade of the seed before round 0.
    seed: dict[str, Any] | None = None
    # The base an SoC compiler extends: source, ref, commit, target.
    base: dict[str, Any] | None = None
    versions: list[dict[str, Any]] = field(default_factory=list)
    rounds: list[RoundRecord] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: Usage().to_dict())
    usage_complete: bool = True
    active_wall_s: float = 0.0
    rate_limit_waits: int = 0
    best_progress: list[float] | None = None
    stalled_rounds: int = 0
    # Rounds (from the first) whose stop decision has been applied.
    decided: int = 0
    # The decided round with the best grade (merlin.agent.nodes.steps.decide.best_key; with an objective, the
    # best score of a round that passed), earliest on ties. The release and the final tiers take this round.
    best_round: int | None = None
    # With an objective: the best round's score ({"round", "score"}); best_round is that round.
    best_objective: dict[str, Any] | None = None
    # With an objective: decided rounds in a row that did not count (failed the ladder or had no score).
    failing_rounds: int = 0
    # With budget.restore_after: each time the workspace was put back to the best round ({"after", "to"}).
    restores: list[dict[str, Any]] = field(default_factory=list)
    # Rounds the author ran, with background grading, after the decision that stopped the run:
    # graded and recorded, but they decide nothing and the run's result does not include them.
    overrun: list[RoundRecord] = field(default_factory=list)
    # Seconds the loop waited for grades (blocking: every grade; background: only what a decision needed).
    grade_wait_s: float = 0.0
    stop_reason: str | None = None
    # The final tiers' result, graded once after the run stopped: verdict, seed, grader digests.
    final: dict[str, Any] | None = None
    started_at: float = field(default_factory=time.time)

    def add_usage(self, usage: Usage | None) -> None:
        """Accumulate tokens. A turn with unknown usage makes the total a lower bound."""
        if usage is None:
            self.usage_complete = False
            return
        self.usage = (Usage(**self.usage) + usage).to_dict()

    @property
    def total_tokens(self) -> int:
        return Usage(**self.usage).total_tokens

    @property
    def last(self) -> RoundRecord | None:
        return self.rounds[-1] if self.rounds else None

    def round(self, index: int) -> RoundRecord:
        """The recorded round ``index``."""
        for record in reversed(self.rounds):
            if record.index == index:
                return record
        raise KeyError(f"round {index} is not recorded")

    def save(self, run_dir: Path) -> None:
        write_json(run_dir / STATE_FILE, asdict(self))

    @classmethod
    def load(cls, run_dir: Path) -> RunState:
        data = json.loads((run_dir / STATE_FILE).read_text())
        data["rounds"] = [RoundRecord(**r) for r in data.get("rounds", ())]
        data["overrun"] = [RoundRecord(**r) for r in data.get("overrun", ())]
        data.setdefault("decided", len(data["rounds"]))  # a run from before decisions were counted
        return cls(**data)
