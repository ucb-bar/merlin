"""Run state, checkpointed after every round so an interrupted run can resume."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from merlin.agent.codex.events import Usage
from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.grade import Verdict

STATE_FILE = "state.json"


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
    # Tool calls the agent made this round, by tool name (shows whether a granted tool was used).
    tool_calls: dict[str, int] = field(default_factory=dict)
    # Codex helper threads the agent spawned; their tokens are in usage. False: usage is a lower bound.
    helper_threads: int = 0
    usage_complete: bool = True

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

    def save(self, run_dir: Path) -> None:
        write_json(run_dir / STATE_FILE, asdict(self))

    @classmethod
    def load(cls, run_dir: Path) -> RunState:
        data = json.loads((run_dir / STATE_FILE).read_text())
        data["rounds"] = [RoundRecord(**r) for r in data.get("rounds", ())]
        return cls(**data)
