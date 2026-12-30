"""Check a turn's transcript for attempts to reach the answers.

Codex's ``workspace-write`` sandbox limits writes, not reads. Paths listed in
``codex.deny_read`` are blocked by a Codex permission profile; this audit is the
second line: it flags any command, file change or tool call (with its arguments)
that names a forbidden path,
whether or not the read succeeded. A grade earned by a flagged turn is not
accepted as a solution.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from merlin.agent.codex.events import AgentEvent, ItemKind, completed_items

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext


@dataclass(frozen=True)
class AuditHit:
    item_id: str
    kind: str
    pattern: str
    excerpt: str


@dataclass(frozen=True)
class AuditResult:
    hits: tuple[AuditHit, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.hits

    def to_dict(self) -> dict:
        return {"clean": self.clean, "hits": [asdict(h) for h in self.hits]}


def _find(subject: str, pattern: str) -> int:
    at = subject.find(pattern)
    while at >= 0 and pattern.startswith("/"):
        end = at + len(pattern)
        if end == len(subject) or not (subject[end].isalnum() or subject[end] in "_.-"):
            break
        at = subject.find(pattern, at + 1)
    return at


def audit(events: Iterable[AgentEvent], forbidden: Sequence[str]) -> AuditResult:
    patterns = [p for p in forbidden if p]
    if not patterns:
        return AuditResult()
    hits = []
    for item in completed_items(events):
        if item.kind is ItemKind.COMMAND:
            subjects = [item.command]
        elif item.kind is ItemKind.FILE_CHANGE:
            subjects = list(item.paths)
        elif item.kind is ItemKind.TOOL_CALL:
            subjects = [item.command or item.text]
        else:
            continue
        for subject in subjects:
            for pattern in patterns:
                at = _find(subject, pattern)
                if at >= 0:
                    excerpt = subject[max(0, at - 60) : at + len(pattern) + 60]
                    hits.append(AuditHit(item.id, item.kind.value, pattern, excerpt))
    return AuditResult(tuple(hits))


@dataclass(frozen=True)
class Audit:
    """Audit the round's turn against the configured forbidden patterns and every hidden path."""

    name: str = "audit"

    def run(self, ctx: RoundContext) -> None:
        events = ctx.outcome.events if ctx.outcome else []
        ctx.audit = audit(events, [*ctx.config.forbidden, *(str(p) for p in ctx.deny)])
