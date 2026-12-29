"""Check a turn's transcript for attempts to reach the answers.

The author's sandbox hides the paths that hold answers. This audit is the
second line: it flags any command, file change or tool call (with its arguments)
that names a forbidden path. What the agent's command printed proves nothing, because the
agent can print anything. The audit therefore tries each path that a command named in the
sandbox of the turn. If the sandbox refuses the path, the hit stays on record and is harmless.
A grade earned by a turn with any other hit is not accepted as a solution.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from merlin.agent.codex import confined
from merlin.agent.codex.events import AgentEvent, ItemKind, completed_items

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext


@dataclass(frozen=True)
class AuditHit:
    item_id: str
    kind: str
    pattern: str
    excerpt: str
    refused: bool = False


@dataclass(frozen=True)
class AuditResult:
    hits: tuple[AuditHit, ...] = ()

    @property
    def clean(self) -> bool:
        return all(hit.refused for hit in self.hits)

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


def audit(events: Iterable[AgentEvent], forbidden: Sequence[str],
          refused: Callable[[Sequence[str]], Collection[str]] = lambda paths: ()) -> AuditResult:  # fmt: skip
    """``refused`` returns those of the given paths that a shell command in the sandbox of the turn cannot read."""
    patterns = [p for p in forbidden if p]
    hits = []
    for item in completed_items(events):
        failed = False
        if item.kind is ItemKind.COMMAND:
            subjects = [item.command]
        elif item.kind is ItemKind.FILE_CHANGE:
            subjects = list(item.paths)
            failed = bool(item.exit_code)
        elif item.kind is ItemKind.TOOL_CALL:
            subjects = [item.command or item.text]
            # A failed call of the runner's own file tool showed nothing. One of an MCP tool can run the author's code.
            failed = bool(item.exit_code) and not item.raw_type.startswith("mcp")
        else:
            continue
        for subject in subjects:
            for pattern in patterns:
                at = _find(subject, pattern)
                if at >= 0:
                    excerpt = subject[max(0, at - 60) : at + len(pattern) + 60]
                    hits.append(AuditHit(item.id, item.kind.value, pattern, excerpt, failed))
    command = ItemKind.COMMAND.value
    paths = sorted({hit.pattern for hit in hits if hit.kind == command and hit.pattern.startswith("/")})
    unreadable = refused(paths) if paths else ()
    return AuditResult(tuple(replace(hit, refused=hit.refused or hit.kind == command and hit.pattern in unreadable)
                             for hit in hits))  # fmt: skip


@dataclass(frozen=True)
class Audit:
    """Audit the round's turn against the configured forbidden patterns and every path that holds answers."""

    name: str = "audit"

    def run(self, ctx: RoundContext) -> None:
        events = ctx.outcome.events if ctx.outcome else []
        runner = ctx.sessions["author"].runner
        ctx.audit = audit(events, [*ctx.config.forbidden, *(str(p) for p in ctx.answers)], partial(confined.refused, runner))
