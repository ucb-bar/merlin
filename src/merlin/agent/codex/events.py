"""One event model for both Codex front ends.

``codex exec --json`` prints snake_case JSONL (``thread.started``, ``item.completed``,
``turn.completed`` ...). The Python SDK streams app-server notifications with
camelCase items (``item/completed`` carrying ``commandExecution`` ...). Both are
reduced here to :class:`AgentEvent`, so everything above it reads one schema.

Token accounting follows Codex's definitions, which nest rather than add up:
``cached_input_tokens`` is part of ``input_tokens`` and ``reasoning_output_tokens``
is part of ``output_tokens``. A turn that fails before reporting usage has
*unknown* usage (``None``), never zero.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0

    @property
    def fresh_input_tokens(self) -> int:
        """Input tokens that missed the prompt cache."""
        return max(self.input_tokens - self.cached_input_tokens, 0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(a + b for a, b in zip(_fields(self), _fields(other), strict=True)))

    def __sub__(self, other: Usage) -> Usage:
        return Usage(*(max(a - b, 0) for a, b in zip(_fields(self), _fields(other), strict=True)))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> Usage | None:
        """Read either spelling; return None when nothing was reported."""
        if not data:
            return None
        values = {}
        for name in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"):
            value = data.get(name, data.get(_camel(name)))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[name] = int(value)
        return cls(**values) if values else None


def _fields(u: Usage) -> tuple[int, int, int, int]:
    return (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_output_tokens)


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.title() for part in rest)


class ItemKind(str, Enum):
    MESSAGE = "message"
    REASONING = "reasoning"
    COMMAND = "command"
    FILE_CHANGE = "file_change"
    TOOL_CALL = "tool_call"
    WEB_SEARCH = "web_search"
    COLLAB = "collab"  # a helper sub-agent call: spawn, wait, message
    SUBAGENT_ACTIVITY = "subagent_activity"
    PLAN = "plan"
    OTHER = "other"


_ITEM_KINDS = {
    "agent_message": ItemKind.MESSAGE,
    "agentMessage": ItemKind.MESSAGE,
    "reasoning": ItemKind.REASONING,
    "command_execution": ItemKind.COMMAND,
    "commandExecution": ItemKind.COMMAND,
    "file_change": ItemKind.FILE_CHANGE,
    "fileChange": ItemKind.FILE_CHANGE,
    "mcp_tool_call": ItemKind.TOOL_CALL,
    "mcpToolCall": ItemKind.TOOL_CALL,
    "dynamicToolCall": ItemKind.TOOL_CALL,
    "web_search": ItemKind.WEB_SEARCH,
    "webSearch": ItemKind.WEB_SEARCH,
    "collab_tool_call": ItemKind.COLLAB,
    "collabAgentToolCall": ItemKind.COLLAB,
    "sub_agent_activity": ItemKind.SUBAGENT_ACTIVITY,
    "tool_call": ItemKind.TOOL_CALL,
    "todo_list": ItemKind.PLAN,
    "plan": ItemKind.PLAN,
}

# Items that show the agent actually did something in the workspace or answered.
WORK_KINDS = frozenset({ItemKind.MESSAGE, ItemKind.COMMAND, ItemKind.FILE_CHANGE, ItemKind.TOOL_CALL})


@dataclass(frozen=True)
class Item:
    id: str
    kind: ItemKind
    raw_type: str
    text: str = ""
    command: str = ""
    exit_code: int | None = None
    output: str = ""
    paths: tuple[str, ...] = ()


def normalize_item(data: Mapping[str, Any]) -> Item:
    """Build an :class:`Item` from a CLI item or a dumped SDK ``ThreadItem``."""
    raw_type = str(data.get("type") or "")
    kind = _ITEM_KINDS.get(raw_type, ItemKind.OTHER)
    text = data.get("text")
    if not isinstance(text, str):
        summary = data.get("summary")
        text = "\n".join(s for s in summary if isinstance(s, str)) if isinstance(summary, list) else ""
    command = data.get("command") if isinstance(data.get("command"), str) else ""
    if kind is ItemKind.COLLAB:
        text = text or str(data.get("tool") or "")
    if kind is ItemKind.TOOL_CALL:
        text = text or ".".join(str(data[k]) for k in ("server", "tool") if data.get(k))
        # The invocation, so the audit sees arguments too: MCP servers run outside the sandbox.
        if data.get("arguments") is not None:
            command = command or f"{text} {json.dumps(data['arguments'], sort_keys=True, default=str)}"
    if kind is ItemKind.SUBAGENT_ACTIVITY:
        text = text or str(data.get("kind") or "")
    exit_code = data.get("exit_code", data.get("exitCode"))
    output = data.get("aggregated_output", data.get("aggregatedOutput"))
    changes = data.get("changes")
    paths = (
        tuple(str(c["path"]) for c in changes if isinstance(c, Mapping) and c.get("path"))
        if isinstance(changes, list)
        else ()
    )
    return Item(
        id=str(data.get("id") or ""),
        kind=kind,
        raw_type=raw_type,
        text=text,
        command=command,
        exit_code=exit_code if isinstance(exit_code, int) else None,
        output=output if isinstance(output, str) else "",
        paths=paths,
    )


class EventKind(str, Enum):
    THREAD_STARTED = "thread_started"
    TURN_STARTED = "turn_started"
    ITEM_STARTED = "item_started"
    ITEM_COMPLETED = "item_completed"
    USAGE = "usage"
    TURN_COMPLETED = "turn_completed"
    TURN_FAILED = "turn_failed"
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class AgentEvent:
    kind: EventKind
    thread_id: str | None = None
    item: Item | None = None
    usage: Usage | None = None
    error: str | None = None
    error_code: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind.value}
        if self.thread_id:
            out["thread_id"] = self.thread_id
        if self.item is not None:
            out["item"] = {
                k: (v.value if isinstance(v, Enum) else v)
                for k, v in asdict(self.item).items()
                if v not in ("", (), None)
            }
        if self.usage is not None:
            out["usage"] = self.usage.to_dict()
        if self.error:
            out["error"] = self.error
        if self.error_code:
            out["error_code"] = self.error_code
        out.update(self.extra)
        return out


def error_text(value: Any) -> str:
    """Render an error payload without losing the message nested inside it."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        message = value.get("message")
        if isinstance(message, str):
            return message
    return "" if value is None else str(value)


def from_exec_json(event: Mapping[str, Any]) -> AgentEvent | None:
    """Translate one ``codex exec --json`` line. Unknown event types return None."""
    etype = event.get("type")
    if etype == "thread.started":
        return AgentEvent(EventKind.THREAD_STARTED, thread_id=event.get("thread_id"))
    if etype == "turn.started":
        return AgentEvent(EventKind.TURN_STARTED)
    if etype in ("item.started", "item.completed"):
        item = event.get("item")
        if not isinstance(item, Mapping):
            return None
        if item.get("type") == "error" and item.get("severity") == "warning":
            return AgentEvent(EventKind.WARNING, error=error_text(item))
        kind = EventKind.ITEM_STARTED if etype == "item.started" else EventKind.ITEM_COMPLETED
        return AgentEvent(kind, item=normalize_item(item))
    if etype == "turn.completed":
        return AgentEvent(EventKind.TURN_COMPLETED, usage=Usage.from_mapping(event.get("usage")))
    if etype == "turn.failed":
        return AgentEvent(EventKind.TURN_FAILED, error=error_text(event.get("error")))
    if etype == "error":
        return AgentEvent(EventKind.ERROR, error=error_text(event.get("message") or event.get("error") or event))
    return None


def completed_items(events: Iterable[AgentEvent]) -> list[Item]:
    return [e.item for e in events if e.kind is EventKind.ITEM_COMPLETED and e.item is not None]


_TOOL_NAMES = {
    ItemKind.COMMAND: "shell",
    ItemKind.FILE_CHANGE: "apply_patch",
    ItemKind.WEB_SEARCH: "web_search",
}
_SPAWNS = {"spawn", "spawn_agent", "spawnAgent"}


def tool_name(item: Item) -> str | None:
    """The name a tool call is counted under; None for items that are not tool calls.

    MCP calls count as ``<server>.<tool>`` (Merlin's broker tools as ``merlin.<action>``).
    Of the helper calls only spawns count, as ``spawn_agent``: waiting and messaging are
    coordination. Newer CLI releases also emit separate subagent activity items.
    """
    if item.kind is ItemKind.TOOL_CALL:
        if item.raw_type == "tool_call" and item.text == "exec":
            return None  # the underlying command or MCP call has its own item
        return item.text or "mcp"
    if item.kind is ItemKind.COLLAB:
        return "spawn_agent" if item.text in _SPAWNS else None
    return _TOOL_NAMES.get(item.kind)


def count_tool_calls(items: Iterable[Item], into: dict[str, int] | None = None) -> dict[str, int]:
    counts = {} if into is None else into
    for item in items:
        name = tool_name(item)
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts
