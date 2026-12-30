"""Run a turn with the Codex Python SDK (``pip install openai-codex``).

The SDK drives a long-lived ``codex app-server`` over JSON-RPC: one
:class:`openai_codex.Codex` client per run, one thread, one ``thread.turn`` per
round. Compared with the CLI runner it keeps the server warm between rounds and
can interrupt a turn cleanly on timeout (``TurnHandle.interrupt``) instead of
killing a process group.

Notifications are dumped to plain dicts before translation, so the mapping in
:func:`translate` can be tested without the SDK installed.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from merlin.agent.codex.confined import codex_confined
from merlin.agent.codex.events import (
    AgentEvent,
    EventKind,
    ItemKind,
    Usage,
    completed_items,
    count_tool_calls,
    error_text,
    normalize_item,
)
from merlin.agent.codex.helpers import add_helpers
from merlin.agent.codex.overrides import sdk_config
from merlin.agent.codex.sandbox import codex_home
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.transcript import TurnRecorder
from merlin.agent.codex.turn import TurnOutcome, TurnRequest, classify

log = logging.getLogger(__name__)


def translate(method: str, payload: Mapping[str, Any]) -> AgentEvent | None:
    """Map one app-server notification (dumped with snake_case keys) to an event."""
    if method == "turn/started":
        return AgentEvent(EventKind.TURN_STARTED)
    if method in ("item/started", "item/completed"):
        item = payload.get("item")
        if not isinstance(item, Mapping):
            return None
        kind = EventKind.ITEM_STARTED if method == "item/started" else EventKind.ITEM_COMPLETED
        return AgentEvent(kind, item=normalize_item(item))
    if method == "thread/tokenUsage/updated":
        usage = payload.get("token_usage") or {}
        total, last = Usage.from_mapping(usage.get("total")), Usage.from_mapping(usage.get("last"))
        return AgentEvent(
            EventKind.USAGE,
            usage=total,
            extra={"last": last.to_dict() if last else None, "context_window": usage.get("model_context_window")},
        )
    if method == "turn/completed":
        turn = payload.get("turn") or {}
        status = turn.get("status")
        err = turn.get("error") or {}
        if status == "completed":
            return AgentEvent(EventKind.TURN_COMPLETED)
        return AgentEvent(
            EventKind.TURN_FAILED,
            error=error_text(err) or f"turn {status}",
            error_code=_error_code(err.get("codex_error_info")),
            extra={"turn_status": status},
        )
    if method == "error":
        err = payload.get("error") or {}
        return AgentEvent(
            EventKind.ERROR,
            error=error_text(err),
            error_code=_error_code(err.get("codex_error_info")),
            extra={"will_retry": bool(payload.get("will_retry"))},
        )
    return None


def _error_code(info: Any) -> str | None:
    if isinstance(info, str):
        return info
    if isinstance(info, Mapping) and len(info) == 1:
        return str(next(iter(info)))
    return None


def turn_usage(events: list[AgentEvent]) -> Usage | None:
    """Tokens spent by this turn alone.

    ``thread/tokenUsage/updated`` reports the thread's running total and the
    last request. The total before this turn is the first total minus its last
    request, so the turn's spend is the final total minus that baseline. This
    holds for a resumed thread too, where earlier turns are already in the total.
    """
    updates = [e for e in events if e.kind is EventKind.USAGE and e.usage is not None]
    if not updates:
        return None
    first_last = Usage.from_mapping(updates[0].extra.get("last")) or Usage()
    baseline = updates[0].usage - first_last
    return updates[-1].usage - baseline


class CodexSdkRunner:
    def __init__(self, settings: CodexSettings, workspace: Path, instructions: str, cli_version: str | None = None):
        try:
            import openai_codex
        except ImportError as exc:  # pragma: no cover - exercised only without the SDK
            raise RuntimeError("the sdk runner needs the Codex Python SDK: pip install openai-codex") from exc
        self._sdk = openai_codex
        self.settings = settings
        self.workspace = workspace
        self.instructions = instructions
        self.cli_version = cli_version
        # Helpers can outlive a turn in the long-lived app-server; what they spend
        # between turns is charged to the next one.
        self._helpers_since: float | None = None
        if settings.ignore_user_config:
            log.warning("codex.ignore_user_config has no SDK equivalent and is ignored by the sdk runner")
        bundled = settings.command == ("codex",)
        self._codex = openai_codex.Codex(
            openai_codex.CodexConfig(
                codex_bin=None if bundled else settings.command[0],
                config_overrides=tuple(settings.config_overrides),
                cwd=str(workspace),
            )
        )

    def _thread_options(self) -> dict[str, Any]:
        s = self.settings
        return {
            "approval_mode": self._sdk.ApprovalMode.deny_all,
            "cwd": str(self.workspace),
            "developer_instructions": self.instructions,
            "model": s.model,
            # The permission profile replaces the sandbox preset, as in the CLI runner.
            "config": sdk_config(s),
        }

    def run_turn(self, request: TurnRequest) -> TurnOutcome:
        request.turn_dir.mkdir(parents=True, exist_ok=True)
        (request.turn_dir / "prompt.md").write_text(request.prompt)
        events: list[AgentEvent] = []
        start = time.monotonic()
        started_at = time.time()
        timed_out = threading.Event()
        thread_id = request.thread_id
        error: str | None = None
        with TurnRecorder(request.turn_dir) as rec:
            try:
                if thread_id is None:
                    thread = self._codex.thread_start(**self._thread_options())
                    thread_id = thread.id
                    events.append(AgentEvent(EventKind.THREAD_STARTED, thread_id=thread_id))
                    rec.event(events[-1])
                else:
                    thread = self._codex.thread_resume(thread_id, **self._thread_options())
                effort = self.settings.effort
                handle = thread.turn(request.prompt, effort=effort, output_schema=request.output_schema)
                timer = threading.Timer(request.timeout_s, lambda: (timed_out.set(), handle.interrupt()))
                timer.daemon = True
                timer.start()
                try:
                    for note in handle.stream():
                        rec.raw({"method": note.method, "params": _dump(note.payload, by_alias=True)})
                        event = translate(note.method, _dump(note.payload, by_alias=False))
                        if event is not None:
                            rec.event(event)
                            events.append(event)
                finally:
                    timer.cancel()
            except self._sdk.CodexError as exc:
                error = f"{type(exc).__name__}: {exc}"

        failures = [
            e
            for e in events
            if e.kind is EventKind.TURN_FAILED or (e.kind is EventKind.ERROR and not e.extra.get("will_retry"))
        ]
        if failures:
            error = "\n".join(filter(None, [error, *(e.error for e in failures)]))
        code = next((e.error_code for e in reversed(failures) if e.error_code), None)
        completed = any(e.kind is EventKind.TURN_COMPLETED for e in events)
        status, context = classify(
            events, completed=completed, timed_out=timed_out.is_set(), error=error, error_code=code
        )
        outcome = TurnOutcome(
            status=status,
            thread_id=thread_id,
            events=events,
            final_message=_final_message(events),
            usage=turn_usage(events),
            thread_usage=next((e.usage for e in reversed(events) if e.kind is EventKind.USAGE and e.usage), None),
            error=error,
            context_exhausted=context,
            duration_s=time.monotonic() - start,
            tool_calls=count_tool_calls(completed_items(events)),
        )
        if self.settings.helpers:
            add_helpers(outcome, codex_home(), self._helpers_since or started_at)
            self._helpers_since = time.time()
        return outcome

    def confined(self, argv: Sequence[str]) -> str:
        return codex_confined(self.settings, self.workspace, argv).stdout

    def close(self) -> None:
        self._codex.close()


def _dump(payload: Any, *, by_alias: bool) -> dict[str, Any]:
    if hasattr(payload, "model_dump"):
        # warnings=False: the generated ThreadItem union otherwise warns on every dump.
        return payload.model_dump(mode="json", by_alias=by_alias, exclude_none=True, warnings=False)
    return dict(payload) if isinstance(payload, Mapping) else {"value": payload}


def _final_message(events: list[AgentEvent]) -> str | None:
    messages = [
        e.item.text for e in events if e.kind is EventKind.ITEM_COMPLETED and e.item and e.item.kind is ItemKind.MESSAGE
    ]
    return messages[-1] if messages else None
