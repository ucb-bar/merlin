"""Helper threads a turn spawned, read back from Codex's session files.

With ``codex.helpers`` above 0 the agent can start helper sub-agents (``spawn_agent``).
Neither front end accounts for them: ``codex exec --json`` reports the lead thread's
usage only and does not even show the spawn. Each helper keeps its own session file,
``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<time>-<thread>.jsonl``, whose first line
(``session_meta``) names its ``parent_thread_id``. The file starts with a copy of the
parent's history; the helper's own records begin at ``subagent_history_start_ordinal``.

Checked against codex-cli 0.167.1 (and a 0.162.0 capture): token totals are per thread
(``event_msg`` ``token_count``), tool calls appear as ``item_completed`` events, and a
spawn is a ``spawn_agent`` ``function_call`` in the spawning thread's file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from merlin.agent.codex.events import Item, ItemKind, Usage, count_tool_calls, normalize_item
from merlin.agent.codex.session import find_session_file
from merlin.agent.codex.turn import TurnOutcome


@dataclass
class Helpers:
    """What the helpers of one lead thread did since a point in time."""

    threads: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    tool_calls: dict[str, int] = field(default_factory=dict)
    # False when a spawned helper was not found or its usage could not be read.
    complete: bool = True


def add_helpers(outcome: TurnOutcome, codex_home: Path, since: float) -> None:
    """Add what the helpers of ``outcome``'s thread did since ``since`` (epoch seconds) to it.

    Usage stays a lower bound (``usage_complete = False``) when a helper's spend is unknown.
    """
    if not outcome.thread_id:
        return  # the turn never started a thread, so it spawned nothing
    found = collect(codex_home, outcome.thread_id, since)
    outcome.helper_threads = len(found.threads)
    # The session files hold every spawn; the events may hold the lead's own too, so take the larger count.
    spawns = max(outcome.tool_calls.get("spawn_agent", 0), found.tool_calls.pop("spawn_agent", 0))
    for name, n in found.tool_calls.items():
        outcome.tool_calls[name] = outcome.tool_calls.get(name, 0) + n
    if spawns:
        outcome.tool_calls["spawn_agent"] = spawns
    if outcome.usage is not None:
        outcome.usage = outcome.usage + found.usage
    outcome.usage_complete = outcome.usage_complete and found.complete


def collect(codex_home: Path, lead: str, since: float) -> Helpers:
    """Usage and tool calls of every helper (and helper of a helper) of ``lead`` since ``since``.

    Only this window counts, so a helper that lives across turns is charged to each turn
    for what it spent in it. Spawns and helper calls are counted in ``tool_calls``.
    """
    out = Helpers()
    lead_file = find_session_file(codex_home, lead)
    if lead_file is None:
        out.complete = False
        return out
    children = _children(codex_home, since)
    spawned = 0
    queue = [(lead, lead_file)]
    while queue:
        thread, path = queue.pop(0)
        try:
            records = _own_records(path)
        except OSError:
            out.complete = False
            continue
        recent = [r for r in records if _time(r) >= since]
        spawned += sum(1 for r in recent if _is_spawn(r))
        if thread != lead:  # the lead's own calls are in the turn's events
            count_tool_calls(_items(recent), out.tool_calls)
            usage = _usage(records, since)
            if usage is None:
                out.complete = False
            else:
                out.usage = out.usage + usage
        for child, child_path in children.get(thread, []):
            out.threads.append(child)
            queue.append((child, child_path))
    if spawned:
        out.tool_calls["spawn_agent"] = spawned
    if spawned > len(out.threads):
        out.complete = False
    return out


def _children(codex_home: Path, since: float) -> dict[str, list[tuple[str, Path]]]:
    """Helper threads written to since ``since``, grouped by parent thread id."""
    found: dict[str, list[tuple[str, Path]]] = {}
    for path in sorted((codex_home / "sessions").glob("*/*/*/rollout-*.jsonl")):
        try:
            if path.stat().st_mtime < since:
                continue
            with path.open(encoding="utf-8") as f:
                meta = (json.loads(f.readline()) or {}).get("payload") or {}
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        parent = meta.get("parent_thread_id")
        if parent and meta.get("id"):
            found.setdefault(str(parent), []).append((str(meta["id"]), path))
    return found


def _own_records(path: Path) -> list[dict[str, Any]]:
    """The thread's own records: a helper's file begins with a copy of its parent's history."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line still being written
        if isinstance(record, dict):
            records.append(record)
    meta = {}
    if records and records[0].get("type") == "session_meta":
        meta = records[0].get("payload") or {}
    start = meta.get("subagent_history_start_ordinal")
    if not isinstance(start, int):
        return records
    return [r for r in records if not isinstance(r.get("ordinal"), int) or r["ordinal"] >= start]


def _usage(records: list[dict[str, Any]], since: float) -> Usage | None:
    """Tokens the thread spent since ``since``: its last running total minus the total before."""
    before, last = Usage(), None
    for record in records:
        payload = record.get("payload") or {}
        if record.get("type") != "event_msg" or payload.get("type") != "token_count":
            continue
        total = Usage.from_mapping((payload.get("info") or {}).get("total_token_usage"))
        if total is None:
            continue
        if _time(record) < since:
            before = total
        else:
            last = total
    return None if last is None else last - before


def _items(records: list[dict[str, Any]]) -> list[Item]:
    """Completed items, with session-file item types (``CommandExecution``) read as the SDK's."""
    items = []
    for record in records:
        payload = record.get("payload") or {}
        item = payload.get("item")
        if record.get("type") != "event_msg" or payload.get("type") != "item_completed" or not isinstance(item, dict):
            continue
        raw = str(item.get("type") or "")
        normalized = normalize_item({**item, "type": raw[:1].lower() + raw[1:]})
        # Spawns are counted from the function calls; a collab item would count them twice.
        if normalized.kind is not ItemKind.COLLAB:
            items.append(normalized)
    return items


def _is_spawn(record: dict[str, Any]) -> bool:
    payload = record.get("payload") or {}
    return payload.get("type") == "function_call" and payload.get("name") == "spawn_agent"


def _time(record: dict[str, Any]) -> float:
    """A record's timestamp in epoch seconds; records without one sort first."""
    stamp = record.get("timestamp")
    if not isinstance(stamp, str):
        return float("-inf")
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("-inf")
