"""Recover metered lead usage across interrupted Codex CLI turns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from merlin.agent.codex.events import Usage
from merlin.agent.codex.session import find_session_file


@dataclass(frozen=True)
class MeteredTurn:
    started_at: float
    ended_at: float
    usage: Usage | None
    total: Usage | None
    completed: bool
    responses: tuple[tuple[float, Usage], ...] = ()
    reconciled: bool = False


def _matches(raw: dict, usage: Usage) -> bool:
    """Compare every published category, including the inclusive total."""
    fields = {**usage.to_dict(), "total_tokens": usage.total_tokens}
    return all(type(raw.get(k)) is int and raw[k] == v for k, v in fields.items())


def metered_turns(home: Path, thread: str) -> list[MeteredTurn]:
    """Read counters only for a named lead. Never charge copied parent history.

    A cumulative counter can be repeated. Subtract once per closed turn, retaining
    a missing reading as unknown. Ignore any turn still in progress.
    """
    if not thread or not all(c.isalnum() or c == "-" for c in thread):
        return []
    path = find_session_file(home, thread)
    if path is None:
        return []
    try:
        with path.open(encoding="utf-8") as stream:
            meta = json.loads(next(stream))
            header = meta.get("payload") or {}
            if (
                meta.get("type") != "session_meta"
                or header.get("id") != thread
                or header.get("parent_thread_id")
                or header.get("subagent_history_start_ordinal") is not None
            ):
                return []
            turns = []
            active = None
            previous = Usage()
            for line in stream:
                if not line.endswith("\n"):
                    break
                if '"event_msg"' not in line:
                    continue
                record = json.loads(line)
                if record.get("type") != "event_msg":
                    continue
                event = record["payload"]
                kind = event["type"]
                if kind == "task_started":
                    if active is not None:
                        return []
                    active = event["turn_id"]
                    start = datetime.fromisoformat(record["timestamp"]).timestamp()
                    latest = None
                    responses = []
                    reconciled = True
                elif kind == "token_count" and active is not None:
                    info = event.get("info") or {}
                    total = info.get("total_token_usage") or {}
                    reading = Usage.from_mapping(total)
                    if reading is None:
                        continue
                    prior = latest or previous
                    if any(getattr(reading, key) < value for key, value in prior.to_dict().items()):
                        return []
                    if reading != prior:
                        delta = reading - prior
                        last = info.get("last_token_usage") or {}
                        reconciled &= _matches(last, delta)
                        responses.append((datetime.fromisoformat(record["timestamp"]).timestamp(), delta))
                    reconciled &= _matches(total, reading)
                    latest = reading
                elif kind in {"turn_aborted", "task_complete"} and active is not None:
                    if event["turn_id"] != active:
                        return []
                    end = datetime.fromisoformat(record["timestamp"]).timestamp()
                    # A repeated terminal reading explicitly records zero additional
                    # tokens. An absent reading cannot establish that.
                    confirmed = latest is not None and reconciled
                    delta = latest - previous if latest and (latest != previous or confirmed) else None
                    turns.append(MeteredTurn(start, end, delta, latest, kind == "task_complete",
                                             tuple(responses), confirmed))
                    previous = latest or previous
                    active = None
            return turns
    except (OSError, StopIteration, KeyError, ValueError, TypeError, AttributeError):
        # Diagnostic recovery must never abort authoring.
        return []


def reconcile_rounds(home: Path, state: dict) -> dict[int, MeteredTurn]:
    """Match only unambiguous, ordered lead turns in one worker's session.

    Keep helper-inclusive totals from the original receipts. A new turn may
    have finished while the worker is still waiting for a grade.
    """
    groups = {}
    for row in state["rounds"]:
        if thread := row.get("thread_id"):
            groups.setdefault(thread, []).append(row)
    matched = {}
    for thread, rows in groups.items():
        if any(row.get("helper_threads") for row in rows):
            continue
        readings = metered_turns(home, thread)
        if len(readings) != len(rows) or not readings:
            continue
        if readings[0].started_at < state.get("started_at", 0):
            continue
        if any(
            (row.get("turn_status") == "completed") != reading.completed
            or (row.get("usage") and Usage.from_mapping(row["usage"]) != reading.usage)
            for row, reading in zip(rows, readings, strict=True)
        ):
            continue
        for row, reading in zip(rows, readings, strict=True):
            matched[row["index"]] = reading
    return matched


def saved_reading(worker: Path, row: dict, *, overrun: int = 0) -> MeteredTurn | None:
    """Read one lead-only receipt. Missing or ambiguous evidence stays unknown."""
    if row.get("helper_threads") or not row.get("thread_id"):
        return None
    suffix = "" if not overrun else ".overrun" if overrun == 1 else f".overrun-{overrun}"
    directory = worker / "rounds" / f"{row['index']:03d}{suffix}"
    files = list(directory.glob("*/attempt-*/meter.json"))
    if len(files) != 1:
        return None
    try:
        data = json.loads(files[0].read_text())
        if data["thread"] != row["thread_id"] or not data["reconciled"]:
            return None
        usage = Usage.from_mapping(data["usage"])
        if usage is None or usage != Usage.from_mapping(row.get("usage")):
            return None
        responses = tuple((event["timestamp"], Usage.from_mapping(event)) for event in data["responses"])
        if any(delta is None for _, delta in responses):
            return None
        if sum((delta for _, delta in responses), Usage()) != usage:
            return None
        return MeteredTurn(data["started_at"], data["ended_at"], usage, None, data["completed"], responses, True)
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None
