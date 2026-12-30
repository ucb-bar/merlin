"""Per-turn evidence on disk, written as it arrives.

Each turn keeps two JSONL files: ``events.raw.jsonl`` holds every line exactly as
Codex sent it, stamped with its arrival time, and ``events.jsonl`` holds the
normalized :class:`AgentEvent` form. The raw line is written before it is
interpreted, so a crash, timeout or kill still leaves the evidence and the
token counts behind.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from merlin.agent.codex.events import AgentEvent

OUTPUT_CAP = 20_000


def clip(text: str, cap: int = OUTPUT_CAP) -> str:
    """Bound recorded text but keep both ends: summaries usually come last."""
    if len(text) <= cap:
        return text
    head = cap * 2 // 3
    tail = cap - head
    return f"{text[:head]}\n...[{len(text) - head - tail} chars elided]...\n{text[-tail:]}"


class TurnRecorder:
    def __init__(self, turn_dir: Path):
        turn_dir.mkdir(parents=True, exist_ok=True)
        self.dir = turn_dir
        self._raw = open(turn_dir / "events.raw.jsonl", "a", encoding="utf-8")
        self._events = open(turn_dir / "events.jsonl", "a", encoding="utf-8")
        self._seq = 0

    def raw(self, payload: Any) -> None:
        self._seq += 1
        line = {"seq": self._seq, "t": time.time()}
        line["event" if not isinstance(payload, str) else "unparsed"] = payload
        self._raw.write(json.dumps(line, default=str) + "\n")
        self._raw.flush()

    def event(self, event: AgentEvent) -> None:
        record = event.to_json()
        item = record.get("item")
        if item and "output" in item:
            item["output"] = clip(item["output"])
        self._events.write(json.dumps({"seq": self._seq, **record}) + "\n")
        self._events.flush()

    def close(self) -> None:
        for f in (self._raw, self._events):
            try:
                f.close()
            except OSError:
                pass

    def __enter__(self) -> TurnRecorder:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)
