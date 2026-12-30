"""What Codex actually exposed to the model, read back from its session file.

Codex records each thread in ``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<time>-<thread>.jsonl``,
including the tool list it sent with the first request. Reading it back shows
the real toolset, so a tool that a newer Codex adds by default shows up as
*unexpected* instead of going unnoticed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from merlin.agent.codex.tools import SWITCHES, Toolset


def find_session_file(codex_home: Path, thread_id: str) -> Path | None:
    """Codex keeps each thread in ``sessions/YYYY/MM/DD/rollout-<time>-<thread id>.jsonl``."""
    matches = sorted((codex_home / "sessions").glob(f"*/*/*/rollout-*-{thread_id}.jsonl"))
    return matches[-1] if matches else None


def observe(session_file: Path, toolset: Toolset) -> dict[str, Any] | None:
    """Tools and skills the model was given in this thread, and any a switch should have removed.

    Returns None when the session file holds no tool list (older Codex versions).
    """
    tools: list[str] | None = None
    skills: list[str] = []
    for line in session_file.read_text().splitlines():
        try:
            payload = json.loads(line).get("payload") or {}
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("type") == "additional_tools" and tools is None:
            tools = _tool_names(payload.get("tools") or [])
        elif payload.get("type") == "message" and payload.get("role") == "developer" and not skills:
            text = "".join(c.get("text", "") for c in payload.get("content") or [] if isinstance(c, dict))
            _, _, block = text.partition("<skills_instructions>")
            block = block.partition("</skills_instructions>")[0]
            _, _, listing = block.partition("### Available skills")
            for line in listing.splitlines():
                if line.startswith("- "):
                    name, separator, _ = line[2:].partition(": ")
                    if separator and name and all(ch.isalnum() or ch in "_:.-" for ch in name):
                        skills.append(name)
    if tools is None:
        return None
    off = [SWITCHES[n] for n in SWITCHES if n not in toolset.enable]
    unexpected = sorted({t for t in tools for s in off for m in s.markers if m in t})
    return {"tools": tools, "skills": skills, "unexpected": unexpected}


def _tool_names(specs: list[dict[str, Any]], prefix: str = "") -> list[str]:
    """Flatten Codex's tool list. Tools nested in the code-mode ``exec`` tool are listed by name."""
    names: list[str] = []
    for spec in specs:
        if spec.get("type") == "namespace":
            names += _tool_names(spec.get("tools") or [], prefix + str(spec.get("name")) + ".")
            continue
        name = prefix + str(spec.get("name") or spec.get("type"))
        names.append(name)
        for line in (spec.get("description") or "").splitlines():
            if line.startswith("### `"):
                tool, closing, _ = line[5:].partition("`")
                if closing and tool:
                    names.append(f"{name}/{tool}")
    return names
