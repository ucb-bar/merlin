"""Subagents: the roles the architect can staff, and the Codex session each one runs in.

A :class:`Subagent` is a role definition: the shape of its final reply, its
sandbox, and whether it receives the experiment's tool grant. What it is told is
in :mod:`merlin.agent.prompts` (``roles/<role>.md`` plus the shared files). A
:class:`Session` is one role's live Codex connection in a run: a runner, a thread
and that thread's token total. Each role gets its own session, so roles never
share a thread or a prompt cache.

Adding a role means writing ``prompts/roles/<role>.md``, defining a
:class:`Subagent` here and adding it to ``ROLES``; a loop names the roles its steps use.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from merlin.agent import prompts
from merlin.agent.codex import CodexSettings, Runner, Toolset, TurnOutcome, TurnRequest, Usage
from merlin.agent.codex.tools import SKILLS_DIR
from merlin.agent.nodes.tools import ToolSpec, Transport

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["continue", "done", "blocked"],
            "description": "continue: more work planned; done: believes the task is solved; blocked: cannot proceed.",
        },
        "summary": {"type": "string", "description": "What changed this turn and why."},
        "next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "summary", "next_steps"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "summary": {"type": "string", "description": "The review in two or three sentences."},
        "findings": {"type": "array", "items": {"type": "string"}, "description": "Concrete problems to fix."},
    },
    "required": ["verdict", "summary", "findings"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Subagent:
    """A role. What it is told lives in ``prompts/roles/<role>.md``."""

    role: str
    summary: str
    output_schema: dict[str, Any]
    sandbox: str = "workspace-write"
    # True: the session receives the experiment's tool grant. False: shell only.
    granted_tools: bool = True

    def instructions(
        self, task_instructions: str, tools: Sequence[ToolSpec] = (), bound: Mapping[str, Collection[str]] = {}
    ) -> str:
        """Developer instructions: harness rules, this role, the granted tools, the task's own instructions.

        ``bound`` names, per tool, the parameters the run supplies (``task.tool_inputs``).
        They stay fixed for the whole run, so they sit in the cached prompt prefix.
        """
        parts = [prompts.text("developer/harness"), prompts.text(f"roles/{self.role}")]
        if self.granted_tools and tools:
            parts.append(prompts.render("developer/tools", tools=tools_section(tools, bound)))
        if task_instructions.strip():
            parts.append("# Task instructions\n\n" + task_instructions.strip())
        return "\n\n".join(parts) + "\n"

    def settings(self, base: CodexSettings, toolset: Toolset) -> CodexSettings:
        return replace(base, sandbox=self.sandbox, tools=toolset if self.granted_tools else Toolset())


def tools_section(tools: Sequence[ToolSpec], bound: Mapping[str, Collection[str]] = {}) -> str:
    """One entry per granted tool: its guide from ``prompts/tools/``, or else its summary and actions.

    A tool whose inputs the run supplies says so, and uses its ``tools/bound/`` guide when it has one.
    """
    entries = []
    for tool in tools:
        if tool.transport is Transport.SKILL:
            body = f"A skill provided with this task; its instructions are in `{SKILLS_DIR / tool.name}/SKILL.md`."
        elif tool.transport is Transport.CODEX:
            body = (
                prompts.tool_guide(tool.name) or f"Codex's built-in `{tool.name}` capability is enabled for this run."
            )
        else:
            supplied = sorted(bound.get(tool.name, ()))
            body = prompts.tool_guide(tool.name, bool(supplied)) or "\n".join(
                [tool.summary, *(f"- `{a.name}`: {a.summary}" for a in tool.served(supplied))]
            )
            if supplied:
                params = " and ".join(", ".join(f"`{p}`" for p in supplied).rsplit(", ", 1))
                body += "\n\n" + prompts.render("tools/_bound", params=params, tool=tool.name)
        entries.append(f"## {tool.name}\n\n{body}")
    if any(t.transport is Transport.BROKER for t in tools):
        entries.append(prompts.text("tools/_paths"))
    return "\n\n".join(entries)


AUTHOR = Subagent(
    role="author",
    summary="edits the workspace to solve the task",
    output_schema=REPORT_SCHEMA,
)

REVIEWER = Subagent(
    role="reviewer",
    summary="reads the workspace after a graded round and lists problems for the author",
    output_schema=REVIEW_SCHEMA,
    sandbox="read-only",
    granted_tools=False,
)

ROLES: dict[str, Subagent] = {s.role: s for s in (AUTHOR, REVIEWER)}


def parse_reply(text: str | None) -> dict[str, Any] | None:
    """A subagent's final message as a JSON object, or None if it is not one."""
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


@dataclass
class Session:
    """One subagent's Codex connection in a run.

    ``record`` is the role's entry in the run state (thread id and token total),
    updated in place so a checkpoint captures it.
    """

    subagent: Subagent
    runner: Runner
    record: dict[str, Any] = field(default_factory=dict)
    continue_thread: bool = True
    # The tools this session was given, to compare with what Codex actually exposed.
    toolset: Toolset = field(default_factory=Toolset)

    @property
    def thread_id(self) -> str | None:
        return self.record.get("thread_id") if self.continue_thread else None

    def turn(self, prompt: str, turn_dir: Path, timeout_s: float) -> TurnOutcome:
        known = self.record.get("thread_usage")
        usage = Usage(**known) if self.thread_id and known else None
        request = TurnRequest(prompt, self.thread_id, turn_dir, timeout_s, usage, self.subagent.output_schema)
        return self.runner.run_turn(request)

    def keep(self, outcome: TurnOutcome) -> None:
        """After a graded turn: keep the thread for the next turn, unless its context is full."""
        keep = self.continue_thread and not outcome.context_exhausted
        self.record["thread_id"] = outcome.thread_id if keep else None
        total = outcome.thread_usage if keep else None
        self.record["thread_usage"] = total.to_dict() if total else None

    def close(self) -> None:
        self.runner.close()
