"""What a tool is: one :class:`ToolSpec` per tool, whatever route it takes to the agent.

=========  ================================================================  ======================
transport  how the agent reaches it                                         runs
=========  ================================================================  ======================
codex      a Codex capability turned on by a switch (web search, ...)       inside Codex
broker     Merlin actions served by the Merlin MCP broker (``broker.py``)   outside the sandbox
skill      a directory with SKILL.md and scripts, copied into the workspace inside the sandbox
=========  ================================================================  ======================

A broker tool is a set of :class:`Action` s. Each action is one subcommand of a
``merlin`` command group, described by typed :class:`Param` s, so the agent sees
a JSON schema and the broker can check every path before Merlin touches it.

An action marked ``background`` also takes ``wait``: ``false`` makes the broker run it as a
background job and return a job id at once (:mod:`merlin.agent.nodes.tools.jobs`). An action
with ``job`` set (``"status"`` or ``"result"``) runs no command: the broker answers it from its jobs.

A run may *bind* input parameters of a tool (``task.tool_inputs``): the broker supplies
them, they leave the schema the agent sees, and an action that ``produces`` a bound input
is not served, since the run already provides what it would make.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class Transport(str, Enum):
    CODEX = "codex"
    BROKER = "broker"
    SKILL = "skill"

    @property
    def enforced_by(self) -> str:
        """How a grant of this kind is enforced, recorded with every run in ``grant.json``."""
        return _ENFORCEMENT[self]


_ENFORCEMENT = {
    Transport.CODEX: (
        "a Codex config switch; every switch not granted is set off explicitly, and the tool list Codex "
        "actually sent is read back after each thread's first turn (toolsets/<thread>.json)"
    ),
    Transport.BROKER: (
        "served only by the merlin MCP broker outside the sandbox, which lists only the granted actions "
        "(enabled_tools), refuses hidden inputs and outputs outside the workspace, and logs every call; "
        "source access is restricted by the run's sandbox profile"
    ),
    Transport.SKILL: "copied into <workspace>/.agents/skills only when granted; its scripts run inside the sandbox",
}


# Param kinds. "path" is read, "out" is written; both are checked by the broker.
KINDS = ("str", "int", "float", "bool", "path", "out", "list")


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    help: str
    required: bool = False
    # How the value reaches the command line: "--flag" by default, or positional.
    positional: bool = False
    flag: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"param {self.name}: kind {self.kind!r} is not one of {KINDS}")

    @property
    def option(self) -> str:
        return self.flag or "--" + self.name.replace("_", "-")

    def schema(self) -> dict[str, Any]:
        types = {"str": "string", "path": "string", "out": "string", "int": "integer", "float": "number"}
        if self.kind == "bool":
            return {"type": "boolean", "description": self.help}
        if self.kind == "list":
            return {"type": "array", "items": {"type": "string"}, "description": self.help}
        return {"type": types[self.kind], "description": self.help}


WAIT = Param(
    "wait", "bool", "true (default): return the result when done; false: start it as a background job and return "
    "its job id at once, then keep working and collect it with the matching _result action"
)


@dataclass(frozen=True)
class Action:
    """One MCP tool: ``merlin <group> <subcommand> ...`` with typed parameters."""

    name: str
    summary: str
    subcommand: tuple[str, ...]
    params: tuple[Param, ...] = ()
    # The input parameter (of this tool's other actions) whose value this action makes; when the run
    # binds that input, this action is not served.
    produces: str | None = None
    # The broker may run it as a background job (``wait: false``).
    background: bool = False
    # With ``background``: it always runs as a job, so the agent is not offered ``wait``.
    detached: bool = False
    # Answered by the broker from its background jobs ("status" or "result"), not a merlin subcommand.
    job: str | None = None
    # Actions that use evaluator-owned data are served only with these inputs bound.
    requires_bound: tuple[str, ...] = ()
    # A caller may submit only its own checkout, including for background snapshots.
    workspace_repo: bool = False
    # A synchronous action can attach trusted structured evidence to its broker log entry.
    records_evidence: bool = False
    # Optional evaluator inputs stay private even for runs that omit a panel.
    bound_only: tuple[str, ...] = ()

    def input_schema(self, bound: Collection[str] = ()) -> dict[str, Any]:
        """The JSON schema the agent sees; ``bound`` parameters are supplied by the run and left out."""
        params = [p for p in self.params if p.name not in bound and p.name not in self.bound_only]
        properties = {p.name: p.schema() for p in params}
        if self.background and not self.detached:
            properties[WAIT.name] = WAIT.schema()
        return {
            "type": "object",
            "properties": properties,
            "required": [p.name for p in params if p.required],
            "additionalProperties": False,
        }

    def argv(self, arguments: dict[str, Any]) -> list[str]:
        """The command line for these arguments. Raises ValueError on unknown or missing ones."""
        unknown = set(arguments) - {p.name for p in self.params}
        if unknown:
            raise ValueError(f"unknown arguments: {', '.join(sorted(unknown))}")
        argv = list(self.subcommand)
        for p in self.params:
            value = arguments.get(p.name)
            if value is None:
                if p.required:
                    raise ValueError(f"missing required argument {p.name!r}")
                continue
            if p.kind == "bool":
                argv += [p.option] if value else []
            elif p.kind == "list":
                for item in value:
                    argv += [p.option, str(item)]
            elif p.positional:
                argv.append(str(value))
            else:
                argv += [p.option, str(value)]
        return argv


@dataclass(frozen=True)
class ToolSpec:
    """One grantable tool. ``name`` is what levels and ``--with``/``--without`` refer to."""

    name: str
    summary: str
    transport: Transport
    # codex: the switch in merlin.agent.codex.tools.SWITCHES
    switch: str | None = None
    # broker: the merlin command-group module (``register`` or ``configure``) and its actions
    module: str | None = None
    actions: tuple[Action, ...] = ()
    # skill: the directory holding SKILL.md
    skill_dir: Path | None = None

    def served(self, bound: Collection[str] = ()) -> tuple[Action, ...]:
        """The actions served when the run binds ``bound``: all but those that produce a bound input."""
        return tuple(a for a in self.actions if a.produces not in bound and all(k in bound for k in a.requires_bound))

    def bindable(self) -> set[str]:
        """The parameters a run may bind: its actions' inputs (``path``)."""
        return {p.name for a in self.actions for p in a.params if p.kind == "path"}

    def __post_init__(self) -> None:
        field_name = {Transport.CODEX: "switch", Transport.BROKER: "module", Transport.SKILL: "skill_dir"}[
            self.transport
        ]
        if getattr(self, field_name) is None:
            raise ValueError(f"tool {self.name}: a {self.transport.value} tool needs {field_name}")
        if self.transport is Transport.BROKER and not self.actions:
            raise ValueError(f"tool {self.name}: a broker tool needs at least one action")
