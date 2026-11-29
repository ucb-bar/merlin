"""Every tool an agent can be granted, discovered from the modules in this package.

Adding a tool means adding one module here that defines ``TOOLS = (ToolSpec(...),)``;
deleting the module removes it. Levels (:mod:`merlin.agent.experiments`) and the
``--with`` / ``--without`` flags refer to tools by name only, so a tool is never
described in two places.

:func:`toolset` turns a granted set into the Codex toolset of one session: Codex
switches, workspace skills, and one ``merlin`` MCP server (``broker.py``) serving
the granted Merlin actions from outside the sandbox.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from merlin.agent.codex.tools import McpServer, Toolset, skill_name
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

BROKER_SERVER = "merlin"
_NOT_TOOLS = {"base", "broker"}


def _discover() -> dict[str, ToolSpec]:
    tools: dict[str, ToolSpec] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if info.name in _NOT_TOOLS:
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        for tool in getattr(module, "TOOLS", ()):
            if tool.name in tools:
                raise ValueError(f"tool {tool.name!r} is defined twice (second time in {module.__name__})")
            tools[tool.name] = tool
    return tools


TOOLS: dict[str, ToolSpec] = _discover()


def skill_tool(skill_dir: Path) -> ToolSpec:
    """A task-provided skill as a tool, named by its SKILL.md, so it can be ablated like any other."""
    return ToolSpec(
        name=skill_name(skill_dir), summary=f"skill in {skill_dir}", transport=Transport.SKILL, skill_dir=skill_dir
    )


def unavailable(tool: ToolSpec) -> str | None:
    """Why this tool cannot be served in this Python environment, or None if it can."""
    if tool.transport is Transport.BROKER:
        try:
            importlib.import_module(tool.module)
        except ImportError as exc:
            return f"tool {tool.name} needs {exc.name or exc}, which {sys.executable} cannot import"
    if tool.transport is Transport.SKILL:
        try:
            skill_name(tool.skill_dir)
        except ValueError as exc:
            return str(exc)
    return None


@dataclass(frozen=True)
class BrokerLaunch:
    """How the Merlin broker is started for one session. It runs outside the sandbox."""

    workspace: Path
    deny: tuple[Path, ...]
    log: Path
    python: str = sys.executable
    design: Path | None = None

    def server(self, tools: Sequence[ToolSpec]) -> McpServer:
        command = [self.python, "-m", "merlin.agent.nodes.tools.broker", "--workspace", str(self.workspace)]
        command += ["--tools", ",".join(t.name for t in tools), "--log", str(self.log)]
        for path in self.deny:
            command += ["--deny", str(path)]
        src = Path(importlib.import_module("merlin").__file__).resolve().parents[1]
        env = {"PYTHONPATH": str(src)}
        if self.design is not None:
            env["MERLIN_OOT_DESIGN"] = str(self.design)
        return McpServer(
            name=BROKER_SERVER,
            command=tuple(command),
            env=env,
            cwd=self.workspace,
            tools=tuple(a.name for t in tools for a in t.actions),
            timeout_s=600.0,
        )


def toolset(tools: Iterable[ToolSpec], broker: BrokerLaunch | None) -> Toolset:
    tools = list(tools)
    served = [t for t in tools if t.transport is Transport.BROKER]
    if served and broker is None:
        raise ValueError("broker tools were granted but no broker launch was given")
    return Toolset(
        enable=frozenset(t.switch for t in tools if t.transport is Transport.CODEX),
        skills=tuple(t.skill_dir for t in tools if t.transport is Transport.SKILL),
        mcp=(broker.server(served),) if served else (),
    )


__all__ = [
    "TOOLS",
    "Action",
    "BrokerLaunch",
    "Param",
    "ToolSpec",
    "Transport",
    "skill_tool",
    "toolset",
    "unavailable",
]
