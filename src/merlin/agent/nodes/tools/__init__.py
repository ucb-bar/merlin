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
import os
import pkgutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from merlin.agent.codex.tools import McpServer, Toolset, skill_name
from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.common import cache, cpu_pool, paths

BROKER_SERVER = "merlin"
# Codex can start the stdio server with a reduced parent environment. Preserve
# the selected build and simulator paths for broker-side compilation.
_RUNTIME_TOOL_ENV = (
    "RISCV",
    "MERLIN_EXT_CHIPYARD",
    "MERLIN_EXT_SPIKE_TIMING",
    "MERLIN_MLIR_INSTALL",
    "MERLIN_CLANG_INSTALL",
    "MERLIN_MLIR_OPT",
    "MERLIN_MLIR_TRANSLATE",
    "MERLIN_CLANG",
    "LLVM_BIN",
)
_NOT_TOOLS = {"base", "broker", "jobs"}


def _runtime_env(design: Path | None) -> dict[str, str]:
    from merlin.oot import designs
    from merlin.oot.engines import declarations

    values = {name: value for name in _RUNTIME_TOOL_ENV if (value := paths.env(name))}
    if design is None:
        return values
    directory = design.parent if design.name == "spec" else design
    for level in declarations.levels(directory / declarations.SIMS):
        for option in level.options:
            for name in option.variables():
                if value := designs.env(name, directory):
                    values[name] = value
    return values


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


def unbindable(tool: str, param: str) -> str | None:
    """Why a run cannot bind ``tool``'s parameter ``param`` (``task.tool_inputs``), or None if it can."""
    spec = TOOLS.get(tool)
    if spec is None or spec.transport is not Transport.BROKER:
        return f"task.tool_inputs {tool}.{param}: {tool!r} is not a Merlin broker tool"
    if param not in spec.bindable():
        known = ", ".join(sorted(spec.bindable())) or "none"
        return f"task.tool_inputs {tool}.{param}: {tool} has no input {param!r} (inputs: {known})"
    return None


@dataclass(frozen=True)
class BrokerLaunch:
    """How the Merlin broker is started for one session. It runs outside the sandbox.

    ``bindings`` (tool -> parameter -> path) are the inputs the run supplies; only those of the
    tools being served reach the broker.
    """

    workspace: Path
    deny: tuple[Path, ...]
    log: Path
    python: str = sys.executable
    design: Path | None = None
    bindings: Mapping[str, Mapping[str, Path]] = field(default_factory=dict)
    # Background jobs (oot_run with wait=false) the session runs at once (codex.jobs).
    jobs: int = 2
    author_lowering: bool = False
    compiler_profile: str | None = None
    exclude_hw_ctrl: bool = False
    prioritize_checks: bool = False
    progress: Path | None = None
    team_slot: Path | None = None

    def server(self, tools: Sequence[ToolSpec]) -> McpServer:
        command = [self.python, "-m", "merlin.agent.nodes.tools.broker", "--workspace", str(self.workspace)]
        command += ["--tools", ",".join(t.name for t in tools), "--log", str(self.log), "--jobs", str(self.jobs)]
        if self.team_slot and any(t.name == "development" for t in tools):
            command += ["--team-slot", str(self.team_slot)]
        for path in self.deny:
            command += ["--deny", str(path)]
        for tool in tools:
            for param, path in sorted(self.bindings.get(tool.name, {}).items()):
                command += ["--bind", f"{tool.name}.{param}={path}"]
        src = Path(importlib.import_module("merlin").__file__).resolve().parents[1]
        env = {**cache.env(), "PYTHONPATH": str(src), **cpu.env(
            cpu_pool.AGENT if self.prioritize_checks else cpu_pool.CHECK,
        )}
        for name in (cpu_pool.CPUS_ENV, cpu_pool.POOL_ENV):
            if name in os.environ:
                env[name] = os.environ[name]
        if self.progress is not None:
            env["MERLIN_DEVELOPMENT_PROGRESS"] = str(self.progress)
        if any(tool.name in {"oot", "development", "lower", "schedule"} for tool in tools):
            env.update(_runtime_env(self.design))
        if self.design is not None:
            env["MERLIN_OOT_DESIGN"] = str(self.design)
        if self.author_lowering:
            env["MERLIN_AGENT_AUTHORS_LOWERING"] = "1"
        from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

        env[EXCLUDE_HW_CTRL] = str(int(self.exclude_hw_ctrl))
        if self.compiler_profile:
            env["MERLIN_COMPILER_PROFILE"] = self.compiler_profile
        return McpServer(
            name=BROKER_SERVER,
            command=tuple(command),
            env=cpu_pool.child_env(env),
            cwd=self.workspace,
            tools=tuple(a.name for t in tools for a in t.served(
                set(self.bindings.get(t.name, {})) | ({"_team"} if self.team_slot else set())
            )),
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
    "unbindable",
]
