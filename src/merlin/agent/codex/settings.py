"""How each Codex turn is launched: front end, model, sandbox, tools.

The ``codex`` and ``tools`` sections of a run config are read here, so any
caller that drives Codex validates the same settings the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.agent.codex.tools import SWITCHES, McpServer, Toolset, skill_name
from merlin.common.text import portable_name

RUNNERS = ("exec", "sdk", "claude")
SANDBOXES = ("read-only", "workspace-write")
THREAD_MODES = ("continue", "fresh")
EFFORTS = ("minimal", "low", "medium", "high", "xhigh")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class CodexSettings:
    """How each agent turn is launched.

    ``thread="continue"`` resumes one Codex thread across turns, so each prompt is
    an exact extension of the last and the prompt cache keeps hitting.
    ``thread="fresh"`` starts a new thread per turn. A continued thread is dropped
    when any field in :meth:`fingerprint` changes, because Codex cannot change
    those mid-thread without invalidating the cached prefix.
    """

    runner: str = "exec"
    command: tuple[str, ...] = ("codex",)
    model: str | None = None
    effort: str | None = None
    sandbox: str = "workspace-write"
    network: bool = False
    deny_read: tuple[Path, ...] = ()
    # What the run hands its author outside the workspace to read and not change, and the folder for its commands'
    # temporary files.
    read: tuple[Path, ...] = ()
    temp: Path | None = None
    thread: str = "continue"
    ignore_user_config: bool = False
    config_overrides: tuple[str, ...] = ()
    tools: Toolset = field(default_factory=Toolset)
    # Codex helper sub-agents (spawn_agent) the agent may run at once; 0 turns the feature off.
    helpers: int = 3
    # Background tool jobs (oot_run with wait=false) one session runs at once; later ones queue.
    jobs: int = 2
    # The Codex CLI version runs must use, e.g. "0.167.1"; None accepts any.
    cli_version: str | None = None

    def fingerprint(self) -> dict[str, Any]:
        return {
            "runner": self.runner,
            "model": self.model,
            "effort": self.effort,
            "sandbox": self.sandbox,
            "network": self.network,
            "deny_read": [str(p) for p in self.deny_read],
            "read": [str(p) for p in self.read],
            "config_overrides": list(self.config_overrides),
            "tools": self.tools.fingerprint(),
            "helpers": self.helpers,
        }

    def validate(self) -> None:
        _one_of("codex.runner", self.runner, RUNNERS)
        _one_of("codex.sandbox", self.sandbox, SANDBOXES)
        _one_of("codex.thread", self.thread, THREAD_MODES)
        if self.effort is not None:
            _one_of("codex.effort", self.effort, EFFORTS)
        if not self.command:
            raise ConfigError("codex.command must not be empty")
        if isinstance(self.helpers, bool) or not isinstance(self.helpers, int) or self.helpers < 0:
            raise ConfigError(f"codex.helpers={self.helpers!r}; expected a whole number, 0 for none")
        if isinstance(self.jobs, bool) or not isinstance(self.jobs, int) or self.jobs < 1:
            raise ConfigError(f"codex.jobs={self.jobs!r}; expected a whole number of at least 1")
        if self.cli_version is not None and not isinstance(self.cli_version, str):
            raise ConfigError(f'codex.cli_version={self.cli_version!r}; expected a version string such as "0.167.1"')
        _validate_tools(self.tools, self.deny_read)

    @classmethod
    def from_dict(
        cls, codex: Mapping[str, Any], tools: Mapping[str, Any], resolve: Callable[[str], Path]
    ) -> CodexSettings:
        """Build settings from a config's ``codex`` and ``tools`` sections; ``resolve`` makes paths absolute."""
        return cls(
            runner=str(codex.get("runner", "exec")),
            command=tuple(str(a) for a in codex.get("command", ("codex",))),
            model=codex.get("model"),
            effort=codex.get("effort"),
            sandbox=str(codex.get("sandbox", "workspace-write")),
            network=bool(codex.get("network", False)),
            deny_read=tuple(resolve(p) for p in codex.get("deny_read", ())),
            thread=str(codex.get("thread", "continue")),
            ignore_user_config=bool(codex.get("ignore_user_config", False)),
            config_overrides=tuple(str(o) for o in codex.get("config_overrides", ())),
            helpers=codex.get("helpers", cls.helpers),
            jobs=codex.get("jobs", cls.jobs),
            cli_version=codex.get("cli_version"),
            tools=Toolset(
                enable=frozenset(str(n) for n in tools.get("enable", ())),
                skills=tuple(resolve(p) for p in tools.get("skills", ())),
                mcp=tuple(
                    McpServer(
                        name=str(name),
                        command=tuple(str(a) for a in spec.get("command", ())),
                        env={str(k): str(v) for k, v in spec.get("env", {}).items()},
                        cwd=resolve(spec["cwd"]) if spec.get("cwd") is not None else None,
                        tools=tuple(str(t) for t in spec.get("tools", ())),
                        timeout_s=float(spec.get("timeout_s", 120)),
                        startup_timeout_s=float(spec.get("startup_timeout_s", 30)),
                    )
                    for name, spec in tools.get("mcp", {}).items()
                ),
            ),
        )


def _validate_tools(tools: Toolset, deny_read: tuple[Path, ...]) -> None:
    unknown = sorted(tools.enable - set(SWITCHES))
    if unknown:
        raise ConfigError(f"unknown tools.enable entries {unknown}; known: {', '.join(SWITCHES)}")
    names = []
    for skill in tools.skills:
        try:
            names.append(skill_name(skill))
        except ValueError as exc:
            raise ConfigError(f"tools.skills: {exc}") from exc
    if len(set(names)) != len(names):
        raise ConfigError(f"tools.skills has duplicate skill names: {names}")
    for server in tools.mcp:
        if not server.name or portable_name(server.name, extra="_-", replacement="") != server.name:
            raise ConfigError(f"tools.mcp name {server.name!r} may use only letters, digits, '_' and '-'")
        if not server.command:
            raise ConfigError(f"tools.mcp.{server.name}.command must not be empty")
        # MCP servers run outside the sandbox; at least keep them from starting in a hidden directory.
        if server.cwd is not None and any(inside(server.cwd.resolve(), p.resolve()) for p in deny_read):
            raise ConfigError(f"tools.mcp.{server.name} runs inside a deny_read path")


def _one_of(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{name}={value!r}; expected one of {', '.join(allowed)}")


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents
