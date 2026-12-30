"""Agent front ends. Each takes a :class:`TurnRequest` and returns a :class:`TurnOutcome`.

``exec``  the Codex CLI, one ``codex exec --json`` process per turn
``sdk``   the Codex Python SDK, one ``codex app-server`` for the whole run
``claude``  Claude Code, one ``claude -p`` process per turn
"""

from __future__ import annotations

from pathlib import Path

from merlin.agent.codex import version
from merlin.agent.codex.settings import RUNNERS, CodexSettings
from merlin.agent.codex.turn import Runner


def create_runner(settings: CodexSettings, workspace: Path, instructions: str) -> Runner:
    """A runner for ``settings.runner``. ``instructions`` become the agent's developer instructions.

    The runner's ``cli_version`` is the version of the CLI it launches; a
    ``settings.cli_version`` pin that does not match raises ConfigError.
    """
    if settings.runner not in RUNNERS:
        raise ValueError(f"unknown runner {settings.runner!r}")
    cli_version = version.check(settings)
    if settings.runner == "exec":
        from merlin.agent.codex.runners.exec import CodexExecRunner

        return CodexExecRunner(settings, workspace, instructions, cli_version)
    if settings.runner == "claude":
        from merlin.agent.codex.runners.claude import ClaudeRunner

        return ClaudeRunner(settings, workspace, instructions, cli_version)
    from merlin.agent.codex.runners.sdk import CodexSdkRunner

    return CodexSdkRunner(settings, workspace, instructions, cli_version)


__all__ = ["create_runner"]
