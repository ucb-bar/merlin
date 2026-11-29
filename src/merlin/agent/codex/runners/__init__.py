"""Codex front ends. Both take a :class:`TurnRequest` and return a :class:`TurnOutcome`.

``exec``  the Codex CLI, one ``codex exec --json`` process per turn
``sdk``   the Codex Python SDK, one ``codex app-server`` for the whole run
"""

from __future__ import annotations

from pathlib import Path

from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.turn import Runner


def create_runner(settings: CodexSettings, workspace: Path, instructions: str) -> Runner:
    """A runner for ``settings.runner``. ``instructions`` become Codex's developer instructions."""
    if settings.runner == "exec":
        from merlin.agent.codex.runners.exec import CodexExecRunner

        return CodexExecRunner(settings, workspace, instructions)
    if settings.runner == "sdk":
        from merlin.agent.codex.runners.sdk import CodexSdkRunner

        return CodexSdkRunner(settings, workspace, instructions)
    raise ValueError(f"unknown runner {settings.runner!r}")


__all__ = ["create_runner"]
