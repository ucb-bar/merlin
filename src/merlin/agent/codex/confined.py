"""Ask the sandbox of an agent's commands which paths it refuses. The question comes from Merlin, never from a model."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from merlin.agent.codex.overrides import cli_flags, sandbox_entries
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.turn import Runner
from merlin.agent.codex.version import binary

TIMEOUT_S = 600

# A sandbox can also put an empty file or directory in the place of a hidden one.
READ = """import os, sys
for p in sys.argv[1:]:
    try:
        shown = os.listdir(p) if os.path.isdir(p) else open(p, "rb").read(1)
        print("READABLE" if shown else "EMPTY", p)
    except OSError as exc:
        print(type(exc).__name__, p)
"""
_REFUSED = ("EMPTY", "PermissionError", "FileNotFoundError", "NotADirectoryError")


def results(output: str) -> dict[str, str]:
    """What ``READ`` found, by path."""
    return dict(reversed(line.split(" ", 1)) for line in output.splitlines() if " " in line)


def refused(runner: Runner, paths: Sequence[str]) -> set[str]:
    """The paths that a command of this runner's agent cannot read."""
    found = results(runner.confined([sys.executable, "-I", "-S", "-c", READ, *paths]))
    return {p for p in paths if found.get(p) in _REFUSED}


def codex_confined(settings: CodexSettings, workspace: Path, argv: Sequence[str]) -> subprocess.CompletedProcess:
    """Run ``argv`` in the sandbox that Codex gives the agent's commands under ``settings``."""
    return subprocess.run([*binary(settings), "sandbox", *cli_flags(sandbox_entries(settings)), "--", *argv],
                          cwd=workspace, capture_output=True, text=True, timeout=TIMEOUT_S)  # fmt: skip
