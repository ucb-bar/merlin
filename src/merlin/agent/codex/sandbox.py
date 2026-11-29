"""The sandbox for the agent's commands: a Codex permission profile.

A profile replaces ``--sandbox``, which would override it. It extends Codex's
``:workspace`` (or ``:read-only``) profile, denies reads of hidden paths, and
sets network access. Only model-generated commands are confined; Codex itself
and the MCP servers it starts are not.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from merlin.agent.codex.settings import CodexSettings

PERMISSION_PROFILE = "merlin-loop"


def codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def private_codex_files(home: Path) -> list[Path]:
    """Login credentials and earlier transcripts under ``CODEX_HOME``.

    Only these are hidden, not the whole directory: Codex runs its own sandbox
    helper from ``CODEX_HOME/tmp``, and denying that breaks every command.
    """
    names = ["sessions", "archived_sessions", "history.jsonl"]
    found = [home / n for n in names if (home / n).exists()]
    return sorted(home.glob("auth.json*")) + found


def permission_profile(settings: CodexSettings) -> dict[str, Any]:
    """A Codex permission profile for the agent's shell commands.

    It extends the built-in ``:workspace`` (or ``:read-only``) profile, denies
    reads of every ``deny_read`` path and of the private files in ``CODEX_HOME``,
    and sets network access. The Codex process itself is not restricted; only
    model-generated commands are.
    """
    base = ":workspace" if settings.sandbox == "workspace-write" else ":read-only"
    denied = [*settings.deny_read, *private_codex_files(codex_home())]
    return {
        "extends": base,
        "filesystem": {str(p.resolve()): "deny" for p in denied},
        "network": {"enabled": settings.network},
    }
