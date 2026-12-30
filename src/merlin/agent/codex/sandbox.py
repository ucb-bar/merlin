"""The sandbox for the agent's commands: a Codex permission profile.

A profile replaces ``--sandbox``, which would override it. A command reads the
system, the machine's tools and what the run hands its author, and nothing
else; hidden paths stay hidden inside those. Only model-generated commands are
confined; Codex itself and the MCP servers it starts are not.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from merlin.agent.codex.settings import CodexSettings
from merlin.oot.repository.driver import confined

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

    A command reads what :func:`confined` grants and ``settings.read``, never a
    ``deny_read`` path or the private files in ``CODEX_HOME``. It writes its
    working folder, unless the sandbox is read-only, and ``settings.temp``.
    The Codex process itself is not restricted; only model-generated commands are.
    """
    denied = [*settings.deny_read, *private_codex_files(codex_home())]
    table = confined(settings.read, [settings.temp] if settings.temp else [], (p.resolve() for p in denied))
    if settings.sandbox != "workspace-write":
        table[":project_roots"] = "read"  # a read-only session still reads its working folder
    return {"filesystem": table, "network": {"enabled": settings.network}}
