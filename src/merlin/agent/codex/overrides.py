"""Codex config for a turn, as one list of entries for both front ends.

The CLI receives each entry as ``-c key=value`` (TOML values); the SDK receives
the same entries nested into its ``config=`` dict. Keeping one list means the two
runners cannot drift apart.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from merlin.agent.codex.sandbox import PERMISSION_PROFILE, codex_home, permission_profile
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.tools import config_entries as tool_entries


def local_skill_exclusions() -> list[dict[str, Any]]:
    """Disable ambient user skills. Granted skills have independent workspace copies.

    Codex matches the file, including SKILL.md, even with user config ignored.
    Avoid discovering or reading the contents of any credential or session files.
    """
    roots = (codex_home() / "skills", Path.home() / ".agents" / "skills")
    files = {path.resolve() for root in roots for path in root.rglob("SKILL.md")
             if ".system" not in path.relative_to(root).parts}
    return [{"path": str(path), "enabled": False} for path in sorted(files)]


def sandbox_entries(settings: CodexSettings) -> list[tuple[str, Any]]:
    return [
        (f"permissions.{PERMISSION_PROFILE}", permission_profile(settings)),
        ("default_permissions", PERMISSION_PROFILE),
    ]


def config_entries(settings: CodexSettings) -> list[tuple[str, Any]]:
    """Permission profile, environment policy, helper and toolset entries, in a stable order."""
    return [
        *sandbox_entries(settings),
        # Agent commands get only core variables (PATH, HOME, ...), not the launcher's
        # environment: no API keys, cloud credentials or PYTHONPATH into Merlin.
        ("shell_environment_policy.inherit", "core"),
        ("skills.config", local_skill_exclusions()),
        # Their temporary files go to the run's own folder: the launcher's holds other work.
        *([("shell_environment_policy.set", {"TMPDIR": str(settings.temp)})] if settings.temp else []),
        *helper_entries(settings.helpers),
        *tool_entries(settings.tools),
    ]


def helper_entries(helpers: int) -> list[tuple[str, Any]]:
    """Codex's multi-agent feature: off at 0, else at most ``helpers`` helper threads beside the lead.

    Checked with ``codex debug prompt-input`` on 0.167.1: ``agents.enabled = false`` removes
    ``spawn_agent`` and the other ``collaboration.*`` tools (``features.multi_agent = false``
    alone does not), and ``agents.max_concurrent_threads_per_session = N`` tells the lead it
    has N + 1 slots, itself included. Codex refuses N = 0, and its default is 3.
    """
    if helpers == 0:
        return [("features.multi_agent", False), ("agents.enabled", False)]
    return [
        ("features.multi_agent", True),
        ("agents.enabled", True),
        ("agents.max_concurrent_threads_per_session", helpers),
    ]


def cli_flags(entries: Iterable[tuple[str, Any]]) -> list[str]:
    flags: list[str] = []
    for key, value in entries:
        flags += ["-c", f"{key}={toml_value(value)}"]
    return flags


def sdk_config(settings: CodexSettings) -> dict[str, Any]:
    """:func:`config_entries` as the nested dict the SDK's ``config=`` expects."""
    out: dict[str, Any] = {}
    for key, value in config_entries(settings):
        *parents, leaf = key.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def toml_value(value: Any) -> str:
    """Render a JSON-like value as a TOML inline value for ``codex -c key=value``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))}={toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot render {type(value).__name__} as TOML")
