"""Codex config for a turn, as one list of entries for both front ends.

The CLI receives each entry as ``-c key=value`` (TOML values); the SDK receives
the same entries nested into its ``config=`` dict. Keeping one list means the two
runners cannot drift apart.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from merlin.agent.codex.sandbox import PERMISSION_PROFILE, permission_profile
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.tools import config_entries as tool_entries


def config_entries(settings: CodexSettings) -> list[tuple[str, Any]]:
    """Permission profile, environment policy and toolset entries, in a stable order."""
    return [
        (f"permissions.{PERMISSION_PROFILE}", permission_profile(settings)),
        ("default_permissions", PERMISSION_PROFILE),
        # Agent commands get only core variables (PATH, HOME, ...), not the launcher's
        # environment: no API keys, cloud credentials or PYTHONPATH into Merlin.
        ("shell_environment_policy.inherit", "core"),
        *tool_entries(settings.tools),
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
