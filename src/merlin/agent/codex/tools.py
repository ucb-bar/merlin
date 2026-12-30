"""The agent's tools: what Codex exposes, declared in one place for both runners.

A loop starts from the smallest useful toolset: Codex's shell and ``apply_patch``.
Everything else Codex can add is a named *switch* that is off unless the config
lists it under ``tools.enable``. Task-specific tools come in two forms:

- **skills**: a directory with a ``SKILL.md`` (name, description, instructions)
  and any scripts it needs. It is copied into ``<workspace>/.agents/skills/``,
  where Codex lists it for the agent. The agent runs those scripts through the
  shell, inside the sandbox, so ``deny_read`` still applies.
- **MCP servers**: typed tools served over stdio. Codex starts them itself,
  *outside* the command sandbox, so they can read paths the agent cannot.

Both runners receive the same Codex config entries (:func:`config_entries`).
The toolset is part of the thread fingerprint: changing it starts a new thread,
because the tool list sits in the cached prompt prefix.

What Codex actually exposed is read back afterwards by :mod:`merlin.agent.codex.session`.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SKILLS_DIR = Path(".agents") / "skills"


@dataclass(frozen=True)
class Switch:
    """One optional Codex capability and the config entries that turn it on or off."""

    help: str
    on: tuple[tuple[str, Any], ...]
    off: tuple[tuple[str, Any], ...]
    # Substrings of exposed tool names that only appear when the switch is on.
    markers: tuple[str, ...] = ()


def _feature(name: str, help: str, *markers: str) -> Switch:
    return Switch(help, ((f"features.{name}", True),), ((f"features.{name}", False),), markers)


# Checked against codex-cli 0.167.1 (see README, "Tools").
SWITCHES: dict[str, Switch] = {
    "web_search": Switch(
        "hosted web search; runs on OpenAI's side, so network=false does not stop it",
        (("web_search", "cached"),),
        (("web_search", "disabled"),),
        ("web__", "web_search"),
    ),
    "apps": _feature("apps", "ChatGPT app connectors (mcp__codex_apps__*), including internet search", "codex_apps"),
    "plugins": _feature("plugins", "installed Codex plugins, their skills and plugin installs", "plugin"),
    "bundled_skills": Switch(
        "skills shipped with Codex (imagegen, openai-docs, skill-creator, ...)",
        (("skills.bundled.enabled", True),),
        (("skills.bundled.enabled", False),),
    ),
    "image_generation": _feature("image_generation", "image generation", "image_gen"),
    "view_image": _feature("view_image", "attach local images to the conversation", "view_image"),
    "goals": _feature("goals", "goal tracking tools", "goal"),
    "memories": _feature("memories", "Codex memories across sessions", "memor"),
    "sleep": _feature("sleep_tool", "a tool that waits", "sleep"),
    "user_input": Switch(
        "ask the user a question; nobody answers in a loop",
        (("tools.experimental_request_user_input.enabled", True),),
        (("tools.experimental_request_user_input.enabled", False),),
        ("request_user_input",),
    ),
    "project_docs": Switch(
        "AGENTS.md files from the repository around the workspace",
        (),
        (("project_doc_max_bytes", 0),),
    ),
}


@dataclass(frozen=True)
class McpServer:
    """A stdio MCP server. ``tools`` is an allowlist; empty exposes all of them."""

    name: str
    command: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    tools: tuple[str, ...] = ()
    timeout_s: float = 120.0
    startup_timeout_s: float = 30.0

    def codex_table(self) -> dict[str, Any]:
        table: dict[str, Any] = {
            "command": self.command[0],
            "args": list(self.command[1:]),
            "tool_timeout_sec": self.timeout_s,
            "startup_timeout_sec": self.startup_timeout_s,
            "required": True,
            # The loop runs with approval_policy="never", which refuses MCP calls that still
            # need approval. Declaring a server approves it; ``tools`` limits what it offers.
            "default_tools_approval_mode": "approve",
        }
        if self.env:
            table["env"] = dict(self.env)
        if self.cwd is not None:
            table["cwd"] = str(self.cwd)
        if self.tools:
            table["enabled_tools"] = list(self.tools)
        return table


@dataclass(frozen=True)
class Toolset:
    enable: frozenset[str] = frozenset()
    skills: tuple[Path, ...] = ()
    mcp: tuple[McpServer, ...] = ()

    def fingerprint(self) -> dict[str, Any]:
        return {
            "enable": sorted(self.enable),
            "skills": {p.name: _tree_digest(p) for p in self.skills},
            "mcp": {s.name: s.codex_table() for s in self.mcp},
        }


def config_entries(toolset: Toolset) -> list[tuple[str, Any]]:
    """Dotted Codex config keys and values for this toolset, in a stable order."""
    entries: list[tuple[str, Any]] = []
    for name, switch in SWITCHES.items():
        entries += switch.on if name in toolset.enable else switch.off
    for server in toolset.mcp:
        entries.append((f"mcp_servers.{server.name}", server.codex_table()))
    return entries


# ---- skills ---------------------------------------------------------------------------------


def skill_name(skill_dir: Path) -> str:
    """The ``name`` in a skill's SKILL.md front matter. Raises ValueError if missing."""
    path = skill_dir / "SKILL.md"
    if not path.is_file():
        raise ValueError(f"{skill_dir} has no SKILL.md")
    lines = path.read_text().splitlines()
    meta = {}
    if lines and lines[0] == "---" and "---" in lines[1:]:
        for line in lines[1:lines.index("---", 1)]:
            key, separator, value = line.partition(":")
            if separator and key in {"name", "description"}:
                meta[key] = value.strip()
    if not meta.get("name") or not meta.get("description"):
        raise ValueError(f"{path} needs front matter with name and description")
    return meta["name"]


def install_skills(toolset: Toolset, workspace: Path) -> list[Path]:
    """Copy each skill into ``<workspace>/.agents/skills/<name>``, replacing older copies."""
    installed = []
    for src in toolset.skills:
        dest = workspace / SKILLS_DIR / skill_name(src)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
        installed.append(dest)
    return installed


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]
