"""Which Codex CLI a runner launches, and the check against ``codex.cli_version``.

Codex changes its default tools and config keys between releases, so a study can pin
the version, and a runner then refuses to start with any other. The text
returned by :func:`detect` is what provenance records as the CLI version.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from merlin.agent.codex.settings import CodexSettings, ConfigError


def binary(settings: CodexSettings) -> tuple[str, ...]:
    """The command the runner starts. The SDK runner uses the SDK's own pinned binary unless told otherwise."""
    if settings.runner == "claude" and settings.command == ("codex",):
        return ("claude",)
    if settings.runner == "sdk" and settings.command == ("codex",):
        try:
            from codex_cli_bin import bundled_codex_path
        except ImportError:
            return settings.command
        return (str(bundled_codex_path()),)
    return settings.command


def detect(command: tuple[str, ...] = ("codex",)) -> str | None:
    """``<command> --version`` as printed (``codex-cli 0.167.1``), or None if it does not run."""
    try:
        proc = subprocess.run(
            [*command, "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = proc.stdout.strip()
    return text if proc.returncode == 0 and number(text) else None


def number(text: str | None) -> str | None:
    """The version number in ``codex-cli 0.167.1`` or ``0.167.1``."""
    for token in (text or "").split():
        parts = token.removeprefix("v").split(".", 2)
        if (len(parts) == 3 and parts[0].isdecimal() and parts[1].isdecimal()
                and parts[2] and parts[2][0].isdecimal()):
            return token.removeprefix("v")
    return None


def check(settings: CodexSettings) -> str | None:
    """Detect the runner's CLI version; raise ConfigError if it differs from ``settings.cli_version``."""
    found = detect(binary(settings))
    if settings.cli_version is not None and number(found) != number(settings.cli_version):
        raise ConfigError(
            f"codex.cli_version is {settings.cli_version}, but {' '.join(binary(settings))} "
            f"is {found or 'not runnable'}"
        )
    if settings.runner == "exec" and settings.cli_version == "0.178.0":
        check_exec_host(binary(settings))
    return found


def check_exec_host(command: tuple[str, ...]) -> None:
    """The 0.178.0 release ships its command tool's host as a separate GitHub asset."""
    executable = shutil.which(command[0])
    if not executable:
        return
    location = Path(executable).resolve().with_name("codex-code-mode-host")
    if not location.is_file() or not os.access(location, os.X_OK):
        raise ConfigError(f"Codex 0.178.0 needs its executable codex-code-mode-host beside {executable}")
