"""``python -m merlin.agent doctor [CONFIG]``: check this machine before spending tokens.

Each check is small and runs the real mechanism rather than inspecting settings:
the sandbox is asked to read Merlin's source, the broker is started and asked for
its tools, a grader command imports Merlin. With a run config, the config's own
grant, graders and pins are checked too. A failing check names what to fix.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from merlin.agent.codex import version
from merlin.agent.codex.overrides import cli_flags, helper_entries
from merlin.agent.codex.sandbox import PERMISSION_PROFILE, permission_profile
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.nodes.tools import TOOLS, Transport, unavailable


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # "ok", "fail", "skip" or "info"
    detail: str = ""


def _codex() -> Check:
    if shutil.which("codex") is None:
        return Check("codex CLI", "fail", "install the Codex CLI and run `codex login`")
    found = version.detect()
    login = subprocess.run(["codex", "login", "status"], capture_output=True, text=True)
    if login.returncode != 0:
        return Check("codex CLI", "fail", f"{found}: not logged in (`codex login`)")
    return Check("codex CLI", "ok", found or "version unknown")


def _cli_version(settings: CodexSettings) -> Check:
    """The CLI the runner would launch, against ``codex.cli_version``."""
    command = version.binary(settings)
    found = version.detect(command)
    if settings.cli_version is None:
        return Check("codex CLI version", "info", f"{found or 'not runnable'}; not pinned (codex.cli_version)")
    if version.number(found) != version.number(settings.cli_version):
        return Check("codex CLI version", "fail", f"pinned {settings.cli_version}, {command[0]} is {found}")
    return Check("codex CLI version", "ok", f"{found} matches the pin")


def _helpers(settings: CodexSettings) -> Check:
    """Render the model's prompt with the helper setting: ``spawn_agent`` must be offered only when allowed."""
    name = f"codex.helpers={settings.helpers}"
    command = version.binary(settings)
    if shutil.which(command[0]) is None:
        return Check(name, "skip", f"{command[0]} missing")
    flags = cli_flags(helper_entries(settings.helpers))
    for override in settings.config_overrides:
        flags += ["-c", override]
    with tempfile.TemporaryDirectory() as ws:
        proc = subprocess.run([*command, "debug", "prompt-input", *flags, "hi"],
                              cwd=ws, capture_output=True, text=True, timeout=60)  # fmt: skip
    if proc.returncode != 0:
        return Check(name, "fail", (proc.stderr or proc.stdout).strip()[-300:])
    offered = "spawn_agent" in proc.stdout
    if settings.helpers == 0:
        detail = "spawn_agent is still offered to the model" if offered else "spawn_agent is not offered to the model"
        return Check(name, "fail" if offered else "ok", detail)
    if not offered:
        return Check(name, "fail", "spawn_agent is not offered to the model")
    slots = f"{settings.helpers + 1} available concurrency slots"
    return Check(name, "ok", f"spawn_agent offered, {slots} (lead included)" if slots in proc.stdout else
                 "spawn_agent offered; the prompt states no slot count")  # fmt: skip


def _git() -> Check:
    return Check("git", "ok" if shutil.which("git") else "fail", "needed for compiler histories (oot.git)")


def _merlin_tools() -> list[Check]:
    checks = []
    for tool in TOOLS.values():
        if tool.transport is Transport.BROKER:
            problem = unavailable(tool)
            checks.append(Check(f"tool {tool.name}", "fail" if problem else "ok", problem or tool.module))
    return checks


def _broker() -> Check:
    with tempfile.TemporaryDirectory() as ws:
        request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
        argv = [sys.executable, "-m", "merlin.agent.nodes.tools.broker", "--tools", "design", "--workspace", ws]
        proc = subprocess.run(argv, input=request, capture_output=True, text=True, timeout=60)
    try:
        names = [t["name"] for t in json.loads(proc.stdout)["result"]["tools"]]
    except (json.JSONDecodeError, KeyError):
        return Check("Merlin tool broker", "fail", (proc.stderr or proc.stdout).strip()[-300:])
    return Check("Merlin tool broker", "ok", f"serves {', '.join(names)} over MCP")


def _sandbox() -> Check:
    """Run a command in the agent's sandbox profile and confirm Merlin's source is unreadable."""
    if shutil.which("codex") is None:
        return Check("sandbox hides Merlin's source", "skip", "codex CLI missing")
    from merlin.agent.architect import merlin_source

    source = merlin_source()
    flags = cli_flags(
        [
            (f"permissions.{PERMISSION_PROFILE}", permission_profile(CodexSettings(deny_read=(source,)))),
            ("default_permissions", PERMISSION_PROFILE),
        ]  # fmt: skip
    )
    probe = f"open({str(source / '__init__.py')!r}).read(); print('READABLE')"
    with tempfile.TemporaryDirectory() as ws:
        proc = subprocess.run(["codex", "sandbox", *flags, "--", sys.executable, "-c", probe],
                              cwd=ws, capture_output=True, text=True, timeout=60)  # fmt: skip
    if "READABLE" in proc.stdout:
        return Check("sandbox hides Merlin's source", "fail", "the agent's sandbox could read Merlin's source")
    if "PermissionError" not in proc.stderr:
        return Check("sandbox hides Merlin's source", "fail", (proc.stderr or proc.stdout).strip()[-300:])
    return Check("sandbox hides Merlin's source", "ok", f"{source}: Permission denied inside the sandbox")


def _grader_python() -> Check:
    from merlin.agent.config import GradeTier
    from merlin.agent.nodes.steps.grade import CommandGrader

    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "imports.py"
        script.write_text("import json, merlin; print(json.dumps({'passed': True}))")
        verdict = CommandGrader(GradeTier("doctor", ("{python}", str(script)), Path(d), 60)).grade(Path(d), 0, Path(d))
    return Check("graders can import Merlin", "ok" if verdict.passed else "fail", verdict.error or sys.executable)


def _mlir() -> Check:
    import os

    candidates = [os.environ.get("MLIR_DIR", ""), "/work/merlin/toolchains/llvm-a47bddcc/install/lib/cmake/mlir"]
    found = next((c for c in candidates if c and Path(c).is_dir()), None)
    return Check(
        "MLIR toolchain (C++ repositories)", "info", found or "not found: set MLIR_DIR to build C++ repositories"
    )


def _config(path: Path) -> list[Check]:
    from merlin.agent.architect import resolve_grant
    from merlin.agent.config import ConfigError, load_config

    try:
        config = load_config(path)
    except ConfigError as exc:
        return [Check("config", "fail", str(exc))]
    checks = [Check("config", "ok", f"{config.name}: loop {config.loop}")]
    try:
        grant = resolve_grant(config)
        problems = [p for p in map(unavailable, grant.tools) if p]
        checks.append(Check("grant", "fail" if problems else "ok", "; ".join(problems) or grant.id))
    except Exception as exc:  # noqa: BLE001 - report any resolution problem as a failed check
        checks.append(Check("grant", "fail", str(exc)))
    c = config.codex
    pinned = c.model is not None and c.effort is not None
    checks.append(Check("model and effort pinned", "ok" if pinned else "fail", f"model={c.model} effort={c.effort}"))
    checks += [_cli_version(c), _helpers(c)]
    for tier in config.tiers:
        hidden = any(
            tier.cwd.resolve() == p.resolve() or p.resolve() in tier.cwd.resolve().parents for p in c.deny_read
        )
        public = "merlin.oot" in tier.argv  # Merlin's own format checks hold no answers
        status = "ok" if tier.cwd.is_dir() and (hidden or public) else "fail"
        detail = f"{tier.cwd}" + (
            "" if hidden or public else ": add it to codex.deny_read so the author cannot read it"
        )
        checks.append(Check(f"grader tier {tier.name}", status, detail))
    return checks


def run(config: Path | None = None) -> list[Check]:
    steps: list[Callable[[], Check | list[Check]]] = [
        _codex,
        _git,
        _merlin_tools,
        _broker,
        _sandbox,
        _grader_python,
        _mlir,
    ]
    checks: list[Check] = []
    for step in steps:
        result = step()
        checks += result if isinstance(result, list) else [result]
    checks += _config(config) if config is not None else [_helpers(CodexSettings())]
    return checks
