"""``python -m merlin.agent doctor [CONFIG]``: check this machine before spending tokens.

Each check is small and runs the real mechanism rather than inspecting settings:
the sandbox is asked to read Merlin's source, the broker is started and asked for
its tools, a grader command imports Merlin. With a run config, the config's own
grant, graders and pins are checked too. A failing check names what to fix.

Inputs the run supplies to tools (``task.tool_inputs``) are checked per arm: the config's
level, each ``--level``, or every arm of a study file. The inputs a grant receives must
exist and work through one real broker call; none may be readable in the agent's sandbox.

``cpu allowance`` reports how the run shares the machine: the allowance's size, how many
helpers and background jobs one session may run, how many runs a study runs at once, and the
CPU class each kind of work takes (``$MERLIN_CPU_PRIORITY``).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from merlin.agent.codex import version
from merlin.agent.codex.overrides import cli_flags, helper_entries
from merlin.agent.codex.events import ItemKind, completed_items
from merlin.agent.codex.sandbox import PERMISSION_PROFILE, permission_profile
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools import TOOLS, Transport, unavailable
from merlin.common import cpu_pool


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
    try:
        version.check(settings)
    except version.ConfigError as exc:
        return Check("codex CLI version", "fail", str(exc))
    return Check("codex CLI version", "ok", f"{found} matches the pin")


def _helpers(settings: CodexSettings) -> Check:
    """Render the model's prompt with the helper setting: ``spawn_agent`` must be offered only when allowed."""
    name = f"codex.helpers={settings.helpers}"
    if settings.runner == "claude":
        # Claude's helpers are its Task tool; the runner allows or removes it. Claude has no cap on how
        # many subagents run at once, so a nonzero setting means "allowed", not "at most N".
        state = "allowed (no concurrency cap in Claude Code)" if settings.helpers else "removed (--disallowedTools)"
        return Check(name, "ok", f"Task subagents {state}")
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


def _cpus(settings: CodexSettings, parallel: int = 1) -> Check:
    """How the run shares the CPU allowance: sessions, helpers, jobs and the class each takes."""
    try:
        capacity = cpu_pool.capacity()
    except (ValueError, OSError) as exc:
        return Check("cpu allowance", "fail", f"MERLIN_CPUS: {exc}")
    sessions = f"{parallel} run(s) at once" if parallel > 1 else "one run at a time"
    detail = (f"{capacity} CPUs; {sessions}, each with up to {settings.helpers} helper(s) and "
              f"{settings.jobs} background oot_run job(s) per session; graders take "
              f"{cpu.name(cpu_pool.GRADE)}, the agent's own runs {cpu.name(cpu_pool.CHECK)} (${cpu.ENV})")  # fmt: skip
    return Check("cpu allowance", "info", detail)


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


# The run's agent settings when its runner is "claude": sandbox probes then go through Claude's Bash sandbox.
_CLAUDE: CodexSettings | None = None
# What a hidden path reads as: Codex denies it; Claude's sandbox masks it (missing file, empty directory).
HIDDEN = ("PermissionError", "FileNotFoundError", "EmptyDirectory")
_CLAUDE_READ = """import os, sys
for p in sys.argv[1:]:
    try:
        if os.path.isdir(p):
            print("READABLE" if os.listdir(p) else "EmptyDirectory", p)
        else:
            open(p, "rb").read(1)
            print("READABLE", p)
    except OSError as exc:
        print(type(exc).__name__, p)
"""


def _sandbox_cli() -> str:
    return _CLAUDE.command[0] if _CLAUDE is not None else "codex"


def _in_claude_sandbox(deny: tuple[Path, ...], code: str, *args: str) -> subprocess.CompletedProcess:
    """Run Python ``code`` as one Bash call of a real Claude turn under the run's sandbox, ``deny`` hidden.

    The model only relays the command, so the probe uses Haiku whatever the run's model is.
    """
    import shlex

    from merlin.agent.codex.runners.claude import ClaudeRunner
    from merlin.agent.codex.tools import Toolset
    from merlin.agent.codex.turn import TurnRequest

    settings = dataclasses.replace(_CLAUDE, deny_read=tuple(deny), tools=Toolset(), helpers=0,
                                   model="claude-haiku-5-5", effort="low")  # fmt: skip
    with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as turn:
        # Encoded and compiled under a pseudo-filename, so a traceback cannot echo the probe's source
        # (its literal READABLE would read as a leak); Codex's probe passes code with -c for the same reason.
        encoded = base64.b64encode(code.encode()).decode()
        (Path(ws) / "probe.py").write_text(
            f"import base64\nexec(compile(base64.b64decode({encoded!r}).decode(), '<probe>', 'exec'))\n")
        command = shlex.join([sys.executable, "probe.py", *args])
        prompt = ("Automated sandbox check. Run exactly this one Bash command, once, unchanged, and nothing "
                  f"else; then reply with the single word DONE.\n\n{command}\n")  # fmt: skip
        runner = ClaudeRunner(settings, Path(ws), "You are a sandbox probe. Follow the instruction literally.")
        outcome = runner.run_turn(TurnRequest(prompt, None, Path(turn) / "probe", 240))
    runs = [i for i in completed_items(outcome.events) if i.kind is ItemKind.COMMAND and "probe.py" in i.command]
    text = "\n".join(i.output for i in runs) if runs else (outcome.error or "the probe command did not run")
    return subprocess.CompletedProcess([command], 0 if runs else 1, text, text)


def _in_sandbox(deny: tuple[Path, ...], code: str, *args: str) -> subprocess.CompletedProcess:
    """Run Python ``code`` under the agent's sandbox profile with ``deny`` hidden."""
    if _CLAUDE is not None:
        return _in_claude_sandbox(deny, code, *args)
    flags = cli_flags(
        [
            (f"permissions.{PERMISSION_PROFILE}", permission_profile(CodexSettings(deny_read=deny))),
            ("default_permissions", PERMISSION_PROFILE),
        ]  # fmt: skip
    )
    with tempfile.TemporaryDirectory() as ws:
        return subprocess.run(["codex", "sandbox", *flags, "--", sys.executable, "-c", code, *args],
                              cwd=ws, capture_output=True, text=True, timeout=60)  # fmt: skip


def _sandbox() -> Check:
    """Run a command in the agent's sandbox profile and confirm Merlin's source is unreadable."""
    if shutil.which(_sandbox_cli()) is None:
        return Check("sandbox hides Merlin's source", "skip", f"{_sandbox_cli()} CLI missing")
    from merlin.agent.architect import merlin_source

    source = merlin_source()
    proc = _in_sandbox((source,), f"open({str(source / '__init__.py')!r}).read(); print('READABLE')")
    if "READABLE" in proc.stdout:
        return Check("sandbox hides Merlin's source", "fail", "the agent's sandbox could read Merlin's source")
    seen = next((h for h in HIDDEN if h in proc.stderr), None)
    if seen is None:
        return Check("sandbox hides Merlin's source", "fail", (proc.stderr or proc.stdout).strip()[-300:])
    return Check("sandbox hides Merlin's source", "ok", f"{source}: {seen} inside the {_sandbox_cli()} sandbox")


def _grader_python() -> Check:
    from merlin.agent.config import GradeTier
    from merlin.agent.nodes.steps.grade import CommandGrader

    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "imports.py"
        script.write_text("import json, merlin; print(json.dumps({'passed': True}))")
        verdict = CommandGrader(GradeTier("doctor", ("{python}", str(script)), Path(d), 60)).grade(Path(d), 0, Path(d))
    return Check("graders can import Merlin", "ok" if verdict.passed else "fail", verdict.error or sys.executable)


def _mlir() -> Check:
    from merlin.common.paths import mlir_dir

    found = mlir_dir()
    return Check(
        "MLIR toolchain (C++ repositories)", "info",
        str(found) if found else "not found: run tools/build-llvm.sh and set MERLIN_MLIR_INSTALL",
    )


def _broker_calls(tool: str, bound: dict[str, Path], deny: tuple[Path, ...], calls: list[tuple[str, dict]]) -> list:
    """Start the broker serving ``tool`` with its inputs bound, list its actions, make ``calls``; the replies."""
    requests = [{"jsonrpc": "2.0", "id": 0, "method": "tools/list"}]
    requests += [
        {"jsonrpc": "2.0", "id": k, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        for k, (name, arguments) in enumerate(calls, 1)
    ]
    with tempfile.TemporaryDirectory() as ws:
        argv = [sys.executable, "-m", "merlin.agent.nodes.tools.broker", "--tools", tool, "--workspace", ws]
        argv += [a for p in deny for a in ("--deny", str(p))]
        argv += [a for param, path in sorted(bound.items()) for a in ("--bind", f"{tool}.{param}={path}")]
        proc = subprocess.run(argv, input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True, timeout=300)  # fmt: skip
    replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    if len(replies) != len(requests):
        raise RuntimeError((proc.stderr or proc.stdout).strip()[-300:] or f"broker exited {proc.returncode}")
    return [r.get("result", r.get("error")) for r in replies]


def _broker_hides(
    tool: str, bound: dict[str, Path], deny: tuple[Path, ...], calls=()
) -> tuple[list, list, str | None]:
    """The actions the broker serves, its replies to ``calls``, and a problem if the agent can pass a bound input."""
    listing, *replies = _broker_calls(tool, bound, deny, list(calls))
    exposed = sorted({p for t in listing["tools"] for p in t["inputSchema"]["properties"]} & set(bound))
    names = [t["name"] for t in listing["tools"]]
    return names, replies, (f"the agent's schema still offers {', '.join(exposed)}" if exposed else None)


def _probe_circt(bound: dict[str, Path], deny: tuple[Path, ...]) -> Check:
    """A real broker call: ``circt_show`` lists the bound facts, and extraction is not offered."""
    name = "circt_show lists bound facts"
    names, (reply,), problem = _broker_hides("circt", bound, deny, [("circt_show", {})])
    text = "".join(c.get("text", "") for c in reply.get("content", []))
    if "circt_extract" in names:
        problem = "circt_extract is still served although the run supplies the facts"
    if problem or reply.get("isError"):
        return Check(name, "fail", problem or text.strip()[-300:])
    facts = [line for line in text.splitlines() if line.strip()]
    return Check(name, "ok", f"listed {len(facts)} lines through the broker; circt_extract not served")


def _probe_cca(bound: dict[str, Path], deny: tuple[Path, ...]) -> Check:
    """The bound target loads against the bound facts, and the agent's ``cca_lift`` schema omits both."""
    name = "cca target loads with facts"
    _, _, problem = _broker_hides("cca", bound, deny)
    if problem:
        return Check(name, "fail", problem)
    if not {"target", "facts"} <= set(bound):
        return Check(name, "info", f"only {', '.join(sorted(bound))} bound; nothing to load")
    try:
        from merlin.tools.cca.lifting import load_target

        target = load_target(bound["target"], bound["facts"])
    except Exception as exc:  # noqa: BLE001 - any load failure is the finding
        return Check(name, "fail", f"{type(exc).__name__}: {exc}")
    return Check(name, "ok", f"{target.design}: {len(target.patterns)} commands, {len(target.roles)} roles")


# A live check per tool whose inputs a run may bind: one real use of the bound inputs.
def _probe_development(bound: dict[str, Path], deny: tuple[Path, ...]) -> Check:
    name = "development_choices lists visible dispatches"
    if "catalog" not in bound:
        return Check(name, "skip", "no full-model catalog was supplied")
    _, response = _broker_calls("development", bound, deny, [("development_choices", {})])
    payload = response["content"][0]["text"]
    if response.get("isError"):
        return Check(name, "fail", payload)
    models = json.loads(payload)
    return Check(name, "ok" if models else "fail", ", ".join(sorted(models)))


PROBES: dict[str, Callable[[dict[str, Path], tuple[Path, ...]], Check]] = {
    "circt": _probe_circt, "cca": _probe_cca, "development": _probe_development,
}

_READ = """import os, sys
for p in sys.argv[1:]:
    try:
        os.listdir(p) if os.path.isdir(p) else open(p, "rb").read(1)
        print("READABLE", p)
    except OSError as exc:
        print(type(exc).__name__, p)
"""


def _sandbox_hides_inputs(config, deny: tuple[Path, ...]) -> Check:
    """Exercise sandbox denial for bound inputs and declared private artifacts."""
    from merlin.agent.architect import grader_inputs

    protected = grader_inputs(config)
    name = ("sandbox hides broker and grader inputs" if config.private_inputs or protected
            else "sandbox hides the tool inputs")
    unset = [b.problem for b in config.tool_inputs if b.problem]
    if unset:
        return Check(name, "fail", "; ".join(unset) + ": cannot hide it from any arm")
    supplied = [b.path for b in config.tool_inputs if b.path is not None]
    declared = (*supplied, *config.private_inputs, *config.codex.deny_read, *protected)
    paths = list(dict.fromkeys(str(path.resolve()) for path in declared if path.exists()))
    if not paths:
        return Check(name, "skip", "no bound input exists on this machine")
    if shutil.which(_sandbox_cli()) is None:
        return Check(name, "skip", f"{_sandbox_cli()} CLI missing")
    proc = _in_sandbox(deny, _CLAUDE_READ if _CLAUDE is not None else _READ, *paths)
    results = dict(reversed(line.split(" ", 1)) for line in proc.stdout.splitlines() if " " in line)
    leaked = [p for p in paths if results.get(p) == "READABLE"]
    # A sandbox can replace a hidden parent with an empty mount. A child that
    # exists outside the sandbox is then reported missing by the read probe.
    # Claude's sandbox masks every hidden path that way.
    accepted = HIDDEN if _CLAUDE is not None else ("PermissionError",)
    unclear = [p for p in paths if results.get(p) not in ("READABLE", *accepted)
               and not (results.get(p) == "FileNotFoundError" and Path(p).exists()
                        and any(parent in Path(p).parents for parent in deny))]
    if leaked:
        return Check(name, "fail", f"readable: {', '.join(leaked)}")
    if unclear:
        detail = "\n".join(f"{results.get(path, 'no result')}: {path}" for path in unclear)
        if proc.stderr.strip():
            detail += "\n" + proc.stderr.strip()[-300:]
        return Check(name, "fail", detail)
    return Check(name, "ok", f"{len(paths)} paths inaccessible inside the {_sandbox_cli()} sandbox")


def _grader_sandbox(deny: tuple[Path, ...]) -> Check:
    """Graders and the broker run the agent's code under ``codex sandbox`` with the run's hidden paths:
    start it once with exactly those (whatever the agent's runner), so a list bubblewrap cannot mount
    fails here rather than in every graded compile."""
    name = "grader sandbox starts with the hidden paths"
    if shutil.which("codex") is None:
        return Check(name, "skip", "codex CLI missing")
    from merlin.oot.grading.probe import _jail

    with tempfile.TemporaryDirectory() as ws:
        proc = subprocess.run([*_jail(deny).argv(), "true"], cwd=ws, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return Check(name, "fail", (proc.stderr or proc.stdout).strip()[-300:])
    return Check(name, "ok", f"codex sandbox ran with {len(deny)} hidden paths")


def _tool_inputs(config, experiments) -> list[Check]:
    """Per arm: the bound inputs its grant receives exist and work through the broker; once: none is readable."""
    from merlin.agent.architect import (
        RunError,
        bindings,
        grader_inputs,
        hidden_paths,
        resolve_grant,
        tool_input_problems,
    )

    if not (config.tool_inputs or config.private_inputs or config.codex.deny_read or grader_inputs(config)):
        return []
    deny = hidden_paths(config)
    checks, probed = [], {}
    for experiment in experiments:
        try:
            grant = resolve_grant(dataclasses.replace(config, experiment=experiment))
        except RunError as exc:
            checks.append(Check(f"EL{experiment.level} tool inputs", "fail", str(exc)))
            continue
        problems = tool_input_problems(config, grant)
        supplied = bindings(config, grant)
        hidden = sorted(b.name for b in config.tool_inputs if b.tool not in supplied)
        detail = "; ".join(
            part
            for part in (
                "supplied: " + ", ".join(f"{t}.{p}" for t, ps in supplied.items() for p in sorted(ps))
                if supplied
                else "",
                "hidden only: " + ", ".join(hidden) if hidden else "",
            )
            if part
        )
        checks.append(Check(f"{grant.id} tool inputs", "fail" if problems else "ok", "; ".join(problems) or detail))
        if problems:
            continue
        for tool, bound in supplied.items():
            if tool not in PROBES:
                continue
            if tool not in probed:
                try:
                    probed[tool] = PROBES[tool](bound, deny)
                except Exception as exc:  # noqa: BLE001 - a crashed probe is a failed check
                    probed[tool] = Check(tool, "fail", f"{type(exc).__name__}: {exc}")
            check = probed[tool]
            checks.append(dataclasses.replace(check, name=f"{grant.id} {check.name}"))
    checks.append(_sandbox_hides_inputs(config, deny))
    if config.compiler_profile:
        checks.append(_compiler_imports(config.compiler_profile, deny))
    checks.append(_grader_sandbox(deny))
    return checks


def _compiler_cmake(deny: tuple[Path, ...]) -> Check:
    """Resolve the configured MLIR package with the same read rules as the author."""
    from merlin.common.paths import mlir_dir

    name = "MLIR CMake in the compiler sandbox"
    directory = mlir_dir()
    if directory is None:
        return Check(name, "info", "no MLIR CMake package configured")
    if shutil.which("codex") is None or shutil.which("cmake") is None:
        return Check(name, "fail", "requires Codex and CMake")
    code = """from pathlib import Path
import subprocess
import sys

Path('CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.20)\\n'
                                  'project(merlin_toolchain_check LANGUAGES C CXX)\\n'
                                  'find_package(MLIR REQUIRED CONFIG)\\n')
raise SystemExit(subprocess.run(['cmake', '-S', '.', '-B', 'build', f'-DMLIR_DIR={sys.argv[1]}']).returncode)
"""
    proc = _in_sandbox(deny, code, str(directory.resolve()))
    if proc.returncode == 0:
        return Check(name, "ok", "CMake resolves MLIR using the author sandbox")
    return Check(name, "fail", f"use a public MLIR install outside the denied roots: {directory.resolve()}"
                                f"\n{proc.stderr.strip()[-900:]}")


def _compiler_imports(profile: str, deny: tuple[Path, ...]) -> Check:
    """Run the actual Python imports the author and the compiled snapshot can access."""
    name = f"{profile} compiler sandbox imports"
    if shutil.which("codex") is None:
        return Check(name, "skip", "codex CLI missing")
    modules = {"typing_extensions": True, "xdsl.dialects.builtin": profile != "native",
               "merlin.compiler.target.systolic.dense.compact": profile == "optimized"}
    code = """import importlib
import sys
for module in sys.argv[1:]:
    try:
        importlib.import_module(module)
    except (ImportError, OSError):
        print('denied', module)
    else:
        print('ok', module)
"""
    proc = _in_sandbox(deny, code, *modules)
    expected = [f"{'ok' if allowed else 'denied'} {module}" for module, allowed in modules.items()]
    ok = proc.returncode == 0 and proc.stdout.splitlines() == expected
    detail = proc.stdout.strip().replace("\n", ", ") or proc.stderr.strip()[-300:]
    return Check(name, "ok" if ok else "fail", detail)


def _config(path: Path, levels: Sequence[int] = ()) -> list[Check]:
    from merlin.agent.architect import resolve_grant
    from merlin.agent.config import ConfigError, load_config, read_settings

    try:
        study = None
        if "arms" in read_settings(path):
            from merlin.agent.study import load_study

            study = load_study(path)
            if study.arm_configs:
                checks = []
                for source in study.run_configs:
                    experiments = [arm for arm in study.arms if study.config_for(arm) == source
                                   and (not levels or arm.level in levels)]
                    if experiments:
                        checks.extend(_config_checks(load_config(source), experiments, study.parallel))
                return checks
            path = study.run_config
        config = load_config(path)
    except (ConfigError, OSError, json.JSONDecodeError) as exc:
        return [Check("config", "fail", str(exc))]
    if levels:
        experiments = [dataclasses.replace(config.experiment, level=n) for n in levels]
    else:
        experiments = list(study.arms) if study else [config.experiment]
    return _config_checks(config, experiments, study.parallel if study else 1)


def _config_checks(config, experiments, parallel: int) -> list[Check]:
    from merlin.agent.architect import hidden_paths, resolve_grant

    checks = [Check("config", "ok", f"{config.name}: loop {config.loop}")]
    try:
        for experiment in experiments:
            grant = resolve_grant(dataclasses.replace(config, experiment=experiment))
            problems = [p for p in map(unavailable, grant.tools) if p]
            checks.append(Check("grant", "fail" if problems else "ok", "; ".join(problems) or grant.id))
    except Exception as exc:  # noqa: BLE001 - report any resolution problem as a failed check
        checks.append(Check("grant", "fail", str(exc)))
    c = config.codex
    pinned = c.model is not None and c.effort is not None
    checks.append(Check("model and effort pinned", "ok" if pinned else "fail", f"model={c.model} effort={c.effort}"))
    checks += [_cli_version(c), _helpers(c), _cpus(c, parallel)]
    if config.compiler_profile:
        checks.append(_compiler_cmake(hidden_paths(config)))
    target = config.oot.target if config.oot else config.native_target
    if target and any("cycle-approx" in tier.argv for tier in config.tiers):
        from merlin.oot.engines import ToolsMissing, select

        design = config.inputs.get(config.oot.design_input if config.oot else "DESIGN")
        if design is not None and design.name == "spec":
            design = design.parent
        try:
            timing = select(target, fidelity="cycle-approx", design=design)
            pinned = timing.engine_build.get("pinned")
            checks.append(Check("cycle-approx engine", "ok" if pinned else "fail",
                                f"{timing.engine.name} · {timing.engine_build['state']}"))
        except (OSError, ValueError, ToolsMissing) as exc:
            checks.append(Check("cycle-approx engine", "fail", str(exc)))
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
        if bundle := _qualify_bundle(tier):
            checks.append(bundle)
        if "grade-panel" in tier.argv or "grade-images" in tier.argv:
            from merlin.oot.grading import image_panel, panel

            required_inputs = image_panel.required_inputs if "grade-images" in tier.argv else panel.required_inputs
            for variable, path in required_inputs(tier.argv, tier.cwd):
                checks.append(Check(f"grader tier {tier.name} {variable}", "ok" if path and path.is_file() else "fail",
                                    str(path) if path else f"set {variable}"))
        if "grade-rv64-panel" in tier.argv:
            from merlin.oot.grading.rv64_panel import required_inputs

            for variable, path in required_inputs(tier.argv, tier.cwd):
                checks.append(Check(f"grader tier {tier.name} {variable}", "ok" if path and path.is_file() else "fail",
                                    str(path) if path else f"set {variable}"))
    return checks + _tool_inputs(config, experiments)


def _qualify_bundle(tier) -> Check | None:
    """A ``merlin oot qualify`` (or ``sections grade``) tier without ``--bundle`` grades the bundle that
    ``--bundle-env NAME`` names, else ``$MERLIN_QUALIFY_BUNDLE``: it must be a bundle."""
    argv = list(tier.argv)
    graded = "qualify" in argv or ("sections" in argv and "grade" in argv)
    if "merlin.oot" not in argv or not graded or "--bundle" in argv:
        return None
    from merlin.common import paths
    from merlin.oot.cli import QUALIFY_BUNDLE

    variable = argv[argv.index("--bundle-env") + 1] if "--bundle-env" in argv[:-1] else QUALIFY_BUNDLE
    name, value = f"grader tier {tier.name} bundle", paths.env(variable)
    if not value:
        return Check(name, "fail", f"set {variable} (environment or .env) to an m2m.bundle directory; "
                     "without it the tier is a grader error")  # fmt: skip
    if not (Path(value) / "bundle.json").is_file():
        return Check(name, "fail", f"{variable}={value} has no bundle.json")
    return Check(name, "ok", value)


def _agent_settings(path: Path) -> CodexSettings | None:
    """The run's agent settings (a study's run config's), or None when the config does not load."""
    from merlin.agent.config import ConfigError, load_config

    try:
        if "arms" in json.loads(path.read_text()):
            from merlin.agent.study import load_study

            path = load_study(path).run_config
        return load_config(path).codex
    except (ConfigError, OSError, json.JSONDecodeError):
        return None


def run(config: Path | None = None, levels: Sequence[int] = ()) -> list[Check]:
    global _CLAUDE
    agent = _agent_settings(config) if config is not None else None
    _CLAUDE = agent if agent is not None and agent.runner == "claude" else None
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
    checks += _config(config, levels) if config is not None else [_helpers(CodexSettings()), _cpus(CodexSettings())]
    return checks
