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
from merlin.agent.codex.confined import READ, codex_confined, results
from merlin.agent.codex.overrides import cli_flags, config_entries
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
        return Check(name, "info", "the claude runner lets each turn start this many agents in all")
    command = version.binary(settings)
    if shutil.which(command[0]) is None:
        return Check(name, "skip", f"{command[0]} missing")
    # Render the same discovery switches as the study, without starting broker servers.
    tools = dataclasses.replace(settings.tools, mcp=())
    entries = config_entries(dataclasses.replace(settings, tools=tools))
    flags = cli_flags(entries)
    for override in settings.config_overrides:
        flags += ["-c", override]
    with tempfile.TemporaryDirectory() as ws:
        proc = subprocess.run([*command, "debug", "prompt-input", *flags, "hi"],
                              cwd=ws, capture_output=True, text=True, timeout=60)  # fmt: skip
    if proc.returncode != 0:
        return Check(name, "fail", (proc.stderr or proc.stdout).strip()[-300:])
    exposed = [Path(row["path"]).parent.name for row in dict(entries)["skills.config"]
               if f'/{Path(row["path"]).parent.name}/SKILL.md' in proc.stdout]
    if exposed:
        return Check(name, "fail", f"ambient skills exposed in the experiment prompt: {', '.join(exposed)}")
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
              f"{cpu.name(cpu_pool.GRADE)}, prioritized replays {cpu.name(cpu_pool.AGENT)}, "
              f"ordinary checks {cpu.name(cpu_pool.CHECK)} (${cpu.ENV})")  # fmt: skip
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


def _in_sandbox(deny: tuple[Path, ...], code: str, *args: str) -> subprocess.CompletedProcess:
    """Run Python ``code`` under the agent's sandbox profile with ``deny`` hidden."""
    with tempfile.TemporaryDirectory() as ws:
        return codex_confined(CodexSettings(deny_read=deny), Path(ws), [sys.executable, "-c", code, *args])


def _sandbox() -> Check:
    """Run a command in the agent's sandbox profile and confirm Merlin's source is unreadable."""
    if shutil.which("codex") is None:
        return Check("sandbox hides Merlin's source", "skip", "codex CLI missing")
    from merlin.agent.architect import merlin_source

    source = merlin_source()
    proc = _in_sandbox((source,), f"open({str(source / '__init__.py')!r}).read(); print('READABLE')")
    if "READABLE" in proc.stdout:
        return Check("sandbox hides Merlin's source", "fail", "the agent's sandbox could read Merlin's source")
    if "PermissionError" not in proc.stderr:
        return Check("sandbox hides Merlin's source", "fail", (proc.stderr or proc.stdout).strip()[-300:])
    return Check("sandbox hides Merlin's source", "ok", f"{source}: Permission denied inside the sandbox")


def _grader_probe(*, native=False) -> None:
    """Exercise the symbolic input path in the exact interpreter used to grade."""
    from merlin.runtime.abi import signature
    from merlin.verification import reference, rows, whole_program

    source = "func.func @forward(%x: tensor<2xi32>) -> tensor<2xi32> { return %x : tensor<2xi32> }"
    inputs = whole_program.elements(signature(source))
    _, (result,) = rows.Tensors(reference.parse(source), inputs).run()
    if result.tolist() != [inputs.first[0], inputs.first[0] + 1] or not callable(rows.pairs):
        raise RuntimeError("symbolic verifier lost input identity")
    if native:
        from merlin.runtime.toolchain import Tools

        Tools.find()
    print(json.dumps({"passed": True, "checks": [{"name": "import", "passed": True}]}))


def _grader_python(*, native=False) -> Check:
    from merlin.agent.config import GradeTier
    from merlin.agent.nodes.steps.grade import CommandGrader

    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "imports.py"
        script.write_text(f"from merlin.agent.doctor import _grader_probe\n_grader_probe(native={native!r})\n")
        verdict = CommandGrader(GradeTier("doctor", ("{python}", str(script)), Path(d), 60)).grade(Path(d), 0, Path(d))
    name = "panel grader toolchain" if native else "graders can import Merlin"
    return Check(name, "ok" if verdict.passed else "fail", verdict.error or sys.executable)


def _mlir() -> Check:
    from merlin.common.paths import mlir_dir

    found = mlir_dir()
    return Check(
        "MLIR toolchain (C++ repositories)", "info",
        str(found) if found else "not found: run third_party/build-llvm.sh and set MERLIN_MLIR_INSTALL",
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


def _probe_design(spec: Path, deny: tuple[Path, ...], *, supplied: bool = False) -> Check:
    """Use the same argument list and sandbox exclusions as the author."""
    name = "design_inspect reads the public compiler spec"
    bound = {"spec": spec} if supplied else {}
    args = {} if supplied else {"spec": str(spec)}
    _, (reply,), problem = _broker_hides("design", bound, deny, [("design_inspect", args)])
    if problem:
        return Check(name, "fail", problem)
    text = "".join(c.get("text", "") for c in reply.get("content", []))
    if reply.get("isError"):
        return Check(name, "fail", text.strip()[-300:])
    summary = json.loads(text)
    return Check(name, "ok", f"{summary['target']}, {summary['instructions']} instructions")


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
    if not models:
        return Check(name, "fail", "empty development catalog")
    # Verify the detailed lookup too. Listing counts does not read the
    # referenced search graph or validate its digest.
    first = next(iter(models))
    _, detail = _broker_calls("development", bound, deny, [("development_choices", {"program": first})])
    text = detail["content"][0]["text"]
    if detail.get("isError"):
        return Check(name, "fail", text)
    program = json.loads(text).get(first, {})
    if "device_alternatives" not in program:
        return Check(name, "fail", "missing program details")
    return Check(name, "ok", f"verified {first}, {len(models)} programs on first page")


PROBES: dict[str, Callable[[dict[str, Path], tuple[Path, ...]], Check]] = {
    "design": lambda bound, deny: _probe_design(bound["spec"], deny, supplied=True),
    "circt": _probe_circt, "cca": _probe_cca, "development": _probe_development,
}


def _in_claude_sandbox(config, deny: tuple[Path, ...], paths: Sequence[str]) -> subprocess.CompletedProcess:
    """Run ``READ`` in the sandbox of a Claude author's commands."""
    from merlin.agent.codex.runners.claude import ClaudeRunner

    settings = dataclasses.replace(config.codex, deny_read=deny, read=tuple(config.inputs.values()))
    with tempfile.TemporaryDirectory() as ws:
        try:
            output = ClaudeRunner(settings, Path(ws), "").confined([sys.executable, "-I", "-S", "-c", READ, *paths])
            return subprocess.CompletedProcess([], 0, output, "")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return subprocess.CompletedProcess([], 1, "", f"{exc}\n{getattr(exc, 'stderr', None) or ''}")


def _sandbox_hides_inputs(config, deny: tuple[Path, ...]) -> Check:
    """Exercise sandbox denial for bound inputs and declared private artifacts."""
    from merlin.agent.architect import grader_inputs, private_tool_inputs

    protected = grader_inputs(config)
    name = ("sandbox hides broker and grader inputs" if config.private_inputs or protected
            else "sandbox hides the tool inputs")
    unset = [b.problem for b in config.tool_inputs if b.problem]
    if unset:
        return Check(name, "fail", "; ".join(unset) + ": cannot hide it from any arm")
    supplied = private_tool_inputs(config)
    declared = (*supplied, *config.private_inputs, *config.codex.deny_read, *protected)
    paths = list(dict.fromkeys(str(path.resolve()) for path in declared if path.exists()))
    if not paths:
        return Check(name, "skip", "no bound input exists on this machine")
    if config.codex.runner == "claude":
        proc = _in_claude_sandbox(config, deny, paths)
    elif shutil.which("codex") is None:
        return Check(name, "skip", "codex CLI missing")
    else:
        proc = _in_sandbox(deny, READ, *paths)
    found = results(proc.stdout)
    leaked = [p for p in paths if found.get(p) == "READABLE"]
    # A sandbox can replace a hidden parent with an empty mount. A child that
    # exists outside the sandbox is then reported missing by the read probe.
    unclear = [p for p in paths if found.get(p) not in ("READABLE", "EMPTY", "PermissionError")
               and not (found.get(p) == "FileNotFoundError" and Path(p).exists()
                        and any(parent in Path(p).parents for parent in deny))]
    if leaked:
        return Check(name, "fail", f"readable: {', '.join(leaked)}")
    if unclear:
        detail = "\n".join(f"{found.get(path, 'no result')}: {path}" for path in unclear)
        if proc.stderr.strip():
            detail += "\n" + proc.stderr.strip()[-300:]
        return Check(name, "fail", detail)
    return Check(name, "ok", f"{len(paths)} paths inaccessible inside the sandbox")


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
        if ("design" in grant.names and "design" not in supplied
                and config.oot and config.oot.design_input):
            if "public_design" not in probed:
                probed["public_design"] = _probe_design(config.inputs[config.oot.design_input], deny)
            checks.append(probed["public_design"])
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
        checks.append(_compiler_imports(config.compiler_profile, deny, bool(config.oot and config.oot.author_lowering)))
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


def _compiler_imports(profile: str, deny: tuple[Path, ...], author: bool = False) -> Check:
    """Run the actual Python imports the author and the compiled snapshot can access. An author who writes the
    lowering imports the library entries shown on a second design, and neither the planner nor the other entries."""
    name = f"{profile} compiler sandbox imports"
    if shutil.which("codex") is None:
        return Check(name, "skip", "codex CLI missing")
    modules = {"typing_extensions": True, "xdsl.dialects.builtin": profile != "native",
               "merlin.compiler.target.systolic.dense.products": profile in ("optimized", "planner") and not author,
               "merlin.compiler.target.systolic.dense.passes": profile == "optimized" and not author}
    if author and profile == "optimized":
        from merlin.library import offered

        modules.update({row["call"].partition(":")[0]: True for row in offered().values()})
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


def _runners(path: Path) -> set[str]:
    from merlin.agent.config import ConfigError, load_config, read_settings
    from merlin.agent.study import load_study

    try:
        if "arms" not in read_settings(path):
            return {load_config(path).codex.runner}
        return {load_config(source.path, variant=source.variant).codex.runner for source in load_study(path).run_configs}
    except (ConfigError, OSError, json.JSONDecodeError):
        return set()


def _config(path: Path, levels: Sequence[int] = ()) -> list[Check]:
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
                        checks.extend(_config_checks(
                            load_config(source.path, variant=source.variant), experiments, study.parallel
                        ))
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
    from merlin.agent.architect import (
        allow_problem,
        hidden_paths,
        input_problem,
        resolve_grant,
    )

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
    if (config.oot and config.oot.author_lowering
            and any("merlin.oot" in t.argv and "grade-panel" in t.argv for t in config.tiers)):
        # Fresh scaffolds use the default host profile. A pinned simulator
        # alone does not supply the compiler and runtime used to link a panel.
        checks.append(_grader_python(native=True))
    named = {level for tier in config.tiers for flag, level in zip(tier.argv, tier.argv[1:])
             if flag in ("--fidelity", "--escalate")}
    for level in sorted(named) if target else ():
        from merlin.oot.engines import ToolsMissing, select

        design = config.inputs.get(config.oot.design_input if config.oot else "DESIGN")
        if design is not None and design.name == "spec":
            design = design.parent
        try:
            timing = select(target, fidelity=level, design=design)
            pinned = timing.engine_build.get("pinned")
            checks.append(Check(f"{level} engine", "ok" if pinned else "fail",
                                f"{timing.engine.name} · {timing.engine_build['state']}"))
        except (OSError, ValueError, ToolsMissing) as exc:
            checks.append(Check(f"{level} engine", "fail", str(exc)))
    if target:
        engines = {tier.argv[tier.argv.index("--confirm-engine") + 1]
                   for tier in config.tiers if "--confirm-engine" in tier.argv}
        for name in sorted(engines):
            try:
                rtl = select(target, engine=name, design=design)
                valid = rtl.engine.fidelity == "cycle-accurate" and rtl.engine_build.get("pinned")
                checks.append(Check("runtime confirmation", "ok" if valid else "fail", f"{name} · {rtl.engine.fidelity}"))
            except (OSError, ValueError, ToolsMissing) as exc:
                checks.append(Check("runtime confirmation", "fail", str(exc)))
    if c.runner == "claude":
        problem = allow_problem(config)
        checks.append(Check("what a Claude author may read", "fail" if problem else "ok", problem or "MERLIN_AGENT_ALLOW"))
    deny = hidden_paths(config)
    for name, path in config.inputs.items():
        problem = input_problem(path, deny, config.codex.runner)
        checks.append(Check(f"the author can read {name}", "fail" if problem else "ok", problem or str(path)))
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


def run(config: Path | None = None, levels: Sequence[int] = ()) -> list[Check]:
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
    if checks[0].status == "fail" and config is not None and _runners(config) == {"claude"}:
        checks[0] = Check("codex CLI", "skip", "the claude runner does not use it; the sandbox checks here need it")
    return checks
