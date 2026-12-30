"""Invoke a declared OOT compiler with its input context and validate the returned stages."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common import cpu_pool
from merlin.common.paths import readable_roots
from merlin.infra import phase_usage
from merlin.common.digest import sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.infra.toolchains import ToolNotFound
from merlin.oot.repository.manifest import DEVICE_IMAGE, PLACED_INPUTS, MANIFEST, OUTPUT, load
from merlin.runtime.artifact import check_artifact

COMPILE_SCHEMA = "merlin.oot.compile"
SANDBOX_TRIES = 5  # A hidden file of another process can vanish while bubblewrap covers it.
SYSTEM = ("/bin", "/etc", "/lib", "/lib64", "/nix/store", "/sbin", "/usr")


class SandboxLaunchError(Exception):
    """The grader could not start its sandbox. No compiler result is available."""


def _followed(path: Path):
    """Each link followed on the way to what ``path`` names, then what it names."""
    while link := next((part for part in (*reversed(path.parents), path) if part.is_symlink()), None):
        yield link
        path = Path(os.path.normpath(link.parent / os.readlink(link) / path.relative_to(link)))
    yield path


def confined(read=(), write=(), deny=(), environment=None) -> dict[str, str]:
    """The Codex filesystem table of a confined command: the system, the machine's tools and ``read``.

    It writes its working folder and ``write``. Nothing else exists for it, so no list of what to hide has to be complete. A denied path stays
    hidden inside a readable one and behind a link to it, and a writable path stays open inside a denied one.
    """
    # Codex's own: its sandbox helper, its program and the search tool it puts on a command's PATH.
    settings = os.environ if environment is None else environment
    program = shutil.which("codex", path=settings.get("PATH"))
    package = [Path(program).resolve().parent, Path(program).resolve().parents[1] / "codex-path"] if program else []
    helper = [Path(settings.get("CODEX_HOME") or Path.home() / ".codex") / "tmp", *package]
    hidden = {form for path in map(Path, deny) for form in (path.absolute(), path.resolve())}
    ways = (list(_followed(path.absolute())) for path in (*readable_roots(environment), *helper, *map(Path, read)) if path.exists())
    roots = {form for way in ways if not any(hidden.intersection((form, *form.parents)) for form in way) for form in way}
    writable = {Path(path).resolve() for path in write}
    table = {":minimal": "read", ":project_roots": "write"}
    # A nested read mount would turn part of the compiler's scratch directory read-only.
    mounted = roots | writable
    table.update((str(path), "read") for path in sorted(roots) if not mounted.intersection(path.parents))
    table.update((str(path), "write") for path in sorted(writable))
    table.update((str(path), "deny") for path in sorted(hidden))
    return table


@dataclass(frozen=True)
class CompileSandbox:
    denied: tuple[Path, ...]
    writable: tuple[Path, ...] = ()

    def with_scratch(self, scratch: Path) -> CompileSandbox:
        """Expose only this case's generated source and outputs inside a masked temp root."""
        return replace(self, writable=(*self.writable, scratch.resolve()))

    def argv(self, cwd: Path, read=(), environment=None) -> list[str]:
        """A bubblewrap prefix with no network, in which only the paths that :func:`confined` grants exist."""
        # A missing path has nothing to hide during one compile.
        access = confined(read, self.writable, (path for path in self.denied if path.exists()), environment)
        del access[":minimal"], access[":project_roots"]
        granted = {path: "read" for path in SYSTEM if os.path.exists(path)} | access | {str(cwd.resolve()): "write"}
        access = granted | {path: mode for path, mode in access.items() if mode == "deny"}
        mounts = []
        for path, mode in sorted(access.items(), key=lambda row: len(Path(row[0]).parts)):
            if mode == "deny":
                if os.path.realpath(path) == path:  # what a link names is denied under its own name
                    mounts += ["--tmpfs", path] if os.path.isdir(path) else ["--ro-bind", "/dev/null", path]
            elif mode == "write":
                mounts += ["--bind", path, path]
            elif not set(SYSTEM).intersection(map(str, Path(path).parents)):
                mounts += ["--symlink", os.readlink(path), path] if os.path.islink(path) else ["--ro-bind", path, path]
        return ["bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--unshare-ipc", "--dev", "/dev",
                "--proc", "/proc", "--tmpfs", "/tmp", *mounts, "--remount-ro", "/", "--"]


@contextlib.contextmanager
def _own_folders(jail: CompileSandbox | None, values: dict):
    """The jail of one command: it writes its output folder, and its temporary files go to a folder of its own."""
    with contextlib.ExitStack() as stack:
        if jail is not None:
            own = jail.writable or (Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="merlin-confined-"))),)
            # A second writable mount below scratch would shadow the empty output
            # directory with sandbox placeholders, preventing atomic publication.
            output = Path(values["out"]).resolve() if "out" in values else None
            if output and not any(output.is_relative_to(path.resolve()) for path in own):
                own = (output, *own)
            jail = replace(jail, writable=own)
        yield jail


@contextlib.contextmanager
def _compile_env(repo, values, env, *, temporary_parent=None):
    """Hand the OOT driver legal regions for this input without importing Merlin inside the sandbox."""
    environment = cpu_pool.child_env({**os.environ, **(env or {})})
    if temporary_parent is not None:  # confined: the launcher's temporary folder is not the candidate's to read
        environment["TMPDIR"] = str(temporary_parent)
    from merlin.infra import build_receipts

    for name in (phase_usage.LOG_ENV, build_receipts.ENV, "MERLIN_PROGRESS_TIER", "MERLIN_ROUND_DIR",
                 "MERLIN_SNAPSHOT_DIGEST", "MERLIN_DEVELOPMENT_PROGRESS"):
        environment.pop(name, None)
    descriptor = repo / "compiler-provider.json"
    if descriptor.exists() or descriptor.is_symlink():
        raise ValueError("a compiler must implement target lowering in its own repository")
    if environment.get("MERLIN_COMPILER_PROFILE") == "native":
        environment.pop("MERLIN_DISPATCH_CANDIDATES", None)
        environment.pop("PYTHONPATH", None)
        yield environment
        return
    design = environment.get("MERLIN_OOT_DESIGN")
    environment.pop("MERLIN_DISPATCH_CANDIDATES", None)
    if not design or "input" not in values or "context" in values:
        yield environment
        return
    if (repo / MANIFEST).exists() and load(repo).input in PLACED_INPUTS:
        yield environment
        return
    from merlin.compiler.discovery import discover
    from merlin.compiler.placement import place
    from merlin.contracts import load_design
    from merlin.oot.repository.hooks import recipe_of

    source = Path(values["input"]).read_bytes()
    unit = load_design(Path(design))
    text = source.decode()
    candidates = discover(unit, text)
    # Both views refer to exactly the operations handed to the prepared-input driver.
    recipe = recipe_of(Path(values["bundle"])) if values.get("bundle") else None
    candidates["dispatch_search"] = place(text, [unit], {"automatic": {"priority": "device_first"}},
                                          tile_recipe=recipe["recipe"] if recipe else None).search
    candidates["input_sha256"] = hashlib.sha256(source).hexdigest()
    with tempfile.TemporaryDirectory(prefix="merlin-dispatch-", dir=temporary_parent) as temporary:
        path = Path(temporary) / "candidates.json"
        path.write_text(json.dumps(candidates))
        environment["MERLIN_DISPATCH_CANDIDATES"] = str(path)
        yield environment


@contextlib.contextmanager
def _context(argv, repo: Path, values: dict, environment: dict, *, temporary_parent=None):
    """``values`` plus ``context``: the ``merlin.oot.context`` file, when the command asks for ``{context}``.

    A caller compiling part of a model passes ``bundle`` in ``values`` so the context carries its recipe."""
    if not any("{context}" in a for a in argv) or "context" in values:
        yield values
        return
    from merlin.oot.repository.hooks import context_file, recipe_of

    recipe = recipe_of(Path(values["bundle"])) if values.get("bundle") else None
    manifest = load(repo)
    design = environment.get("MERLIN_OOT_DESIGN")
    source = Path(values["input"]) if "input" in values else None
    if design is None and manifest.outlined_dispatches and source is not None:
        from merlin.oot.designs import root

        design = root() / manifest.target / "spec"
    with context_file(repo, manifest, recipe=recipe, design=design, source=source,
                      candidates=environment.get("MERLIN_DISPATCH_CANDIDATES"), directory=temporary_parent) as path:
        yield {**values, "context": str(path)}


def run_command(
    argv: tuple[str, ...], repo: Path, values: dict[str, str], timeout_s: float,
    jail: CompileSandbox | None = None, env: dict | None = None
) -> str:
    """Run a manifest command (with ``env`` added to the environment); return "" on success, else why it failed."""
    values = {"python": sys.executable, "repo": str(repo), **values}
    deadline = time.monotonic() + timeout_s
    try:
        with (_own_folders(jail, values) as jail,
              _compile_env(repo, values, env, temporary_parent=jail and jail.writable[-1]) as environment,
              _context(argv, repo, values, environment, temporary_parent=jail and jail.writable[-1]) as supplied,
              _command_design_context(repo, supplied, environment, jail and jail.writable[-1]) as invocation):
            command = [a.format(**invocation) if "{" in a else a for a in argv]
            jailed = command
            if jail is not None:
                # The jail already holds the resolved exclusions. Passing the
                # launcher's path lists again leaks private filenames and can
                # exhaust execve's per-string budget on large studies.
                environment.pop("MERLIN_LOOP_DENY", None)
                environment.pop("MERLIN_AGENT_DENY", None)
                environment.pop("CODEX_HOME", None)
                handed = {path for path in map(Path, invocation.values()) if path.is_absolute() and path.exists()}
                for key in ("MERLIN_OOT_DESIGN", "MERLIN_DISPATCH_CANDIDATES"):
                    if path := environment.get(key):
                        handed.add(Path(path).resolve())
                # Keep sandbox startup errors separate from compiler stderr.
                # Only this fixed wrapper is shell text. Pass all user arguments
                # unchanged, including quotes and whitespace, through "$@".
                marker = "merlin-compiler-started\n"
                wrapper = 'printf "%s" "$1" >&2; shift; exec "$@"'
                command = ["/bin/sh", "-c", wrapper, "merlin-compile", marker, *command]
            for _ in range(SANDBOX_TRIES if jail is not None else 1):
                if jail is not None:
                    jailed = [*jail.argv(repo, handed, environment), *command]
                with phase_usage.launch("compile", jailed, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env=environment, start_new_session=True) as proc:
                    try:
                        stdout, stderr = proc.communicate(timeout=max(0, deadline - time.monotonic()))
                    except BaseException:
                        _stop_compile(proc)
                        raise
                if jail is None or marker in stderr:
                    break
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s:.0f}s"
    except (OSError, ValueError) as exc:
        if jail is not None and isinstance(exc, OSError) and exc.errno == errno.E2BIG:
            raise SandboxLaunchError("compiler sandbox exceeded the OS argument limit") from exc
        return f"could not invoke {argv[0]}: {exc}"
    if jail is not None:
        startup, started, compiler_stderr = stderr.partition(marker)
        if not started:
            raise SandboxLaunchError(f"compiler sandbox failed to start (exit {proc.returncode}): {startup[-512:]}")
        stderr = compiler_stderr
    if proc.returncode != 0:
        lines = (stderr or stdout).strip().splitlines()
        errors = [line.strip() for line in lines if "error" in line.lower()]
        return f"exit {proc.returncode}: " + " | ".join(errors[-2:] or lines[-3:])
    return ""


@contextlib.contextmanager
def _command_design_context(repo, values, environment, directory):
    """Expose the selected design as data to a compiler that consumes the shared commands level."""
    from merlin.oot.repository.manifest import SHARED_COMMANDS

    if ("context" not in values or directory is None or not (repo / MANIFEST).is_file()
            or not any(row.name == SHARED_COMMANDS for row in load(repo).dialects)):
        yield values
        return
    from merlin.contracts import load_design
    from merlin.contracts.io import write_design

    context = json.loads(Path(values["context"]).read_text())
    with tempfile.TemporaryDirectory(prefix="merlin-command-design-", dir=directory) as temporary:
        parent = Path(temporary)
        for target, original in context.get("designs", {}).items():
            design = load_design(original)
            if target != design.name:
                raise ValueError("compiler context design name differs from its declarations")
            snapshot = write_design(design, parent / target)
            context["designs"][target] = str(snapshot)
            if environment.get("MERLIN_OOT_DESIGN") == original:
                environment["MERLIN_OOT_DESIGN"] = str(snapshot)
        path = parent / "context.json"
        path.write_text(json.dumps(context))
        yield {**values, "context": str(path)}


def _stop_compile(proc: subprocess.Popen) -> None:
    # Bubblewrap may put the actual compiler in another session. Capture
    # descendants before killing the launcher and reparenting its children.
    with contextlib.ExitStack() as handles:
        pending = [proc.pid]
        while pending:
            pid = pending.pop()
            with contextlib.suppress(OSError):
                fd = os.pidfd_open(pid)
                handles.callback(os.close, fd)
                signal.pidfd_send_signal(fd, signal.SIGSTOP)
                handles.callback(_kill_child, fd)
                for thread in Path(f"/proc/{pid}/task").glob("*/children"):
                    with contextlib.suppress(OSError):
                        pending.extend(map(int, thread.read_text().split()))
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _kill_child(fd: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        signal.pidfd_send_signal(fd, signal.SIGKILL)


def check_compile_record(plan, out: Path, *, through: str | None = None, host_only: bool = False,
                         interface_text: str | None = None, interface_dialects=(), design=None, timeout_s=120,
                         input_sha256: str | None = None, lowering: dict | None = None,
                         lowering_source: str | None = None, input_adapter: dict | None = None,
                         jail: CompileSandbox | None = None) -> str:
    """Check compile.json against the (possibly composed) chain of ``plan``, a composition.Composition."""
    from merlin.oot.grading import forbidden
    from merlin.oot.repository import command_level, command_scf
    from merlin.oot.repository.hooks import (
        PASS_PROVENANCE, check_record, judge_library_passes, pass_provenance, staged_pass_names,
    )
    from merlin.oot.repository.hooks import load as load_hooks

    receipt = out / PASS_PROVENANCE
    receipt.unlink(missing_ok=True)
    (out / command_scf.FILENAME).unlink(missing_ok=True)

    try:
        policy = forbidden.load(plan.manifest.target, design)
    except ValueError as exc:
        return f"{forbidden.CODE}: {exc}"

    def artifact_problem(record):
        if policy is None or "artifact" not in record:
            return ""
        artifact = out / record["artifact"]
        if artifact.suffix == ".o":
            problem = forbidden.check_binary(artifact, policy, timeout_s=timeout_s)
        else:
            problem = forbidden.check_assembly(artifact.resolve(), policy, plan.root, timeout_s=timeout_s, jail=jail)
        return f"{forbidden.CODE}: {problem}" if problem else ""

    if os.environ.get("MERLIN_COMPILER_PROFILE") == "native":
        record = {"schema": COMPILE_SCHEMA, "artifact": "forward.o", "abi": "merlin.c"}
        if problem := check_artifact(record, out) or artifact_problem(record):
            return problem
        (out / "compile.json").write_text(json.dumps(record) + "\n")
        return ""
    try:
        record = json.loads((out / "compile.json").read_text())
    except FileNotFoundError:
        return "no compile.json written"
    except json.JSONDecodeError as exc:
        return f"compile.json is not JSON: {exc}"
    if record.get("schema") != COMPILE_SCHEMA:
        return f"compile.json schema is not {COMPILE_SCHEMA}"
    if record.get("through") != through:
        return "compile.json reports a different stopping level than requested"
    if through and (({"device_symbols", "artifact", "abi", "device_image", "dispatch_groups", command_scf.FIELD} & record.keys())
                    or record.get("physical_residency_claimed") is not False):
        return "a virtual tile receipt cannot report a physical artifact, ABI or residency"
    stages = record.get("stages") or []
    want = plan.levels[:plan.levels.index(through) + 1] if through else plan.levels
    got = [s.get("level") for s in stages]
    if got != want:
        return f"stages {got} do not follow the chain {want}"
    names = plan.dialects
    policy_dialects = [*names.values(), f"{policy.target}_isa"] if policy is not None else []
    for stage in stages:
        path = out / str(stage.get("ir", ""))
        if not path.resolve().is_relative_to(out.resolve()) or not path.is_file():
            return f"stage {stage['level']}: IR file {stage.get('ir')!r} is missing or empty"
        prefix = "llvm." if stage["level"] == OUTPUT else names[stage["level"]] + "."
        try:
            text = path.read_text()
            if not text.strip():
                return f"stage {stage['level']}: IR file {stage.get('ir')!r} is missing or empty"
            module = ir.parse_stage(text, timeout=timeout_s)
            operations = {ir.op_name(op) for op in module.walk()}
        except (OSError, ValueError, ParseError, ToolNotFound, subprocess.TimeoutExpired) as exc:
            return f"stage {stage['level']}: {stage['ir']} is not readable MLIR: {exc}"
        if policy is not None and (hits := forbidden.scan_module(module, policy, policy_dialects)):
            label = f"stage {stage['level']} ({stage['ir']})"
            return f"{forbidden.CODE}: {forbidden.describe_hit(label, hits[0], policy)}"
        if names.get(stage["level"]) == command_level.DIALECT:
            continue  # its operations are standard loops and calls; command_level judges what they compute
        # With zero placed calls the shared host compiler builds the entire
        # program. An empty device module is valid only with an empty binding
        # map. _materialize_host rederives every call from the placed source.
        empty_device = (host_only and stage["level"] == OUTPUT and interface_text is not None
                        and plan.manifest.host_compilation == "merlin" and record.get("device_symbols") == {}
                        and not list(module.ops))
        if (not any(op.startswith(prefix) for op in operations)
                and not (host_only and stage["level"] != OUTPUT) and not empty_device):
            return f"stage {stage['level']}: {stage['ir']} holds no {prefix}* operations, so this level was skipped"
    final = text
    hooks = load_hooks(plan.root, plan.manifest)
    payload = input_sha256 or (sha256_text(interface_text) if interface_text is not None else None)

    def library_verdicts():
        from merlin.contracts import load_design
        from merlin.oot.grading.input import design_path

        return judge_library_passes(hooks, record, plan, out,
                                    lambda: load_design(design_path(plan.manifest.target, design)))

    if through:
        if through == "commands":
            from merlin.compiler.lower.checks import check_schedules
            from merlin.contracts import load_design
            from merlin.oot.grading.input import design_path

            try:
                spec = load_design(design_path(plan.manifest.target, design))
                report = check_schedules(None, final, spec)
                if interface_text is None:
                    return "command inspection requires the placed program"
                command_level.verify_products(interface_text, None, None, final, spec, report=report,
                                              dialects=interface_dialects)
            except (KeyError, ValueError, ParseError, VerifyException) as error:
                return f"invalid command schedule: {error}"
        passes = staged_pass_names(hooks, through)
        if record.get("passes") != passes or any(op.startswith("merlin_iface.") for op in operations):
            return f"the {through} receipt does not describe the declared {through} conversion"
        if problem := check_record(hooks, record, plan):
            return problem
        problem, verdicts = library_verdicts()
        if problem:
            return problem
        write_pretty_json(receipt, pass_provenance(hooks, record, plan, payload,
                                                 lowering=lowering, lowering_source=lowering_source,
                                                 input_adapter=input_adapter, verdicts=verdicts))
        return ""
    image_output = plan.manifest.output == DEVICE_IMAGE
    remaining = {level: name for level, name in names.items() if not image_output or level != want[-1]}
    leftover = [p for p in ("linalg.", "tensor.", "merlin_iface.", *(n + "." for n in remaining.values()))
                if any(op.startswith(p) for op in operations)]
    if leftover:
        return f"the final stage is not fully lowered: it still holds {', '.join(x + '*' for x in leftover)} operations"
    reported = record.get("passes") or []
    missing = [s.conversion.pass_name for s in plan.steps if s.conversion.pass_name not in reported]
    if missing:
        return f"passes not reported in compile.json: {', '.join(missing)}"
    generated_host = "device_symbols" in record
    if generated_host:
        if (not plan.manifest.outlined_dispatches or plan.manifest.host_compilation != "merlin"
                or interface_text is None or image_output or record.get("abi") != "merlin.c"):
            return "device_symbols requires a placed program with shared host compilation"
        try:
            _materialize_host(record, out, interface_text, interface_dialects, module)
        except (KeyError, TypeError, OSError, ValueError, ParseError, VerifyException) as exc:
            return f"device symbols: {exc}"
    if image_output:
        from merlin.contracts import load_design
        from merlin.oot.grading.input import design_path
        from merlin.runtime.device_image import load_image

        if {"artifact", "abi", "host_graph", "dispatch_groups", "program_bindings"} & record.keys():
            return "a device image must use its image ABI"
        try:
            spec = load_design(design_path(plan.manifest.target, design))
            if spec.name != plan.manifest.target or record.get("input_sha256") != payload or payload is None:
                raise ValueError("device image design or input digest differs from the compile request")
            image = load_image(out / "compile.json", spec)
            artifact = image.record["device_image"]
            if artifact["path"] != "program.bin" or not isinstance(artifact.get("format"), str) or not artifact["format"]:
                raise ValueError("a device image must publish program.bin and declare its encoding format")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return f"device image: {exc}"
    if "dispatch_groups" in record and interface_text is None:
        return "grouped lowering requires the placed source to verify its ABI"
    if plan.manifest.host_compilation == "merlin":
        graph = record.get("host_graph")
        if record.get("abi") != "merlin.c" or not isinstance(graph, str) or not graph:
            return "shared host compilation requires a merlin.c host_graph file"
        path = (out / graph).resolve()
        if Path(graph).is_absolute() or not path.is_relative_to(out.resolve()) or not path.is_file():
            return "the host graph must be inside the compile directory"
        if interface_text is not None:
            from merlin.oot.repository.dispatch_checks import requirements, verify, verify_program

            dispatch_receipt = out / "dispatch-lowering.json"
            program_receipt = out / "program-schedule-lowering.json"
            for report in (dispatch_receipt, program_receipt):
                report.unlink(missing_ok=True)
            try:
                host = path.read_text()
                grouped = "dispatch_groups" in record
                placement = {}
                needed = requirements(interface_text, dialects=interface_dialects, placement=placement)
                if (placement.get("conditional")
                        and ("program_bindings" not in record or "artifact" in record)):
                    raise ValueError("conditional placement requires canonical program bindings and the verified LLVM stage")
                if grouped:
                    if "artifact" in record:
                        raise ValueError("grouped lowering must assemble the verified LLVM stage")
                    if not plan.manifest.outlined_dispatches:
                        raise ValueError("grouped bindings require outlined placed input")
                    from merlin.contracts import load_design
                    from merlin.oot.grading.input import design_path

                    spec = load_design(design_path(plan.manifest.target, design))
                    proof, covered = check_grouped_record(
                        record, spec, interface_text, host, final, interface_dialects
                    )
                    needed = {index: row for index, row in needed.items() if index not in covered}
                elif "program_bindings" in record:
                    from xdsl.dialects.llvm import FuncOp

                    defined = {op.sym_name.data for op in module.ops if isinstance(op, FuncOp) and op.body.blocks}
                    proof = verify_program(interface_text, host, record["program_bindings"], device_symbols=defined,
                                           dialects=interface_dialects)
                    proof["device_ir_sha256"] = sha256_text(final)
                else:
                    proof = None
                if "program_bindings" in record:
                    bindings = record["program_bindings"]
                    if record.get("dispatch_lowerings", {}) != {str(i): bindings[str(i)] for i in needed}:
                        raise ValueError("specialized dispatch bindings disagree with the program schedule")
                if needed:
                    evidence = verify(needed, host, record, module, device_sha256=sha256_text(final))
                    dispatch_receipt.write_text(json.dumps(evidence, indent=2) + "\n")
                if proof is not None:
                    program_receipt.write_text(json.dumps(proof, indent=2) + "\n")
            except (KeyError, TypeError, OSError, ValueError, ParseError, VerifyException) as exc:
                return f"dispatch lowering: {exc}"
    elif "host_graph" in record or "dispatch_groups" in record:
        return "declare host_compilation: merlin to return a host graph"
    if problem := check_record(hooks, record, plan) or check_artifact(record, out) or artifact_problem(record):
        return problem
    if command_level.DIALECT in names.values() and not host_only:
        from merlin.contracts import load_design
        from merlin.oot.grading.input import design_path

        try:
            if interface_text is None:
                raise ValueError("a checked command stage requires its placed source")
            command_level.check(out, record, names, load_design(design_path(plan.manifest.target, design)),
                                placed_text=interface_text, dialects=interface_dialects)
        except (KeyError, OSError, TypeError, ValueError, ParseError, VerifyException) as exc:
            return f"commands level: {exc}"
    problem, verdicts = library_verdicts()
    if problem:
        return problem
    if command_scf.FIELD in record:
        from merlin.contracts import load_design
        from merlin.oot.grading.input import design_path
        from xdsl.dialects.llvm import FuncOp

        if plan.manifest.host_compilation != "merlin" or "artifact" in record:
            return "command SCF publication requires a verified host graph and generated device LLVM stage"
        try:
            spec = load_design(design_path(plan.manifest.target, design))
            defined = {op.sym_name.data for op in module.ops if isinstance(op, FuncOp) and op.body.blocks}
            command_scf.verify_and_write(out, record, interface_text, spec, defined=defined,
                                         emitted={"device_ir": stages[-1]["ir"]},
                                         dialects=interface_dialects, input_sha256=payload)
        except command_scf.ERRORS as exc:
            return f"command SCF: {exc}"
    write_pretty_json(receipt, pass_provenance(hooks, record, plan, payload,
                                             lowering=lowering, lowering_source=lowering_source,
                                             input_adapter=input_adapter, verdicts=verdicts))
    if generated_host:
        from merlin.common.cache import write_artifact

        write_artifact(out / "compile.json", (json.dumps(record, indent=2) + "\n").encode())
    return ""


def _materialize_host(record, out, source, dialects, device):
    """The OOT process names its emitted routines. Merlin owns the host ABI and SCF."""
    from xdsl.dialects.llvm import FuncOp

    from merlin.common.cache import write_artifact
    from merlin.oot.repository.dispatch_checks import materialize_program

    if {"host_graph", "program_bindings", "dispatch_groups", "dispatch_lowerings", "artifact"} & record.keys():
        raise ValueError("choose either automatic host binding or a custom host adapter")
    defined = {op.sym_name.data for op in device.ops if isinstance(op, FuncOp) and op.body.blocks}
    placed, _, _, specialized = materialize_program(source, record["device_symbols"],
                                                   device_symbols=defined, dialects=dialects)
    placed.verify()
    path = out / "host.graph.mlir"
    write_artifact(path, ir.print_generic(placed).encode())
    record.update(host_graph=path.name, program_bindings=record.pop("device_symbols"),
                  dispatch_lowerings=specialized)


def check_grouped_record(record, design, source, host, device, dialects=()):
    """Decode JSON group membership before reconstructing the canonical host ABI."""
    from merlin.oot.repository.dispatch_checks import verify_grouped_program

    rows = record["dispatch_groups"]
    singletons = record.get("program_bindings")
    if (not isinstance(rows, list) or not rows or not isinstance(singletons, dict)
            or any(not isinstance(key, str) or not key.isascii() or not key.isdecimal()
                   or (key != "0" and key.startswith("0")) for key in singletons)):
        raise ValueError("grouped record requires dispatch groups and canonical singleton indices")
    groups, covered = {}, set()
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != {"indices", "symbol"}
                or not isinstance(row["indices"], list) or len(row["indices"]) < 2
                or any(type(index) is not int for index in row["indices"])):
            raise ValueError("grouped record has invalid group members")
        indices = tuple(row["indices"])
        if covered.intersection(indices):
            raise ValueError("grouped record contains overlapping dispatch groups")
        covered.update(indices)
        groups[indices] = row["symbol"]
    symbols = {int(index): symbol for index, symbol in singletons.items()}
    proof = verify_grouped_program(source, host, groups, symbols, design=design, device_ir=device, dialects=dialects)
    return proof, covered
