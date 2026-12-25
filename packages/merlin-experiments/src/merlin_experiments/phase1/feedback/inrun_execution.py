"""Grade inside an authoring run without repeating input custody on every compiler call.

``MERLIN_INRUN_GRADING=lean`` selects it for loop grades and author self-checks.
The original executor derives the compiler sandbox once per frozen input bundle;
later calls reuse those exact arguments with only the call's scratch directory
and package path replaced. The candidate tree is hashed when a grade starts and
ends. ``MERLIN_INRUN_GRADE_PROCESSES`` spreads capsules over helper interpreters,
because one interpreter runs the grader's Python on about two cores.
Every numerical, trace and host-work check of the grader is unchanged.

This is feedback, not qualification. The frozen compiler is still graded once by
the original executor, which re-verifies its inputs around every call.
"""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import functools
import hashlib
import json
import multiprocessing
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from merlin.common import bwrap_args, cpu_pool
from merlin.common.tree_hash import hash_tree
from merlin.oot.repository.driver import CompileSandbox
from merlin.runtime.backends.chipyard_rocc_bound import reusing_verified_semantics
from merlin.targetgen import package_runtime as P

ENV = "MERLIN_INRUN_GRADING"
PROCESSES_ENV = "MERLIN_INRUN_GRADE_PROCESSES"
SCHEMA = "merlin.phase1.recorded_compile_sandbox.v1"
_SCRATCH, _PACKAGE = "@scratch@", "@package@"


def enabled() -> bool:
    choice = os.environ.get(ENV) or "full"
    if choice not in ("full", "lean"):
        raise ValueError(f"{ENV} requires full or lean")
    if choice == "full":
        return False
    from merlin_experiments.phase2 import external_resources

    from .. import joint_control

    # Both own additional custody that a recorded sandbox does not carry.
    return joint_control.selected() is None and external_resources.active_resource_boundary() is None


def supports(candidate) -> bool:
    """A package with a declared build writes its own tree, so it keeps the original executor."""
    manifest = Path(candidate) / "manifest.yaml"
    if not manifest.is_file():
        return False
    build = (yaml.safe_load(manifest.read_bytes()) or {}).get("build") or {}
    return not any(build.get(name) for name in ("configure", "command"))


@dataclass(frozen=True)
class RecordedSandbox(CompileSandbox):
    """The original package policy's own arguments, for one package and one scratch directory."""

    recorded: tuple[str, ...] = ()
    env_prefix: str = ""
    package: Path = Path()

    def _place(self, token: str) -> str:
        return token.replace(_SCRATCH, str(self.writable[-1])).replace(_PACKAGE, str(self.package))

    def argv(self) -> list[str]:
        return [self._place(token) for token in self.recorded]

    def environment(self) -> str:
        return self._place(self.env_prefix)

    def document(self) -> dict:
        return {"schema": SCHEMA, "argv": list(self.recorded), "env_prefix": self.env_prefix}

    @classmethod
    def load(cls, path, package) -> RecordedSandbox:
        document = json.loads(Path(path).read_text())
        if document.get("schema") != SCHEMA:
            raise ValueError("recorded compile sandbox has another schema")
        return cls(
            denied=(),
            recorded=tuple(document["argv"]),
            env_prefix=document["env_prefix"],
            package=Path(package).resolve(),
        )


def record(executor, *, candidate, path) -> None:
    """Derive the policy with the original executor and store it without this call's two paths."""
    from merlin_experiments.phase2.campaign import _verify_frozen_policy

    with tempfile.TemporaryDirectory(prefix="policy-", dir=executor.work_root) as temporary:
        scratch, package = Path(temporary).resolve(), Path(candidate).resolve()
        policy = executor._policy(scratch, package)
        _verify_frozen_policy(policy)

        def generic(token):
            return token.replace(str(scratch), _SCRATCH).replace(str(package), _PACKAGE)

        document = {
            "schema": SCHEMA,
            "argv": [generic(token) for token in policy.argv],
            "env_prefix": generic(policy.env_prefix or ""),
        }
    if any(str(executor.work_root) in token for token in (*document["argv"], document["env_prefix"])):
        raise ValueError("compile sandbox still names the request that recorded it")
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(document))
    os.replace(staged, path)


def _identity(manifest: Path, workspace: Path, descriptor: Path) -> str:
    """The frozen bundle, its materialized snapshot and the target it was admitted for."""
    from merlin.common.bundle_snapshot import MARKER, bundle_snapshot_root

    digest = hashlib.sha256()
    for path in (manifest, bundle_snapshot_root(Path(workspace)) / MARKER, descriptor):
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


def recorded_sandbox(*, manifest, workspace, descriptor, candidate, original) -> RecordedSandbox:
    """Reuse this bundle's recorded sandbox, deriving it once under ``original()``."""
    manifest = Path(manifest)
    path = manifest.parent / "_qa_work/compile_sandbox" / (_identity(manifest, workspace, descriptor) + ".json")
    if not path.is_file():
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with path.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                with original():
                    record(P.active_package_executor(), candidate=candidate, path=path)
    return RecordedSandbox.load(path, candidate)


class InRunExecutor:
    """Run package entrypoints in a recorded sandbox under the shared CPU allowance."""

    def __init__(self, sandbox: RecordedSandbox, work_root, *, original=None):
        self.sandbox, self.work_root, self.original = sandbox, Path(work_root), original
        self.work_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._processes, self._pool, self._pool_lock = int(os.environ.get(PROCESSES_ENV) or 0), None, threading.Lock()

    def _helpers(self):
        with self._pool_lock:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    self._processes,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_open_helper,
                    initargs=(self.sandbox, self.work_root),
                )
            return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)

    def grade_capsule(self, capsule, package_dir, *, target, adapters, **arguments):
        """Grade one operator capsule in a helper interpreter; ``None`` keeps it in this one."""
        from merlin.targetgen import tier_policy
        from merlin.targetgen.owned_host_leaf_execution import selected_host_leaf
        from merlin.targetgen.owned_host_slice_execution import selected_source_slice

        from . import operator_child as OC

        if self.original is not None and (capsule.get("kind") == "model" or selected_source_slice(capsule)):
            return self._whole_model(capsule, package_dir, target=target, adapters=adapters, **arguments)
        if self._processes < 2 or capsule.get("kind") == "model" or selected_host_leaf(capsule):
            return None
        if not all(map(OC.is_original, (adapters or {}).values())):
            return None  # a wrapped simulator holds live state that a helper cannot rebuild
        selection = OC.adapter_selection(adapters, target=target)
        row = (
            self._helpers()
            .submit(
                _grade_in_helper,
                {
                    **arguments,
                    "capsule": OC._capsule_document(capsule),
                    "package_dir": str(package_dir),
                    "target": target,
                    "adapters": selection,
                    "costs": {tier: tier_policy.observed_cost(target, tier) for tier in selection},
                },
            )
            .result()
        )
        for tier, seconds in OC.completed_tier_costs(row).items():
            tier_policy.record_cost(target, tier, seconds)
        return row

    def _whole_model(self, capsule, package_dir, *, target, adapters, contract, **arguments):
        """Grade a whole program under the original executor, whose sealed capability its child requires."""
        from merlin.targetgen import capsule_runner

        def graded():
            P._EXECUTOR.set(None)
            with self.original():
                package = P.load_package(package_dir, contract=contract)
                P.integrity_scan(package)
                P.build_package(package)
                with capsule_runner._original_capsule_worker_scope():
                    return capsule_runner.run_capsule(
                        capsule,
                        package_dir,
                        run_id=capsule["name"],
                        contract=contract,
                        oracle_adapters=adapters,
                        pkg=package,
                        target=target,
                        **arguments,
                    )

        # A copied context: this worker's own capsules keep the recorded sandbox.
        return contextvars.copy_context().run(graded)

    def _admit(self, package):
        if Path(package.directory).resolve() != self.sandbox.package:
            # The grader may stage a private copy of the same compiler.
            return replace(self.sandbox, package=Path(package.directory).resolve())
        return self.sandbox

    def build_package(self, package, *, timeout=1800):
        build = package.manifest.get("build") or {}
        if any(build.get(name) for name in ("configure", "command")):
            raise ValueError("a package with a declared build requires the original executor")

    def run_entrypoint(
        self,
        package,
        name,
        input_mlir,
        output_json=None,
        *,
        timeout=600,
        invocation_directory=None,
        write_bytecode=False,
        artifact_profile=None,
    ):
        from merlin_experiments.phase2.functional_guard_execution import copy_plain_file

        from .compiler_profile_runtime import _checkpoint_command_admission

        if write_bytecode:
            raise ValueError("profile execution cannot write Python bytecode into immutable compiler source")
        P._admit_artifact_protocol(package, artifact_profile)
        _checkpoint_command_admission()
        with tempfile.TemporaryDirectory(prefix="call-", dir=self.work_root) as temporary:
            scratch = Path(temporary).resolve()
            incoming = scratch / "input.mlir"
            outgoing = scratch / "output.json" if output_json is not None else None
            copy_plain_file(input_mlir, incoming)
            protocol = {} if artifact_profile is None else {"artifact_profile": artifact_profile}
            argv = P._resolve_argv(package, name, incoming, outgoing, **protocol)
            if P._needs_interpreter(package, argv):
                argv = [sys.executable, *argv]
            with cpu_pool.shared_compute_pool():
                result = self._run(self._admit(package).with_scratch(scratch), incoming, argv, timeout=timeout)
            if outgoing is not None and (outgoing.exists() or outgoing.is_symlink()):
                copy_plain_file(outgoing, output_json, output=True)
        return result

    @staticmethod
    def _run(sandbox, incoming, argv, *, timeout):
        prefix = [*sandbox.argv(), "--ro-bind", str(incoming), str(incoming)]
        scratch = shlex.quote(str(sandbox.writable[-1]))
        script = sandbox.environment() + f'export TMPDIR={scratch}; exec "$@"'
        command = [*prefix, "--chdir", str(sandbox.package), "bash", "-c", script, "original-package", *argv]
        with bwrap_args.argument_transport(command, policy_end=len(prefix) + 2) as selected:
            with subprocess.Popen(
                list(selected.command),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                pass_fds=selected.pass_fds,
                start_new_session=True,
            ) as process:
                try:
                    stdout, stderr = process.communicate(timeout=timeout)
                except BaseException:
                    # The policy's own process namespace dies with its launcher.
                    os.killpg(process.pid, signal.SIGKILL)
                    raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


#: The controller's sandbox, rebuilt once per helper interpreter.
_HELPER_EXECUTOR = None


def _open_helper(sandbox, work_root):
    from merlin.targetgen import capsule_runner

    global _HELPER_EXECUTOR
    capsule_runner._die_with_parent()
    os.environ[PROCESSES_ENV] = "0"
    _HELPER_EXECUTOR = InRunExecutor(sandbox, work_root)


@functools.cache
def _helper_inputs(package_dir, contract, target, adapters):
    from .grade_pool import _rebuild_adapters

    package = P.load_package(package_dir, contract=contract)
    P.integrity_scan(package)
    return package, _rebuild_adapters(json.loads(adapters), target)


def _grade_in_helper(job):
    from merlin.targetgen import capsule_runner, tier_policy

    capsule, target, contract = job["capsule"], job["target"], job["contract"]
    # The scope refuses a missing executor, so no job can reach an unsandboxed compiler.
    with P.scoped_package_executor(_HELPER_EXECUTOR), reusing_verified_semantics():
        package, adapters = _helper_inputs(job["package_dir"], contract, target, json.dumps(job["adapters"]))
        for tier, seconds in job["costs"].items():
            tier_policy.record_cost(target, tier, seconds)
        return capsule_runner.run_capsule(
            capsule,
            job["package_dir"],
            runs_root=job["runs_root"],
            run_id=capsule["name"],
            contract=contract,
            oracle_adapters=adapters,
            pkg=package,
            timeout=job["timeout"],
            target=target,
            suite=job["suite"],
            dtype=job["dtype"],
            no_oracle=job["no_oracle"],
            workers=job["workers"],
        )


@contextlib.contextmanager
def execution(*, manifest, workspace, descriptor, candidate, work_root, original):
    """Grade ``candidate`` in the recorded sandbox and refuse a tree that changed meanwhile."""
    candidate = Path(candidate)
    before = hash_tree(candidate)["sha256"]
    sandbox = recorded_sandbox(
        manifest=manifest, workspace=workspace, descriptor=descriptor, candidate=candidate, original=original
    )
    with (
        contextlib.closing(InRunExecutor(sandbox, work_root, original=original)) as executor,
        P.scoped_package_executor(executor),
        reusing_verified_semantics(),
    ):
        yield
    if hash_tree(candidate)["sha256"] != before:
        raise ValueError("candidate compiler changed while it was graded")
