"""Recorded in-run compile sandbox; synthetic policies do not qualify hardware."""

import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from merlin_experiments.phase1.feedback import compiler_profile_runtime as R
from merlin_experiments.phase1.feedback import inrun_execution as I
from test_compiler_profile_execution import execution as execution  # noqa: F401

from merlin.targetgen import package_runtime as P

BWRAP = ("bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid", "--die-with-parent")


@pytest.fixture
def lean(execution, monkeypatch, tmp_path):
    """The real recording path over the original executor, with a small runnable policy."""
    owner, candidate, work = execution
    monkeypatch.setenv(I.ENV, "lean")
    (candidate / "manifest.yaml").write_text("target: synthetic\n")
    from merlin_experiments.phase2 import campaign as C

    derived = []

    def policy(target, workspace, package, *, inputs, scope):
        derived.append(package)
        argv = (*BWRAP, "--bind", str(workspace), str(workspace), "--ro-bind", str(package), str(package))
        return C.PackageSandboxPolicy(argv, (), (), Path(workspace), Path(package), target, env_prefix="export A=1; ")

    monkeypatch.setattr(C, "package_sandbox_policy", policy)
    monkeypatch.setattr(C, "_verify_frozen_policy", lambda policy: None)
    script = {"text": 'cat "$1" > "$2"; echo "$A"'}
    monkeypatch.setattr(
        P, "_resolve_argv", lambda _p, _n, inp, out: ["bash", "-c", script["text"], "compiler", str(inp), str(out)]
    )
    monkeypatch.setattr(P, "_needs_interpreter", lambda *_: False)
    monkeypatch.setattr(P, "_admit_artifact_protocol", lambda *_: None)
    manifest, descriptor = tmp_path / "run/input_bundle_manifest.yaml", tmp_path / "descriptor.yaml"
    manifest.parent.mkdir()
    manifest.write_text("bundle: 1\n")
    descriptor.write_text("target: synthetic\n")

    @contextmanager
    def scope(tree=candidate):
        with I.execution(
            manifest=manifest,
            workspace=owner.workspace,
            descriptor=descriptor,
            candidate=tree,
            work_root=work,
            original=lambda: R.original_compiler_execution(
                owner, target_experiment=None, candidate=tree, work_root=work
            ),
        ):
            yield P.active_package_executor()

    source, output = tmp_path / "input.mlir", tmp_path / "output.json"
    source.write_text("module {}")
    package = SimpleNamespace(directory=candidate, integrity_exempt=False, manifest={})
    return SimpleNamespace(
        scope=scope, candidate=candidate, package=package, source=source, output=output, script=script,
        derived=derived, manifest=manifest,
    )  # fmt: skip


def test_policy_is_derived_once_and_reused_for_every_call_and_grade(lean):
    for _ in range(2):
        with lean.scope() as executor:
            for _ in range(2):
                result = executor.run_entrypoint(lean.package, "emit", lean.source, lean.output)
                assert (result.returncode, result.stdout) == (0, "1\n")
                assert lean.output.read_text() == "module {}"
                lean.output.unlink()
    assert len(lean.derived) == 1


def test_changed_input_bundle_derives_another_policy(lean):
    with lean.scope():
        pass
    lean.manifest.write_text("bundle: 2\n")
    with lean.scope():
        pass
    assert len(lean.derived) == 2


def test_compiler_cannot_write_its_package_and_a_changed_tree_refuses(lean):
    lean.script["text"] = f"echo x > {lean.candidate}/compiler.py"
    with lean.scope() as executor:
        assert executor.run_entrypoint(lean.package, "emit", lean.source).returncode != 0
    with pytest.raises(ValueError, match="changed while it was graded"):
        with lean.scope():
            (lean.candidate / "compiler.py").write_text("another compiler")


def test_timeout_leaves_no_compiler_process(lean, tmp_path):
    marker = f"300.{time.time_ns()}"
    lean.script["text"] = f"sleep {marker}"
    with lean.scope() as executor, pytest.raises(subprocess.TimeoutExpired):
        executor.run_entrypoint(lean.package, "emit", lean.source, timeout=1)
    assert marker not in subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout


def test_linked_compiler_output_is_refused(lean, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("private")
    lean.script["text"] = f'ln -s {secret} "$2"'
    with lean.scope() as executor, pytest.raises(OSError):
        executor.run_entrypoint(lean.package, "emit", lean.source, lean.output)
    assert not lean.output.exists()


def test_a_helper_grades_only_inside_the_recorded_sandbox(lean, monkeypatch, tmp_path):
    from merlin.targetgen import capsule_runner

    monkeypatch.setattr(capsule_runner, "_die_with_parent", lambda: None)
    monkeypatch.setattr(capsule_runner, "run_capsule", lambda *_, **__: P.active_package_executor())
    monkeypatch.setattr(I, "_helper_inputs", lambda *_: (lean.package, {}))
    monkeypatch.setattr(I, "_HELPER_EXECUTOR", None)
    monkeypatch.setenv(I.PROCESSES_ENV, "4")
    job = dict.fromkeys(("contract", "runs_root", "timeout", "suite", "dtype", "no_oracle", "workers"))
    job |= {"capsule": {"name": "one"}, "target": "synthetic", "package_dir": "unused", "adapters": {}, "costs": {}}
    with pytest.raises(TypeError):
        I._grade_in_helper(job)
    with lean.scope() as executor:
        sandbox = executor.sandbox
    I._open_helper(sandbox, tmp_path / "helper")
    assert I._grade_in_helper(job).sandbox == sandbox


def test_package_with_a_build_keeps_the_original_executor(tmp_path):
    (tmp_path / "manifest.yaml").write_text(json.dumps({"build": {"command": "make"}}))
    assert not I.supports(tmp_path)
    (tmp_path / "manifest.yaml").write_text(json.dumps({"build": {}}))
    assert I.supports(tmp_path)


def test_mode_defaults_to_the_original_and_refuses_unknown_values(monkeypatch):
    monkeypatch.delenv(I.ENV, raising=False)
    assert not I.enabled()
    monkeypatch.setenv(I.ENV, "quick")
    with pytest.raises(ValueError, match="full or lean"):
        I.enabled()


def test_whole_model_runs_under_the_original_executor(lean, monkeypatch):
    """A whole-model child accepts only the original executor; the operator capsules around it stay lean."""
    from merlin.targetgen import capsule_runner

    seen = []

    def run_capsule(capsule, package_dir, **arguments):
        seen.append((R.active_original_execution(), arguments["run_id"], arguments["timeout"]))
        return {"capsule": capsule["name"], "status": "pass"}

    monkeypatch.setattr(capsule_runner, "run_capsule", run_capsule)
    monkeypatch.setattr(P, "load_package", lambda *_a, **_k: lean.package)
    monkeypatch.setattr(P, "integrity_scan", lambda *_: None)
    with lean.scope() as executor:
        row = executor.grade_capsule(
            {"name": "whole", "kind": "model"},
            lean.candidate,
            target="synthetic",
            adapters={},
            contract=None,
            timeout=7,
        )
        assert P.active_package_executor() is executor
    assert row["status"] == "pass"
    [(original, run_id, timeout)] = seen
    assert type(original) is R._Executor and (run_id, timeout) == ("whole", 7)


def test_a_wrapped_simulator_is_graded_in_this_interpreter(lean, monkeypatch, tmp_path):
    from merlin.targetgen import circt_gate

    monkeypatch.setenv(I.PROCESSES_ENV, "4")
    wrapped = circt_gate.gated_adapter(lambda *_: None, target="toy")
    with lean.scope() as executor:
        monkeypatch.setattr(executor, "_helpers", lambda: pytest.fail("a wrapper cannot reach a helper"))
        assert (
            executor.grade_capsule(
                {"name": "a", "kind": "layer"}, tmp_path, target="toy", adapters={"L3": wrapped}, contract=None
            )
            is None
        )
