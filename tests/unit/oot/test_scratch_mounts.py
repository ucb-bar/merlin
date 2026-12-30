"""Avoid nested writable mounts while preserving isolation for separate outputs."""

import os
import shutil
import sys

import pytest

from merlin.oot.grading.probe import _jail
from merlin.oot.repository.driver import CompileSandbox, SandboxLaunchError, _own_folders, run_command


def test_scratch_mount_covers_only_its_descendants(tmp_path):
    scratch = tmp_path / "build"
    jail = CompileSandbox((), (scratch,))
    with _own_folders(jail, {"out": scratch / "compiled"}) as inner:
        assert inner.writable == (scratch,)
    sibling = tmp_path / "build-other"
    with _own_folders(jail, {"out": sibling}) as outer:
        assert outer.writable == (sibling, scratch)


def test_large_exclusion_lists_stay_with_the_grader(tmp_path, monkeypatch):
    if not shutil.which("codex"):
        pytest.skip("needs Codex sandbox")
    repo = tmp_path / "compiler"
    repo.mkdir()
    private = repo / "hidden"
    private.write_text("grader only")
    monkeypatch.setenv("MERLIN_LOOP_DENY", os.pathsep.join([str(private)] * 4096))
    monkeypatch.setenv("MERLIN_AGENT_DENY", str(private))
    check = ('import os, pathlib; assert "MERLIN_LOOP_DENY" not in os.environ; '
             'assert "MERLIN_AGENT_DENY" not in os.environ; '
             'assert not os.access("hidden", os.R_OK) or not pathlib.Path("hidden").read_bytes()')
    assert run_command(("{python}", "-c", check), repo, {}, 30, _jail(())) == ""


def test_oversized_sandbox_fails_the_grade(tmp_path):
    if not sys.platform.startswith("linux") or not shutil.which("codex"):
        pytest.skip("needs Codex on Linux")
    with pytest.raises(SandboxLaunchError, match="OS argument limit"):
        run_command(("{python}", "-c", " " * (2**20)), tmp_path, {}, 30, CompileSandbox(()))


def test_compiler_stderr_cannot_impersonate_a_sandbox_failure(tmp_path):
    if not shutil.which("codex"):
        pytest.skip("needs Codex sandbox")

    message = "Error: Argument list too long (os error 7)"
    argv = ("{python}", "-c", "import sys; sys.exit(sys.argv[1])", message)
    assert run_command(argv, tmp_path, {}, 30, CompileSandbox(())) == "exit 1: " + message


def test_broken_launcher_does_not_count_as_a_rejected_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(CompileSandbox, "argv", lambda *_: ["/bin/false"])
    with pytest.raises(SandboxLaunchError, match="failed to start"):
        run_command(("{python}", "-V"), tmp_path, {}, 30, CompileSandbox(()))
