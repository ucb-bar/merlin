"""Avoid nested writable mounts while preserving isolation for separate outputs."""

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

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
    if not shutil.which("bwrap"):
        pytest.skip("needs bubblewrap")
    repo = tmp_path / "compiler"
    repo.mkdir()
    private = repo / "hidden"
    private.write_text("grader only")
    monkeypatch.setenv("MERLIN_LOOP_DENY", os.pathsep.join([str(private)] * 4096))
    monkeypatch.setenv("MERLIN_AGENT_DENY", str(private))
    check = ('import os, pathlib; assert "MERLIN_LOOP_DENY" not in os.environ; '
             'assert "MERLIN_AGENT_DENY" not in os.environ; '
             'hidden = pathlib.Path("hidden")\ntry: found = hidden.read_bytes()\nexcept PermissionError: found = b""\nassert not found')
    assert run_command(("{python}", "-c", check), repo, {}, 30, _jail(())) == ""


def test_oversized_sandbox_fails_the_grade(tmp_path):
    if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
        pytest.skip("needs bubblewrap")
    with pytest.raises(SandboxLaunchError, match="OS argument limit"):
        run_command(("{python}", "-c", " " * (2**20)), tmp_path, {}, 30, CompileSandbox(()))


@pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
def test_concurrent_compilers_use_independent_helpers(tmp_path, monkeypatch):
    repo = tmp_path / "compiler"
    repo.mkdir()
    home = tmp_path / "unused-home"
    monkeypatch.setenv("CODEX_HOME", str(home))
    private = repo / "grader"
    private.write_text("hidden")
    check = ('import os, pathlib; assert "CODEX_HOME" not in os.environ; '
             'hidden = pathlib.Path("grader")\ntry: found = hidden.read_bytes()\nexcept PermissionError: found = b""\nassert not found')

    def compile_one(_):
        return run_command(("{python}", "-c", check), repo, {}, 30, CompileSandbox((private,)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(compile_one, range(8))) == [""] * 8
    assert not home.exists()


def test_compiler_stderr_cannot_impersonate_a_sandbox_failure(tmp_path):
    if not shutil.which("bwrap"):
        pytest.skip("needs bubblewrap")

    message = "Error: Argument list too long (os error 7)"
    argv = ("{python}", "-c", "import sys; sys.exit(sys.argv[1])", message)
    assert run_command(argv, tmp_path, {}, 30, CompileSandbox(())) == "exit 1: " + message


def test_broken_launcher_does_not_count_as_a_rejected_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(CompileSandbox, "argv", lambda *_: ["/bin/false"])
    with pytest.raises(SandboxLaunchError, match="failed to start"):
        run_command(("{python}", "-V"), tmp_path, {}, 30, CompileSandbox(()))
