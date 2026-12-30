"""Several versions of a compiler graded together: ``merlin oot run A B@REV ...`` (merlin.oot.grading.versions)."""

import json
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.common import cpu_pool
from merlin.oot import cli, engines
from merlin.oot.engines import base
from merlin.oot.grading import run as execution
from merlin.oot.grading import versions

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


def _commit(repo: Path, message: str) -> str:
    subprocess.run([*GIT, "-C", str(repo), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(repo), "commit", "-qm", message], check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def test_a_spec_is_a_directory_or_a_revision(tmp_path):
    (tmp_path / "odd@name").mkdir()
    assert versions.split(str(tmp_path / "odd@name")) == (None, str(tmp_path / "odd@name"), None)  # it exists
    assert versions.split("repo@HEAD~1") == (None, "repo", "HEAD~1")
    assert versions.split("fast=repo@abc123") == ("fast", "repo", "abc123")
    assert versions.split("@HEAD") == (None, ".", "HEAD")
    assert versions.is_revision("repo@v1") and not versions.is_revision(str(tmp_path))
    with pytest.raises(versions.VersionError):
        versions.split("repo@")


def test_revisions_are_archived_into_scratch_trees_and_deleted(tmp_path):
    whole = tmp_path / "whole"
    (whole / "compiler").mkdir(parents=True)
    (whole / "other.txt").write_text("not the compiler")
    subprocess.run(["git", "init", "-q", str(whole)], check=True)
    (whole / "compiler" / "a.txt").write_text("one")
    first = _commit(whole, "one")
    (whole / "compiler" / "a.txt").write_text("two")
    _commit(whole, "two")
    plain = tmp_path / "plain"
    plain.mkdir()
    found = versions.materialize([f"{whole / 'compiler'}@HEAD~1", f"{whole / 'compiler'}@HEAD", str(plain),
                                  str(plain)], tmp_path / "out" / "revisions")  # fmt: skip
    assert [v.label for v in found] == ["compiler@HEAD~1", "compiler@HEAD", "plain", "plain-2"]
    old = found[0]
    assert old.commit == first and old.scratch and old.repo.is_relative_to(tmp_path / "out" / "revisions")
    assert (old.repo / "a.txt").read_text() == "one" and not (old.repo / "other.txt").exists()  # the subtree only
    assert (found[1].repo / "a.txt").read_text() == "two" and not (old.repo / ".git").exists()
    assert found[2].repo == plain.resolve() and not found[2].scratch
    versions.cleanup(found)
    assert not (tmp_path / "out" / "revisions").exists() and plain.is_dir()
    with raises(versions.VersionError, contains="no revision"):
        versions.materialize([f"{whole}@nope"], tmp_path / "x")


def test_an_agent_run_directory_is_read_through_its_history(tmp_path):
    from merlin.oot.repository import versions as history

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("graded")
    history.init(tmp_path / "run" / "oot.git")
    commit = history.commit(tmp_path / "run" / "oot.git", tree, "round 000")
    history.tag(tmp_path / "run" / "oot.git", "version-1", "v1")
    assert versions.checkout(tmp_path / "run", "version-1", tmp_path / "v1") == commit
    assert (tmp_path / "v1" / "a.txt").read_text() == "graded"


# ---- grading, with a fake compiler and engine ----------------------------------------------------

SPEED = {"slow": 4, "fast": 1, "fast_copy": 1, "broken": 1}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Versions are directories named for their speed; ``fast_copy`` links the same ELFs as ``fast``."""
    state = {"compiled": [], "executed": [], "expected": set(), "running": 0, "peak": 0}
    lock = threading.Lock()

    class Local(engines.Engine):
        driver = "versions-test"

        def command(self, tools, elf, *, isa=None):
            return ["local"]

        def execute(self, tools, jobs, timeout_s):
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            time.sleep(0.02)
            with lock:
                state["running"] -= 1
            for job in jobs:
                speed = job.outcome.sha256.split(":")[0]
                state["executed"].append(job.outcome.sha256)
                size = sum(job.outcome.shape.values())
                job.outcome.passed = speed != "broken"
                job.outcome.cycles = size * SPEED[speed]
                job.outcome.detail = f"{job.outcome.cycles} cycles"

    def compile_and_link(repo, command, plan, program, index, seed, dest, **kwargs):
        with lock:
            assert kwargs["tools"].library == repo / "runtime/libprovider.a"
            state["compiled"].append((repo.name, program.name))
            state["expected"].add(id(kwargs["expected"]))
        dest.mkdir(parents=True, exist_ok=True)
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        outcome.sha256 = f"{repo.name.replace('_copy', '')}:{program.name}"
        return outcome, engines.Job(dest / "p.elf", dest, "t", outcome)

    monkeypatch.setitem(base._DRIVERS, Local.driver, Local)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "8")
    option = {"name": "versions-test", "driver": Local.driver, "binaries": {}, "run": {"concurrency": 2}}
    (tmp_path / "sims").mkdir()
    (tmp_path / "sims" / "functional.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "t",
                                                                   "fidelity": "functional", "options": [option]}))
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    manifest = type("M", (), {"target": "t", "accepts": ("matmul", "matmul_bias"), "build": None, "compile": []})()
    for module in (versions, execution):
        monkeypatch.setattr(module, "load", lambda repo: manifest)
        monkeypatch.setattr(module, "resolve", lambda repo: None)
    monkeypatch.setattr(execution.Tools, "find", staticmethod(lambda *, repo: SimpleNamespace(compile_env=dict, library=repo / "runtime/libprovider.a")))
    monkeypatch.setenv(execution.FRESH_ENV, "1")
    for name in SPEED:  # the runs cache keys outcomes by the tree: trees that differ in speed differ in content
        (tmp_path / name).mkdir()
        (tmp_path / name / "speed").write_text(name.replace("_copy", ""))
    return state


def test_versions_share_programs_one_pool_and_identical_elfs(tmp_path, fake):
    grading = versions.grade([str(tmp_path / n) for n in ("slow", "fast", "fast_copy")], fidelity="functional",
                             count=4, seed=5, out=tmp_path / "o", sims=tmp_path / "sims")  # fmt: skip
    assert grading.labels == ["slow", "fast", "fast_copy"] and grading.passed
    assert grading.jobs == 8 and [r.jobs for r in grading.reports] == [8, 8, 8]  # one pool for all twelve programs
    assert len(fake["compiled"]) == 12 and len(fake["expected"]) == 4  # inputs and goldens made once per program
    assert sorted(fake["executed"]) == sorted(set(fake["executed"])) and len(fake["executed"]) == 8
    assert (grading.simulations, grading.shared) == (8, 4) and fake["peak"] <= 2  # the engine's cap holds
    names = [p["name"] for p in grading.reports[0].programs]
    assert all([p["name"] for p in r.programs] == names for r in grading.reports)  # same programs, same order
    assert all([o.program for o in r.results] == names for r in grading.reports)
    taken = {**grading.same_elf.get("fast", {}), **grading.same_elf.get("fast_copy", {})}
    assert sorted(taken) == sorted(names) and set(taken.values()) <= {"fast", "fast_copy"}
    assert "slow" not in grading.same_elf and grading.verdict()["metrics"]["shared"] == 4
    comparison = grading.comparison()
    assert comparison["baseline"] == "slow" and comparison["speedup"] == {"slow": 1.0, "fast": 4.0, "fast_copy": 4.0}
    assert all(row["slow"] == 4 * row["fast"] == 4 * row["fast_copy"] for row in comparison["cycles"].values())
    assert comparison["differences"] == {}


@pytest.mark.parametrize("flag", ["MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION"])
def test_final_evaluation_runs_identical_binaries_independently(tmp_path, fake, monkeypatch, flag):
    monkeypatch.delenv(execution.FRESH_ENV)
    monkeypatch.setenv(flag, "1")
    for index in range(2):
        grading = versions.grade([str(tmp_path / n) for n in ("fast", "fast_copy")], fidelity="functional",
                                 count=2, seed=5, out=tmp_path / str(index), sims=tmp_path / "sims")
        assert grading.passed and (grading.simulations, grading.shared) == (4, 0)
    assert len(fake["executed"]) == 8


def test_the_costliest_programs_of_every_version_start_first(tmp_path, fake, monkeypatch):
    order = []

    def costs(programs):
        return [float(sum(p.shape.values())) for p in programs]

    real = execution._compile_and_link

    def compile_and_link(repo, command, plan, program, index, seed, dest, **kwargs):
        order.append(sum(program.shape.values()))
        return real(repo, command, plan, program, index, seed, dest, **kwargs)

    monkeypatch.setattr(execution, "expected_costs", costs)
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    versions.grade([str(tmp_path / n) for n in ("slow", "fast")], fidelity="functional", count=5, seed=3,
                   out=tmp_path / "o", sims=tmp_path / "sims", jobs=2)  # fmt: skip
    # Two workers take items in submission order: none starts before an item two places behind it.
    assert len(order) == 10 and all(order[i] >= order[j] for i in range(10) for j in range(i + 2, 10))
    assert sorted(order[:2]) == sorted(order)[-2:]  # the largest program of each version first


def test_pass_and_fail_differences_and_a_baseline_by_index(tmp_path, fake):
    grading = versions.grade([str(tmp_path / n) for n in ("slow", "broken", "fast")], fidelity="functional", count=2,
                             seed=5, out=tmp_path / "o", sims=tmp_path / "sims", baseline=2)  # fmt: skip
    comparison = grading.comparison()
    assert comparison["baseline"] == "fast" and comparison["speedup"]["slow"] == 0.25
    assert comparison["speedup"]["broken"] is None and not grading.passed
    assert set(comparison["differences"]) == set(comparison["programs"])
    assert all(row == {"slow": True, "broken": False, "fast": True} for row in comparison["differences"].values())
    assert all(row["broken"] is None for row in comparison["cycles"].values())
    verdict = grading.verdict()
    assert [c["passed"] for c in verdict["checks"]] == [True, False, True] and not verdict["passed"]
    assert "0.25x the speed of fast" in verdict["checks"][0]["detail"]
    assert verdict["versions"]["broken"]["summary"].startswith("0/2 programs correct")


def test_each_version_alone_gets_the_same_verdict(tmp_path, fake):
    grading = versions.grade([str(tmp_path / n) for n in ("slow", "fast", "fast_copy")], fidelity="functional",
                             count=3, seed=9, out=tmp_path / "o", sims=tmp_path / "sims")  # fmt: skip
    for version, report in zip(grading.versions, grading.reports, strict=True):
        alone = execution.run(version.repo, fidelity="functional", count=3, seed=9, out=tmp_path / f"a-{version.label}",
                              sims=tmp_path / "sims", tools=execution.Tools.find(repo=version.repo))  # fmt: skip
        assert [(o.program, o.passed, o.cycles) for o in report.results] == \
               [(o.program, o.passed, o.cycles) for o in alone.results]  # fmt: skip


def test_unchanged_versions_reuse_their_outcomes(tmp_path, fake, monkeypatch):
    from merlin.common import cache

    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(execution.FRESH_ENV)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    from merlin.runtime.host_phase import HostProfile

    archive = tmp_path / "provider.a"
    archive.write_bytes(b"original")
    original_find = execution.Tools.find

    def find(*, repo):
        tools = original_find(repo=repo)
        tools.profile = HostProfile(device_link_inputs=(archive,))
        return tools

    monkeypatch.setattr(execution.Tools, "find", staticmethod(find))
    specs = [str(tmp_path / n) for n in ("slow", "fast")]
    first = versions.grade(specs, fidelity="functional", count=2, seed=5, out=tmp_path / "1", sims=tmp_path / "sims")
    fake["compiled"].clear()
    second = versions.grade(specs, fidelity="functional", count=2, seed=5, out=tmp_path / "2", sims=tmp_path / "sims")
    assert fake["compiled"] == [] and second.simulations == 0
    assert all(o.reused for r in second.reports for o in r.results)
    assert first.comparison()["cycles"] == second.comparison()["cycles"]

    archive.write_bytes(b"changed")
    third = versions.grade(specs, fidelity="functional", count=2, seed=5, out=tmp_path / "3", sims=tmp_path / "sims")
    assert len(fake["compiled"]) == third.simulations == 4
    assert not any(o.reused for r in third.reports for o in r.results)


def test_only_a_passing_execution_of_the_same_elf_is_reused(tmp_path, fake, monkeypatch):
    from merlin.common import cache

    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(execution.FRESH_ENV)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.setattr(execution, "_identity", lambda *a, **k: None)  # as for placed inputs

    def ran(name, **options):
        fake["compiled"].clear(), fake["executed"].clear()
        options = dict(fidelity="functional", count=2, seed=5, out=tmp_path / "o", sims=tmp_path / "sims") | options
        report = versions.grade([str(tmp_path / name)], **options).reports[0]
        assert len(fake["compiled"]) == options["count"]  # every program is compiled again
        return len(fake["executed"]), report

    executed, first = ran("fast")
    assert executed == 2
    executed, again = ran("fast_copy")  # another tree that builds the same ELFs
    assert executed == 0 and again.passed and all("same ELF" in o.detail for o in again.results)
    assert [o.cycles for o in again.results] == [o.cycles for o in first.results]
    assert ran("slow")[0] == 2  # another ELF
    assert ran("fast", seed=6, count=3)[0] == 3  # new programs, as in a tier with a seed
    assert ran("fast", timeout_s=7)[0] == ran("fast", keep=True)[0] == 2
    assert ran("broken")[0] == ran("broken")[0] == 2
    for flag in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION", execution.FRESH_ENV):
        with monkeypatch.context() as final:
            final.setenv(flag, "1")
            assert ran("fast")[0] == 2


def test_grading_reruns_after_external_startup_header_changes(tmp_path, fake, monkeypatch):
    from merlin.runtime.toolchain import NativeToolchain

    monkeypatch.delenv(execution.FRESH_ENV)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    checkout = tmp_path / "checkout"
    include = checkout / "include"
    include.mkdir(parents=True)
    header = include / "value.h"
    header.write_text("#define VALUE 1\n")
    startup = checkout / "startup.c"
    startup.write_text('#include "value.h"\nint startup(void) { return VALUE; }\n')
    (checkout / "script.ld").touch()
    native = NativeToolchain("cc", "objcopy", "bin", ".", (), ("include",), ("startup.c",), "script.ld", checkout)
    repo = tmp_path / "fast"
    tools = execution.Tools.find(repo=repo)
    tools.native, tools.tests, tools.runtime = native, checkout, lambda: [startup]
    options = dict(fidelity="functional", count=1, seed=5, tools=tools, sims=tmp_path / "sims")
    first = execution.run(repo, out=tmp_path / "first", **options)
    assert first.passed
    header.write_text("#define VALUE 2\n")
    second = execution.run(repo, out=tmp_path / "second", **options)
    assert second.passed and not second.results[0].reused
    assert len(fake["compiled"]) == 2


def test_the_cli_grades_several_versions(tmp_path, fake, capsys):
    argv = ["run", str(tmp_path / "slow"), f"quick={tmp_path / 'fast'}", "--count", "2", "--seed", "4",
            "--fidelity", "functional", "--sims", str(tmp_path / "sims"), "--out", str(tmp_path / "o"), "--verdict"]
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"] and [c["name"] for c in verdict["checks"]] == ["slow", "quick"]
    assert verdict["metrics"]["speedup"]["quick"] == 4.0 and verdict["seed"] == 4
    assert set(verdict["versions"]) == {"slow", "quick"} and (tmp_path / "o" / "quick").is_dir()
    argv = ["run", str(tmp_path / "fast"), "--count", "2", "--seed", "4", "--fidelity", "functional",
            "--sims", str(tmp_path / "sims"), "--out", str(tmp_path / "p"), "--baseline", str(tmp_path / "slow"),
            "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0  # one repository and --baseline: the usual candidate verdict, not a versions one
    assert json.loads(capsys.readouterr().out)["metrics"]["speedup"] == 4.0
    argv = ["run", f"{tmp_path / 'slow'}@HEAD", str(tmp_path / "fast"), "--verdict", "--fidelity", "functional",
            "--sims", str(tmp_path / "sims"), "--out", str(tmp_path / "q")]  # fmt: skip
    assert cli.main(argv) == 2 and "no revision" in capsys.readouterr().err  # not a git repository


def _pair(before, after):
    """An A/B grading from ``{program: (passed, cycles, digest)}`` rows of the two versions."""
    reports = [execution.RunReport("e", 0, [{"name": p} for p in rows], [
        execution.Outcome(p, "matmul", {}, ok, cycles=cycles, sha256=digest) for p, (ok, cycles, digest) in rows.items()])
        for rows in (before, after)]
    return versions.Grading([versions.Version(n, n, Path()) for n in ("without", "with")], reports)


@pytest.mark.parametrize("before, after, decision", [
    ({"a": (True, 100, "1"), "b": (True, 50, "2")}, {"a": (True, 90, "3"), "b": (True, 50, "2")}, "keep"),
    ({"a": (True, 100, "1"), "b": (True, 50, "2")}, {"a": (True, 90, "3"), "b": (True, 56, "4")}, "mixed"),
    ({"a": (True, 100, "1")}, {"a": (True, 110, "3")}, "drop"),
    ({"a": (True, 100, "1")}, {"a": (True, 100, "3")}, "too_close"),
    ({"a": (True, 100, "1"), "b": (True, 50, "2")}, {"a": (True, 90, "3"), "b": (True, 54, "4")}, "keep"),
    ({"a": (True, 100, "1")}, {"a": (False, 10, "3")}, "drop"),
    ({"a": (True, 100, "1")}, {"a": (True, 100, "1")}, "no_change"),
    ({"a": (False, 100, "1")}, {"a": (True, 90, "3")}, "inconclusive"),
    ({"a": (True, 100, "1"), "b": (True, None, "2")}, {"a": (True, 90, "3"), "b": (True, 5, "4")}, "inconclusive"),
    ({}, {}, "inconclusive"),
])
def test_a_pass_is_kept_only_when_nothing_breaks_or_slows_down(before, after, decision):
    found = versions.decide(_pair(before, after), noise=5)
    assert found["decision"] == decision and found["reason"]
