"""Development simulation reuse is scoped to a pinned self-checking executable."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from merlin.oot.engines.base import MARKER
from merlin.oot.grading import execution_receipts as receipts
from merlin.oot.grading import command_checks, measurement


@pytest.fixture
def runner(tmp_path, monkeypatch):
    root = tmp_path / "receipts"
    monkeypatch.setenv(receipts.ENV, str(root))
    monkeypatch.delenv("MERLIN_OOT_FRESH", raising=False)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    binding = {"elf_sha256": "binary", "input_sha256": "inputs"}
    attempts = []

    def execute(tools, jobs, timeout):
        (job,) = jobs
        attempts.append(job)
        if timeout == 1:
            job.outcome.profile["timeout_s"] = timeout
            return
        job.outcome.passed, job.outcome.cycles = True, 25
        job.outcome.profile["timing_complete"] = True
        (job.dest / "sim.log").write_text(f"{MARKER} cycles=10 mismatches=0")
        measurement.write(
            job.dest / receipts.spike.REPORT,
            dict(
                binding,
                schema=receipts.spike.REPORT_SCHEMA,
                scope_binding=binding,
                execution_completed=True,
                functional_status="PASS",
                raw_functional_exit_code=0,
                model_sha256="m",
                timing_complete=True,
                estimated_cycles=25,
            ),
        )

    engine = SimpleNamespace(
        name="sim",
        driver="annotated-spike",
        batch=1,
        option=SimpleNamespace(run={}),
        hold=lambda **kw: nullcontext(),
        bind=lambda *args: binding,
        execute=execute,
    )
    choice = SimpleNamespace(
        engine=engine, engine_build={"pinned": True, "sha256": {"model": "m"}}
    )

    def run(index, timeout=10, *, warmup=False, binary="binary"):
        dest = tmp_path / str(index)
        dest.mkdir()
        outcome = SimpleNamespace(
            program="op",
            sha256=binary,
            seconds=0,
            passed=False,
            cycles=None,
            profile={},
        )
        job = SimpleNamespace(outcome=outcome, target="target", dest=dest, isa="isa")
        receipts.execute(
            job, choice, None, timeout, receipts.directory(choice, "performance"), {"warmup": warmup}
        )
        return outcome

    return run, choice, binding, attempts, root


def test_concurrent_reuse_and_invalidation(runner):
    run, choice, binding, attempts, root = runner
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, range(4)))
    assert len(attempts) == 1
    assert all(row.passed and row.cycles == 25 for row in rows)
    assert sum(row.profile["execution"]["status"] == "reused" for row in rows) == 3
    next(root.glob("*.json")).write_text("{}")
    run(4)
    binding["input_sha256"] = "different"
    run(5)
    choice.engine_build["sha256"]["extension"] = "new"
    run(6)
    assert len(attempts) == 4
    run(7, warmup=True)
    binding["elf_sha256"] = "other"
    run(8, warmup=True, binary="other")
    assert len(attempts) == 6


def test_timeout_cannot_score(runner, monkeypatch):
    run, _, _, attempts, _ = runner
    run(0, timeout=1)
    row = run(1, timeout=1)
    assert row.profile["execution"]["status"] == "timeout_backoff"
    assert row.passed is None and row.cycles is None and len(attempts) == 1
    monkeypatch.setattr(receipts, "RETRY_AFTER_S", 0)
    run(2, timeout=1)
    assert len(attempts) == 2
    assert run(3).passed


@pytest.mark.parametrize("flag", ["MERLIN_FINAL", "MERLIN_OOT_FRESH", "MERLIN_FROZEN_EVALUATION"])
def test_fresh_and_final_bypass(runner, monkeypatch, flag):
    _, choice, _, _, root = runner
    monkeypatch.delenv("MERLIN_FROZEN_EVALUATION", raising=False)
    assert receipts.directory(choice, "residual-blocks") == root
    monkeypatch.setenv(flag, "1")
    assert receipts.directory(choice, "performance") is None
    assert receipts.directory(choice, "residual-blocks") is None


def test_only_intact_positive_proofs_for_identical_inputs_are_reused(tmp_path, monkeypatch):
    elf = tmp_path / "program.elf"
    elf.write_bytes(b"binary")
    elf.with_suffix(".map").write_text("")
    monkeypatch.setenv(receipts.ENV, str(tmp_path))
    monkeypatch.setattr(command_checks.proofs, "installed", lambda: "lake")
    monkeypatch.setattr(command_checks, "_checker", lambda: "checker")
    design = SimpleNamespace(sha256="spec")
    attempts = []

    def verify(source, *args):
        attempts.append(source)
        return command_checks.whole_program.Verdict(source, "checked")

    monkeypatch.setattr(command_checks.whole_program, "verify", verify)

    def run(source="proved"):
        return command_checks.program_result(design, source, elf)

    assert run().status == "pass" and run().evidence["reused"]
    assert attempts == ["proved"]
    with monkeypatch.context() as env:
        env.setattr("merlin.contracts.load_design", lambda spec: design)

        def launch(*args, **kwargs):
            import subprocess

            raise subprocess.TimeoutExpired("verify", 1)

        env.setattr(command_checks.phase_usage, "run", launch)
        check = command_checks.program_result_apart
        assert check(tmp_path, "proved", elf, 1).evidence["reused"]
        assert check(tmp_path, "changed", elf, 1).status == "not_run"
        elf.write_bytes(b"different")
        assert check(tmp_path, "proved", elf, 1).status == "not_run"
        elf.write_bytes(b"binary")
        env.setenv("MERLIN_FINAL", "1")
        assert check(tmp_path, "proved", elf, 1).status == "not_run"
    proof, = (tmp_path / "proofs").glob("*.json")
    other = command_checks._receipt(design, "wrong", elf, [])
    other.write_bytes(proof.read_bytes())
    assert run("wrong").status == "fail"
    proof.write_text("{")
    assert not run().evidence["reused"]
    assert run().evidence["reused"]
    assert run("undecided").status == run("undecided").status == "not_run"
    assert attempts == ["proved", "wrong", "proved", "undecided", "undecided"]
    for flag in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION", measurement.FRESH_ENV):
        with monkeypatch.context() as env:
            env.setenv(flag, "1")
            assert not run().evidence["reused"]
    monkeypatch.setattr(command_checks.proofs, "installed", lambda: None)
    assert not run().evidence["reused"]


def test_build_receipt_is_single_flight_and_damage_requires_a_rebuild(tmp_path, monkeypatch):
    from merlin.infra import build_receipts
    from merlin.oot.repository.driver import _compile_env

    monkeypatch.setenv(receipts.ENV, str(tmp_path / "receipts"))
    calls = []

    def run(_):
        def build():
            calls.append(1)
            return b"object"

        return build_receipts.reuse("object", ["compiler", "options", "source"], build)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, range(12)))
    assert len(calls) == 1 and results.count((b"object", True)) == 11
    path, = (tmp_path / "receipts/build/object").glob("*/*")
    path.write_bytes(b"truncated")
    assert run(0) == (b"object", False)
    for flag in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION", measurement.FRESH_ENV):
        with monkeypatch.context() as env:
            env.setenv(flag, "1")
            assert run(0) == (b"object", False)
    for _ in range(2):
        assert build_receipts.reuse("link", ["bad"], lambda: None) == (None, False)
    with _compile_env(tmp_path, {}, {}) as environment:
        assert receipts.ENV not in environment
