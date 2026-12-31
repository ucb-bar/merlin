"""Model-level grading as a stage's score: every site, a baseline that never fails the candidate, whole phases at
once, several versions together on the same sites and phases, and choosing one version (versions.select)."""

import json
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from m2m.ir.text import parse_module
from tests.assertions import raises
from oot_fixtures import make_compiler
from test_oot_qualify import BUNDLE

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.contracts import load_design, write_design
from merlin.oot import cli, designs, engines
from merlin.oot.engines import base
from merlin.oot.grading import historical_cases, historical_series, host_work, measurement, panel, phase, qualify, versions
from merlin.oot.grading.historical_libraries import _adapter
from merlin.oot.grading import run as execution


def test_paired_resume_preserves_only_completed_side_and_refuses_changed_inputs(tmp_path):
    identity = {"bundle": "a", "engine": "b"}
    elf = tmp_path / "forward.elf"
    elf.write_bytes(b"linked test payload")
    digest = sha256_file(elf)
    scope = {"elf_sha256": digest, "begin_pc": 1, "end_pc": 2}
    timing = tmp_path / "trace.json"
    paired = tmp_path / "pair"
    measurement.write(timing, {"elf_sha256": digest, "scope_binding": scope, "execution_completed": True,
                               "counter_windows": [scope], "timing_complete": True, "estimated_cycles": 12})
    with measurement.claim(paired):
        session = measurement.open_measurement(paired, identity)
        baseline = base.Outcome("forward", "phase", {}, True, cycles=12, sha256=digest, elf=str(elf),
                                profile={"report": str(timing)})
        session.finish("baseline", 0, "forward", baseline)
        session.update("candidate", 0, "forward", "simulating")
        assert any("simulating" in line for line in measurement.describe(paired))
        with raises(ValueError, contains="already active"), measurement.claim(paired):
            pass
    with measurement.claim(paired):
        session = measurement.open_measurement(paired, identity)
        assert session.completed("baseline", 0, "forward").cycles == 12
        assert session.completed("candidate", 0, "forward") is None
        assert session.completed("baseline", 0, "other") is None
        with raises(ValueError, contains="inputs changed"):
            measurement.open_measurement(paired, identity | {"bundle": "changed"})
        candidate = base.Outcome("forward", "phase", {}, True, cycles=12, sha256="different",
                                 profile={"report": str(timing)})
        session.finish("candidate", 0, "forward", candidate)
        assert candidate.cycles is None and measurement.retryable(candidate)
        elf.write_bytes(b"changed payload")
        assert session.completed("baseline", 0, "forward") is None


def test_historical_coverage_includes_failed_and_untimed_cases():
    cases = [{"name": "T05", "family": "main16"}, {"name": "T06", "family": "main16"},
             {"name": "QK_q8c8", "family": "qk10"}]
    baseline = execution.RunReport("engine", 0, cases, [
        base.Outcome(case["name"], "historical", {}, True, cycles=30) for case in cases
    ])
    candidate = execution.RunReport("engine", 0, cases, [
        base.Outcome("T05", "historical", {}, True, cycles=20),
        base.Outcome("T06", "historical", {}, False, detail="unsupported result"),
        base.Outcome("QK_q8c8", "historical", {}, True),
    ])
    report = historical_cases.coverage(candidate, baseline, "catalog")
    assert report["selected"] == 3 and report["paired"] == 1
    assert report["status_counts"]["candidate"] == {"timed": 1, "failed": 1, "untimed": 1}
    assert report["paired_speedup"] == 1.5
    assert report["by_family"]["main16"] == {
        "selected": 2, "paired": 1, "paired_speedup": 1.5,
        "status_counts": {"baseline": {"timed": 2}, "candidate": {"timed": 1, "failed": 1}},
    }
    assert report["by_family"]["qk10"]["paired_speedup"] is None
    assert [row["speedup"] for row in report["cases"]] == [1.5, None, None]
    assert report["cases"][1]["candidate"]["detail"] == "unsupported result"


def test_incomplete_library_comparison_reports_coverage_without_a_speedup():
    rows = [{"case": case} for case in ("a", "b", "a")]
    assert historical_series._paired({"a": 4}, rows) == {"paired": 1, "total": 2, "speedup": None}
    assert historical_series._paired({"a": 4, "b": 1}, rows)["speedup"] == 2


def test_figure_points_refuse_stale_or_unearned_cycles(tmp_path):
    point = dict(status="timed", passed=True, cycles=20, elf_sha256="a" * 64)
    manifest = dict(sha256="b" * 64, identity={"programs": [{"name": "x"}]})
    path = tmp_path / "receipts/candidate/0000.json"
    path.parent.mkdir(parents=True)
    measurement.write(path, dict(side="candidate", case="x", measurement_sha256=manifest["sha256"],
                                 outcome=dict(program="x", cycles=21, sha256=point["elf_sha256"])))
    with raises(ValueError, contains="timing does not match"):
        historical_series._checked_points(tmp_path, manifest, {"x": point})
    point["status"] = "untimed"
    with raises(ValueError, contains="unscored candidate"):
        historical_series._checked_points(tmp_path, manifest, {"x": point})
    point["cycles"] = None
    historical_series._checked_points(tmp_path, manifest, {"x": point})


def test_reference_rejects_failed_output_even_with_positive_cycles(tmp_path):
    catalog = tmp_path / "cases.json"
    measurement.write(catalog, dict(cases=[dict(case_id="x", family="sweep")]))
    engine = {"pinned": True}
    ref = tmp_path / "historical-reference.json"
    row = dict(family="sweep", cycles=123, elf_sha256="a" * 64, passed=False)
    measurement.write(ref, dict(schema=historical_cases.REFERENCE_SCHEMA, catalog_sha256=sha256_file(catalog),
                                engine=engine, protocol=measurement.WARM_PROTOCOL, cases={"x": row}))
    with raises(ValueError, contains="invalid case"):
        historical_cases.timed_reference(ref, catalog, engine)


def test_historical_series_require_a_matching_plan_and_reject_an_unbound_elf(tmp_path):
    coverage = tmp_path / "historical-coverage.json"
    measurement.write(coverage, {"cases": [{"case": "G01", "candidate": {"elf_sha256": "candidate"}}]})
    measurement.write(tmp_path / "measurement.json", {"identity": {"candidate": "tree"}})
    plan = dict(schema="merlin.frozen_fpga.v1", target=historical_series.ARCHIVE["target"],
                compiler_sha256="tree", coverage_sha256=sha256_file(coverage),
                hardware=dict(name="firesim", driver="firesim", remote=dict(
                    agfi=historical_series.REFERENCE_AGFI, hw_config=historical_series.REFERENCE_HW_CONFIG)),
                cases=[dict(name="historical/G01", tier="historical", elf_sha256="candidate",
                            protocol=measurement.WARM_PROTOCOL)])
    manifest = tmp_path / "plan.json"
    measurement.write(manifest, plan)
    assert historical_series._firesim_receipts(tmp_path, coverage, None) == ({}, {}, {})
    plan["cases"][0]["elf_sha256"] = "different"
    measurement.write(manifest, plan)
    with raises(ValueError, contains="unpaired"):
        historical_series._firesim_receipts(tmp_path, coverage, None)
    plan["hardware"]["remote"].pop("agfi")
    measurement.write(manifest, plan)
    with raises(ValueError, contains="reference hardware"):
        historical_series._firesim_receipts(tmp_path, coverage, None)


def test_historical_library_adapter_preserves_the_archived_argument_order():
    source = _adapter(["A", "W", "Y"], ["W", "A", "Y"])
    assert "kernel_entry((int64_t)(uintptr_t)p1, (int64_t)(uintptr_t)p0, (int64_t)(uintptr_t)p2);" in source
    assert "kernel_complete();" in source
    with raises(ValueError, contains="ABI differs"):
        _adapter(["A", "W", "Y"], ["W", "W", "Y"])


def test_functional_panel_defers_the_tensors_until_a_case_is_built(tmp_path, monkeypatch):
    ir, tensors = tmp_path / "forward.mlir", tmp_path / "capture.npz"
    ir.write_text("module {}")
    np.savez(tensors, arg0=np.array([1], dtype=np.int8), out0=np.array([2], dtype=np.int32))
    artifacts = {name: {"path": path.name, "sha256": sha256_file(path)}
                 for name, path in (("mlir", ir), ("tensors", tensors))}
    source = tmp_path / "gate.json"
    case = {"comparison": "exact", "family": "test", "inputs": 1, "outputs": 1, "artifacts": artifacts}
    measurement.write(source, {"schema": "merlin.functional_gate.v1", "selected": ["example"],
                               "uncovered": [], "replay": {"ok": True},
                               "full_cases": {"example": case, "additional": case}})
    reads = []
    read = panel.read_npz

    def read_fixture(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(panel, "read_npz", read_fixture)
    [(name, program, load_io)] = panel.load_cases(source, "functional")
    assert name == "example" and program.exact_float and not reads
    assert [row[0] for row in panel.load_cases(source, "functional", all_functional=True)] == ["example", "additional"]
    assert not reads
    arguments, goldens = load_io()
    assert reads == [tensors] and arguments[0].tolist() == [1] and goldens[0].tolist() == [2]


def test_phase_requires_eligible_placement_and_compute_from_the_same_elf():
    site = {"site": "matmul_0", "kind": "integer", "shape": [2, 3, 3, 4],
            "placed": "gemmini", "alternatives": [{"unit": "gemmini"}]}
    window = {"begin_pc": 1, "end_pc": 2}
    timing = {"elf_sha256": "elf", "scope_binding": {"elf_sha256": "elf", **window},
              "counter_windows": [window], "execution_completed": True,
              "functional_status": "PASS",
              "feature_counts": {"target.class.compute_ws": 4, "target.useful_shape_macs": 24}}
    evidence = phase._placement_evidence({"sites": [site]}, timing, "elf")
    assert evidence["passed"] and evidence["observed_device_computes"] == 4
    native = site | {"shape": [1, 3, 4, 5, 2, 3, 2, 2], "output_shape": [1, 2, 3, 4]}
    batched = site | {"shape": [3, 2, 3, 3, 3, 4]}
    for row, expected in ((native, 288), (batched, 72)):
        short = phase._placement_evidence({"sites": [row]}, timing, "elf")
        assert not short["passed"] and short["expected_contraction_macs"] == expected
        full = timing | {"feature_counts": dict(timing["feature_counts"], **{"target.useful_shape_macs": expected})}
        assert phase._placement_evidence({"sites": [row]}, full, "elf")["passed"]
    unknown = phase._placement_evidence({"sites": [site, native | {"output_shape": None}]}, timing, "elf")
    assert not unknown["passed"] and unknown["expected_contraction_macs"] is None
    assert not phase._placement_evidence({"sites": [site]}, timing, "other-elf")["passed"]
    assert not phase._placement_evidence({"sites": [site]}, timing | {"counter_windows": []}, "elf")["passed"]
    assert not phase._placement_evidence(
        {"sites": [site]}, timing | {"feature_counts": {"target.class.compute_ws": 4, "target.useful_shape_macs": 6}},
        "elf",
    )["passed"]
    skipped = phase._placement_evidence({"sites": [site | {"placed": "host"}]}, timing, "elf")
    assert not skipped["passed"] and skipped["eligible_on_host"] == ["matmul_0"]
    host = {"site": "add", "placed": "host", "alternatives": [{"unit": "host"}]}
    rejected = {"refusals": [{"code": "backend_capability", "sites": ["matmul_0", "add"]}]}
    partial = phase._placement_evidence({"sites": [site, host]}, timing, "elf", search=rejected)
    assert partial["backend_blocked_sites"] == ["add"] and partial["placement_site_count"] == 2
    assert evidence["backend_blocked_sites"] is None


def test_runtime_offload_requires_observed_compute_in_the_bound_invocation(tmp_path):
    report = tmp_path / "timing.json"
    window = {"begin_pc": 1, "end_pc": 2}
    timing = {"elf_sha256": "elf", "scope_binding": {"elf_sha256": "elf", **window},
              "counter_windows": [window], "execution_completed": True, "functional_status": "PASS",
              "feature_counts": {"target.class.compute_ws": 1}}
    outcome = base.Outcome("forward", "dense", {}, True, sha256="elf", profile={"report": str(report)})
    assert not phase.executed_device_work(outcome)
    report.write_text(json.dumps(timing))
    assert phase.executed_device_work(outcome)
    report.write_text(json.dumps(timing | {"feature_counts": {"target.class.compute_ws": 0}}))
    assert not phase.executed_device_work(outcome)
    report.write_text(json.dumps(timing | {"elf_sha256": "another-elf"}))
    assert not phase.executed_device_work(outcome)
    phase.require_device_work(outcome)
    assert not outcome.passed
    assert "did not establish accelerator compute" in outcome.detail


def test_backend_form_hint_respects_the_selected_unit_and_hides_private_data(tmp_path):
    manifest = SimpleNamespace(target="renamed", accepts=("dispatch",))
    search = tmp_path / "input.dispatch-search.json"
    refusal = {"code": "backend_capability", "unit": "renamed", "parameters": {"batch": 123}}
    search.write_text(json.dumps({"refusals": [refusal, dict(refusal, unit="other", parameters={"relu": True})]}))
    hint = panel.missing_forms(tmp_path, manifest)
    assert "dispatch_batched" in hint and "123" not in hint and "relu" not in hint
    manifest.accepts += ("dispatch_batched",)
    assert not panel.missing_forms(tmp_path, manifest)
    search.write_text("malformed")
    assert not panel.missing_forms(tmp_path, manifest)


def test_simulation_timeout_includes_service_but_excludes_queue_time(monkeypatch):
    from contextlib import contextmanager

    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(execution, "time", SimpleNamespace(monotonic=lambda: clock.now))

    @contextmanager
    def hold():
        clock.now += 36
        yield

    def execute(_tools, jobs, timeout):
        clock.now += timeout
        jobs[0].outcome.detail = "timeout"

    engine = SimpleNamespace(hold=hold, execute=execute)
    job = SimpleNamespace(outcome=base.Outcome("x", "example", {}, False, seconds=18.93))
    with engine.hold():
        execution.execute_job(engine, None, job, 900)
    assert job.outcome.seconds == 918.93
    assert not job.outcome.passed and job.outcome.cycles is None


def test_dense_receipt_reuses_only_the_same_elf_and_engine(tmp_path):
    import contextlib

    calls = []

    def execute(_tools, jobs, _timeout):
        outcome = jobs[0].outcome
        calls.append(outcome.sha256)
        outcome.cycles, outcome.passed = 128, True

    choice = SimpleNamespace(engine=SimpleNamespace(hold=lambda **_: contextlib.nullcontext(), execute=execute))

    def measure(elf, engine):
        outcome = base.Outcome("forward", "dense", {}, False, sha256=elf)
        job = SimpleNamespace(outcome=outcome)
        panel._execute_baseline(job, choice, None, 5, tmp_path, {"engine": engine})
        return outcome

    assert not measure("elf", "engine").reused
    reused = measure("elf", "engine")
    assert (reused.cycles, reused.passed, reused.reused) == (128, True, True)
    assert not measure("other-elf", "engine").reused
    assert not measure("elf", "other-engine").reused
    assert calls == ["elf", "other-elf", "elf"]


def test_dense_receipt_replays_offload_evidence_with_a_cached_baseline(tmp_path):
    from contextlib import nullcontext

    from merlin.oot.engines.drivers.annotated_spike import REPORT, REPORT_SCHEMA

    calls = []
    window = {"begin_pc": 1, "end_pc": 2}
    timing = {"schema": REPORT_SCHEMA, "elf_sha256": "elf", "scope_binding": {"elf_sha256": "elf", **window},
              "counter_windows": [window], "execution_completed": True, "functional_status": "PASS",
              "timing_complete": True, "estimated_cycles": 128,
              "feature_counts": {"target.class.compute_ws": 1}}

    def execute(_tools, jobs, _timeout):
        (job,) = jobs
        calls.append(job.elf)
        path = job.elf.parent / REPORT
        path.write_text(json.dumps(timing))
        job.outcome.cycles, job.outcome.passed = 128, True
        job.outcome.profile["report"] = str(path)

    choice = SimpleNamespace(engine=SimpleNamespace(hold=lambda **_: nullcontext(), execute=execute))

    def measure(name):
        outcome = base.Outcome("forward", "dense", {}, False, sha256="elf")
        folder = tmp_path / name
        folder.mkdir()
        job = SimpleNamespace(outcome=outcome, elf=folder / "forward.elf")
        panel._execute_baseline(job, choice, None, 5, tmp_path, {"engine": "engine"}, runtime_evidence=True)
        return outcome

    fresh = measure("fresh")
    assert phase.executed_device_work(fresh) and not fresh.reused
    reused = measure("reused")
    assert reused.reused and phase.executed_device_work(reused)
    assert reused.profile["target_commands"] == {"compute_ws": 1}

    receipt, = tmp_path.glob("*.json")
    record = json.loads(receipt.read_text())
    record["timing"]["elf_sha256"] = "wrong-elf"
    receipt.write_text(json.dumps(record))
    assert not measure("wrong-scope").reused
    assert len(calls) == 2


#: Cycles per MAC (per phase: per 1000) by the version's name; "picky" fails the site forward.matmul_1.
SPEED = {"slow": 4, "fast": 1, "fast_copy": 1, "picky": 2, "broken": 1}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Compilers named for their speed; ``fast_copy`` links the same ELFs as ``fast``. Nothing is compiled or run."""
    state = {"built": [], "exact": [], "executed": [], "running": 0, "peak": 0, "building": 0, "most_built": 0}
    lock = threading.Lock()

    class Local(engines.Engine):
        driver = "model-grading-test"

        def command(self, tools, elf, *, isa=None):
            return ["local"]

        def execute(self, tools, jobs, timeout_s):
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            time.sleep(state.get("sleep", 0.01))
            with lock:
                state["running"] -= 1
            for job in jobs:
                speed, program = job.outcome.sha256.split(":")
                state["executed"].append(job.outcome.sha256)
                work = math.prod(job.outcome.shape.values()) if job.outcome.shape else 1000
                job.outcome.passed = speed != "broken" and not (speed == "picky" and program == "forward.matmul_1")
                job.outcome.cycles = work * SPEED[speed]
                job.outcome.detail = f"{job.outcome.cycles} cycles" if job.outcome.passed else "1 output elements wrong"

    def compile_and_link(repo, command, plan, program, index, seed, dest, **kwargs):
        with lock:
            state["building"] += 1
            state["most_built"] = max(state["most_built"], state["building"])
            state["exact"].append(program.exact_float)
            state["built"].append((repo.name, program.name, kwargs["inputs"], kwargs["goldens"]))
        time.sleep(state.get("build_sleep", 0))
        with lock:
            state["building"] -= 1
        dest.mkdir(parents=True, exist_ok=True)
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        # A phase's compiler-facing name is always "forward": its stored inputs tell the phases apart.
        name = program.name if program.shape else f"phase{len(kwargs['inputs'][0])}"
        outcome.sha256 = f"{repo.name.replace('_copy', '')}:{name}"
        outcome.elf = str(dest / "p.elf")
        return outcome, engines.Job(dest / "p.elf", dest, "gemmini", outcome)

    monkeypatch.setitem(base._DRIVERS, Local.driver, Local)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "8")
    monkeypatch.setenv(execution.FRESH_ENV, "1")
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    sims = tmp_path / "sims"
    sims.mkdir()
    for level in ("functional", "cycle-approx", "cycle-accurate"):
        option = {"name": f"local-{level}", "driver": Local.driver, "binaries": {}, "run": {"concurrency": 2}}
        (sims / f"{level}.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "gemmini",
                                                        "fidelity": level, "options": [option]}))  # fmt: skip
    state["sims"] = sims
    state["repos"] = {name: make_compiler(tmp_path / name) for name in SPEED}
    for name, repo in state["repos"].items():  # the runs cache keys outcomes by the tree: speeds differ in content
        (repo / "speed").write_text(name.replace("_copy", ""))
    monkeypatch.setattr(execution.Tools, "find", staticmethod(_tools))
    return state


def _sites(fake, tmp_path, *names, **options):
    specs = [str(fake["repos"][n]) for n in names]
    return qualify.grade(specs, BUNDLE, seed=3, sims=fake["sims"], out=tmp_path / "o",
                         tools=_tools(), **options)  # fmt: skip


def _tools(*, repo=None):
    return SimpleNamespace(compile_env=dict, bin="")


# ---- every site -----------------------------------------------------------------------------------------


def test_all_sites_are_every_eligible_site_and_max_macs_zero_lifts_the_bound(tmp_path, fake):
    bounded = qualify.qualify(fake["repos"]["fast"], BUNDLE, count=None, max_macs=300, seed=3, sims=fake["sims"],
                              out=tmp_path / "a", tools=_tools())  # fmt: skip
    assert [c["name"] for c in bounded["checks"]] == ["forward.matmul_1", "forward.matmul_2"]
    assert bounded["skipped"] == [{"site": "forward.matmul_0", "shape": "16x27x4", "macs": 1728,
                                   "reason": "above 300 MACs"}]  # fmt: skip
    every = qualify.qualify(fake["repos"]["fast"], BUNDLE, count=None, max_macs=0, seed=3, sims=fake["sims"],
                            out=tmp_path / "b", tools=_tools())  # fmt: skip
    assert every["passed"] and every["metrics"]["sites_chosen"] == every["metrics"]["sites_total"] == 3
    assert every["skipped"] == [] and every["checks"][0]["detail"].startswith("16x27x4 (model operands): ")
    found = [qualify.Site("p", f"r{i}", i, (8, 8, 8)) for i in range(5)]
    assert len(qualify.choose(found, None, seed=1, max_macs=0)[0]) == 5


def test_the_cli_takes_sites_all(tmp_path, fake, capsys):
    argv = ["qualify", str(fake["repos"]["fast"]), "--bundle", str(BUNDLE), "--sites", "all", "--max-macs", "0",
            "--seed", "3", "--fidelity", "functional", "--sims", str(fake["sims"]), "--out", str(tmp_path / "o"),
            "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["sites_chosen"] == 3
    with pytest.raises(SystemExit):
        cli.main(["qualify", "--sites", "none"])


@pytest.mark.parametrize("exact", [False, True])
def test_the_cli_compares_whole_phases_exactly_on_request(tmp_path, fake, phases, exact, capsys):
    argv = ["qualify", str(fake["repos"]["fast"]), "--bundle", str(BUNDLE), "--fidelity", "functional",
            "--sims", str(fake["sims"]), "--verdict", *["--exact-float"] * exact]  # fmt: skip
    assert cli.main([*argv, "--whole-phase", "--out", str(tmp_path / "o")]) == 0
    assert fake["exact"] == [exact] * len(phases)
    assert ("float policy" in json.loads(capsys.readouterr().out)["oracle"]) is not exact


def test_the_cli_applies_each_limit_on_request(tmp_path, fake, phases, capsys, monkeypatch):
    seen = {}
    monkeypatch.setattr(phase, "grade", lambda *args, **options: seen.update(options) or SimpleNamespace(
        reports=[SimpleNamespace(build_error=None)],
        verdict_of=lambda *_: {"passed": True, "summary": "1/1", "checks": [{"name": "a", "passed": True}]}))
    monkeypatch.setattr(phase.code_growth, "check", lambda *args, **options: [{"name": "code growth of matmul", "passed": False}])
    argv = ["qualify", str(fake["repos"]["fast"]), "--bundle", str(BUNDLE), "--fidelity", "functional", "--sims", str(fake["sims"]),
            "--verdict", "--whole-phase", "--limit-host-work"]
    for growth in (False, True):
        assert cli.main([*argv, *["--limit-code-growth"] * growth, "--out", str(tmp_path / str(growth))]) == 0
        assert json.loads(capsys.readouterr().out)["passed"] is not growth
        assert seen["limit_host_work"]


# ---- a baseline -----------------------------------------------------------------------------------------


def test_a_baseline_runs_the_same_sites_on_the_same_operands_and_reports_speedup(tmp_path, fake):
    result = qualify.qualify(fake["repos"]["fast"], BUNDLE, count=None, max_macs=0, seed=3, sims=fake["sims"],
                             out=tmp_path / "o", tools=_tools(), baseline=fake["repos"]["slow"])  # fmt: skip
    metrics = result["metrics"]
    assert result["passed"] and metrics["speedup"] == 4.0 and metrics["baseline_failed"] == {}
    assert metrics["speedup_by_program"] == dict.fromkeys(metrics["cycles_by_program"], 4.0)
    assert all(metrics["baseline_cycles_by_program"][s] == 4 * c for s, c in metrics["cycles_by_program"].items())
    assert metrics["baseline_cycles"] == round(4 * metrics["cycles"], 3)
    assert "baseline 6912 cycles, speedup 4.0x" in result["checks"][0]["detail"]
    operands = {}
    for repo, site, inputs, _ in fake["built"]:
        operands.setdefault(site, set()).add(id(inputs))
    assert all(len(ids) == 1 for ids in operands.values())  # one capture, the same arrays for both compilers
    assert result["out"] == str((tmp_path / "o" / "candidate").resolve()) and (tmp_path / "o" / "baseline").is_dir()


def test_a_site_the_baseline_fails_is_reported_and_never_fails_the_candidate(tmp_path, fake):
    result = qualify.qualify(fake["repos"]["fast"], BUNDLE, count=None, max_macs=0, seed=3, sims=fake["sims"],
                             out=tmp_path / "o", tools=_tools(), baseline=fake["repos"]["picky"])  # fmt: skip
    assert result["passed"] and all(c["passed"] for c in result["checks"])
    assert list(result["metrics"]["baseline_failed"]) == ["forward.matmul_1"]
    assert result["checks"][1]["detail"] == ("16x4x4 (model operands): 256 cycles; baseline failed: 16x4x4 (model "
                                             "operands): 1 output elements wrong")  # fmt: skip
    assert set(result["metrics"]["speedup_by_program"]) == {"forward.matmul_0", "forward.matmul_2"}
    assert result["metrics"]["speedup"] == 2.0
    # run's own baseline still gates: a program its baseline fails fails there, as before.
    report = execution.RunReport("e", 1, results=[execution.Outcome("p", "matmul", {}, True, cycles=1)])
    other = execution.RunReport("e", 1, results=[execution.Outcome("p", "matmul", {}, False, "wrong")])
    assert not execution.verdict(report, other)["passed"] and execution.verdict(report, other, gate=False)["passed"]
    broken = execution.RunReport("e", 1, build_error="no make")
    assert execution.verdict(report, broken, gate=False)["metrics"]["baseline_failed"] == {"p": "no make"}


# ---- whole phases ---------------------------------------------------------------------------------------


@pytest.fixture
def phases(monkeypatch):
    """The fixture bundle's phase, three times under three names (one captured phase stands in for each)."""
    (real,) = phase.prepare(phase.load_bundle(BUNDLE))
    copies = [real, *(SimpleNamespace(**{**vars(real), "name": f"forward_{c}"}) for c in "bc")]
    monkeypatch.setattr(phase, "prepare", lambda admitted, design: list(copies))
    load = phase.load_program

    def load_program(path, name, *, io_only=False):  # each phase's capture is told apart by its first input's length
        data = load(path, "forward", io_only=io_only)
        n = [p.name for p in copies].index(name)
        data.arguments = [np.concatenate([data.arguments[0]] * (n + 1)), *data.arguments[1:]]
        return data

    monkeypatch.setattr(phase, "load_program", load_program)
    return [p.name for p in copies]


def test_phases_run_at_once_in_their_order_up_to_the_engine_concurrency(tmp_path, fake, phases):
    fake["build_sleep"] = 0.05
    result = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "o", sims=fake["sims"], tools=_tools())
    assert result["passed"] and [c["name"] for c in result["checks"]] == phases
    assert [p["name"] for p in result["programs"]] == phases and result["programs"][0]["arguments"] >= 1
    assert fake["most_built"] == 2  # three phases, the engine's run.concurrency (2) of them in flight
    assert {d.name for d in (tmp_path / "o").iterdir()} == {"phase-0", "phase-1", "phase-2"}
    fake["most_built"] = 0
    phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "serial", sims=fake["sims"], tools=_tools(),
                        jobs=1)  # fmt: skip
    assert fake["most_built"] == 1
    fake["most_built"] = 0
    phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "wide", sims=fake["sims"], tools=_tools(),
                        jobs=3)  # fmt: skip
    assert fake["most_built"] == 3  # --jobs overrides the engine's cap on phases in flight
    with pytest.raises(FileExistsError):
        phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "o", sims=fake["sims"], tools=_tools())


def test_one_phase_or_a_set_of_phases_is_chosen_by_name(tmp_path, fake, phases):
    for out, program, names in (("one", phases[1], phases[1:2]), ("two", {phases[0], phases[2]}, [phases[0], phases[2]])):
        report = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / out, sims=fake["sims"],
                                     tools=_tools(), program=program)
        assert [check["name"] for check in report["checks"]] == names


def test_only_the_chosen_phases_are_prepared(tmp_path, fake, phases, monkeypatch):
    prepared, prepare = [], phase.prepare
    monkeypatch.setattr(phase, "prepare", lambda bundle, design: prepared.append((len(bundle.programs), design.name)) or prepare(bundle, design))
    for name in ("forward", "forward_b"):  # the bundle itself holds only the first
        phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / name, sims=fake["sims"], tools=_tools(),
                            program=name)
    assert prepared == [(1, "gemmini"), (0, "gemmini")]


def test_a_work_limit_runs_every_smaller_phase_and_names_the_others(tmp_path, fake, phases, monkeypatch):
    work = dict(zip(phases, (10, 30, 20), strict=True))
    monkeypatch.setattr(phase, "_cost", lambda p: work[p.name])
    limited = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "o", sims=fake["sims"], tools=_tools(),
                                  max_work=20)
    assert [check["name"] for check in limited["checks"]] == [phases[0], phases[2]] and limited["passed"]
    assert limited["metrics"]["larger_phases"] == [phases[1]] and "; 1 larger phases not run" in limited["summary"]
    with raises(ValueError, contains="no phase takes at most 1 "):
        phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "none", sims=fake["sims"], tools=_tools(),
                            max_work=1)


def test_the_work_of_a_phase_counts_the_loops_between_its_input_and_its_result():
    module = parse_module("""
      func.func @forward(%x: tensor<4xi8>) -> tensor<4xi8> {
        %e = tensor.empty() : tensor<4x100xi8>
        %w = linalg.broadcast ins(%x : tensor<4xi8>) outs(%e : tensor<4x100xi8>) dimensions = [1]
        %o = tensor.empty() : tensor<4xi8>
        %r = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>],
                             iterator_types = ["parallel", "reduction"]}
             ins(%w : tensor<4x100xi8>) outs(%o : tensor<4xi8>) {
          ^bb0(%a: i8, %b: i8):
            %m = arith.maxsi %a, %b : i8
            linalg.yield %m : i8
        } -> tensor<4xi8>
        func.return %r : tensor<4xi8>
      }""")
    assert phase._cost(SimpleNamespace(name="forward", module=module)) == 400 + 400 + 4 + 4 + 1


def test_a_work_limit_leaves_out_a_phase_that_the_bundle_marks_slow(tmp_path, fake, phases, monkeypatch):
    prepared = phase.prepare(None, None)
    prepared[1].program = replace(prepared[1].program, record=prepared[1].program.record | {"slow": True})
    monkeypatch.setattr(phase, "prepare", lambda admitted, design: prepared)
    monkeypatch.setattr(phase, "_cost", lambda _: 1)
    for limit, left_out in ((None, None), (20, [phases[1]])):
        report = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / str(limit), sims=fake["sims"],
                                     tools=_tools(), max_work=limit)
        assert report["metrics"].get("larger_phases") == left_out and len(report["checks"]) == (2 if limit else 3)


def test_a_whole_phase_baseline_measures_and_never_fails(tmp_path, fake, phases):
    result = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "o", sims=fake["sims"],
                                 tools=_tools(), baseline=fake["repos"]["slow"])  # fmt: skip
    assert result["passed"] and result["metrics"]["speedup"] == 4.0
    assert result["metrics"]["speedup_by_program"] == dict.fromkeys(phases, 4.0)
    broken = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "p", sims=fake["sims"],
                                 tools=_tools(), baseline=fake["repos"]["broken"])  # fmt: skip
    assert broken["passed"] and set(broken["metrics"]["baseline_failed"]) == set(phases)
    assert broken["metrics"]["speedup"] is None


@pytest.fixture
def atlas(tmp_path, fake, phases, monkeypatch):
    """Grade a compiler for Atlas on functional Spike under a design that states ``stated``."""
    local = base._DRIVERS["model-grading-test"]
    monkeypatch.setitem(base._DRIVERS, "spike", type("Spike", (local,), {"driver": "spike"}))
    sims = tmp_path / "atlas-sims"
    sims.mkdir()
    (sims / "functional.json").write_text(json.dumps({
        "schema": "merlin.oot.sims", "target": "atlas", "fidelity": "functional",
        "options": [{"name": "local", "driver": "spike", "binaries": {}, "run": {}}],
    }))
    repo = fake["repos"]["fast"]
    manifest = json.loads((repo / "merlin-oot.json").read_text())
    (repo / "merlin-oot.json").write_text(json.dumps({**manifest, "target": "atlas"}))
    spec = write_design(load_design(designs.root() / "atlas/spec"), tmp_path / "atlas/spec")
    software = (spec / "sw.py").read_text()

    def grade(out, stated=None):
        limits = f"'host_work_limits': {stated}, " if stated else ""
        (spec / "sw.py").write_text(software.replace("SOFTWARE = {", "SOFTWARE = {" + limits, 1))
        return phase.qualify_phase(repo, BUNDLE, out=tmp_path / out, sims=sims, tools=_tools(), design=spec.parent,
                                   fidelity="functional", limit_host_work=True)

    return grade


def test_a_designs_own_host_work_limits_decide_the_grade(atlas, monkeypatch):
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: host_work.HostWork(arithmetic=6))  # for two outputs
    default = atlas("default")
    assert not default["passed"] and "3.00 host arithmetic" in default["checks"][0]["detail"]
    assert atlas("looser", "{'arithmetic_per_element': 4}")["passed"]
    tighter = atlas("tighter", "{'arithmetic_per_element': 2}")
    assert not tighter["passed"] and "(limit 2)" in tighter["checks"][0]["detail"]


def test_only_a_program_that_the_graded_bundle_marks_has_no_limit(atlas, monkeypatch):
    prepared = phase.prepare(None, None)
    mapped, marked = prepared[0], prepared[1]
    marked.program = replace(marked.program, record=marked.program.record | {"host_only": "region_refused:not_linear"})
    monkeypatch.setattr(phase, "prepare", lambda admitted, design: [mapped, marked])
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: host_work.HostWork(arithmetic=6))
    result = atlas("marked")
    assert [check["passed"] for check in result["checks"]] == [False, True] and not result["passed"]
    assert "the host does the work" in result["checks"][0]["detail"]
    assert result["metrics"]["host_only"] == {"programs": 1, "reasons": {"region_refused:not_linear": 1}}
    assert "no limit on host work for 1 programs" in result["summary"]


def test_malformed_host_work_limits_are_refused_before_a_program_is_built(atlas, fake):
    with raises(ValueError, contains="host_work_limits must state"):
        atlas("typo", "{'arithmetic': 4}")
    assert not fake["built"]


# ---- several versions together --------------------------------------------------------------------------


def test_versions_on_a_models_sites_share_operands_elfs_and_match_each_alone(tmp_path, fake):
    grading = _sites(fake, tmp_path, "slow", "fast", "fast_copy", count=None, max_macs=0)
    assert grading.labels == ["slow", "fast", "fast_copy"] and grading.passed
    assert (grading.simulations, grading.shared) == (6, 3)  # fast_copy's three ELFs are fast's
    assert sorted(grading.same_elf.get("fast", {}) | grading.same_elf.get("fast_copy", {})) == \
           ["forward.matmul_0", "forward.matmul_1", "forward.matmul_2"]  # fmt: skip
    assert grading.comparison()["speedup"] == {"slow": 1.0, "fast": 4.0, "fast_copy": 4.0}
    together = grading.verdicts()
    assert together["fast"]["metrics"]["sites_chosen"] == 3 and together["fast"]["summary"].startswith(
        "merlin_fixture/int8: 3/3 contraction sites correct")
    for name in ("slow", "fast", "fast_copy"):
        alone = qualify.qualify(fake["repos"][name], BUNDLE, count=None, max_macs=0, seed=3, sims=fake["sims"],
                                out=tmp_path / f"alone-{name}", tools=_tools())  # fmt: skip
        assert alone["checks"] == together[name]["checks"] and alone["metrics"]["cycles"] == \
               together[name]["metrics"]["cycles"]  # fmt: skip


def test_versions_on_whole_phases_share_captures_and_match_each_alone(tmp_path, fake, phases):
    grading = phase.grade([str(fake["repos"][n]) for n in ("slow", "fast", "fast_copy")], BUNDLE, out=tmp_path / "o",
                          sims=fake["sims"], tools=_tools())  # fmt: skip
    assert grading.passed and (grading.simulations, grading.shared) == (6, 3)
    assert sorted(grading.same_elf.get("fast", {}) | grading.same_elf.get("fast_copy", {})) == sorted(phases)
    goldens = {}
    for _, _, _, stored in fake["built"]:
        identity = id(stored)
        goldens[identity] = goldens.get(identity, 0) + 1
    assert sorted(goldens.values()) == [3, 3, 3]  # each phase's capture read once, for all three versions
    together = grading.verdicts()
    for name in ("slow", "fast"):
        alone = phase.qualify_phase(fake["repos"][name], BUNDLE, out=tmp_path / f"alone-{name}", sims=fake["sims"],
                                    tools=_tools())  # fmt: skip
        assert alone["checks"] == together[name]["checks"] and alone["programs"] == together[name]["programs"]


def test_the_cli_grades_versions_and_a_baseline_on_sites_and_phases(tmp_path, fake, phases, capsys):
    common = ["--bundle", str(BUNDLE), "--seed", "3", "--sims", str(fake["sims"]), "--verdict"]
    repos = fake["repos"]
    assert cli.main(["qualify", str(repos["slow"]), f"quick={repos['fast']}", "--fidelity", "functional",
                     "--out", str(tmp_path / "a"), *common]) == 0  # fmt: skip
    verdict = json.loads(capsys.readouterr().out)
    assert [c["name"] for c in verdict["checks"]] == ["slow", "quick"] and verdict["metrics"]["speedup"]["quick"] == 4.0
    assert verdict["versions"]["quick"]["metrics"]["model"] == "merlin_fixture/int8"
    assert cli.main(["qualify", str(repos["fast"]), "--baseline", str(repos["slow"]), "--fidelity", "functional",
                     "--out", str(tmp_path / "b"), *common]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["metrics"]["speedup"] == 4.0
    assert cli.main(["qualify", str(repos["fast"]), "--whole-phase", "--baseline-from-env", "--out",
                     str(tmp_path / "c"), *common]) == 0  # fmt: skip
    assert "speedup" not in json.loads(capsys.readouterr().out)["metrics"]  # $MERLIN_BASELINE unset: no baseline
    assert cli.main(["qualify", str(repos["fast"]), str(repos["slow"]), "--whole-phase", "--out", str(tmp_path / "d"),
                     *common]) == 0  # fmt: skip
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["metrics"]["speedup"] == {"fast": 1.0, "slow": 0.25} and verdict["metrics"]["programs"] == phases


@pytest.mark.parametrize("whole", [False, True], ids=["sites", "phases"])
def test_every_option_works_at_any_fidelity(tmp_path, fake, phases, capsys, whole):
    repos = fake["repos"]
    for n, level in enumerate(("functional", "cycle-approx", "cycle-accurate")):
        argv = ["qualify", str(repos["fast"]), "--bundle", str(BUNDLE), "--fidelity", level, "--sims", str(fake["sims"]),
                "--baseline", str(repos["slow"]), "--out", str(tmp_path / f"{n}"), "--verdict",
                *(["--whole-phase"] if whole else ["--sites", "all", "--max-macs", "0"])]  # fmt: skip
        assert cli.main(argv) == 0
        verdict = json.loads(capsys.readouterr().out)
        assert verdict["passed"] and verdict["metrics"]["speedup"] == 4.0
        assert (verdict["metrics"]["fidelity"], verdict["metrics"]["engine"]) == (level, f"local-{level}")


def test_unchanged_versions_reuse_site_outcomes_keyed_by_their_operands(tmp_path, fake, monkeypatch):
    monkeypatch.delenv(execution.FRESH_ENV)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    first = _sites(fake, tmp_path / "1", "slow", "fast", count=2)
    fake["built"].clear()
    second = _sites(fake, tmp_path / "2", "slow", "fast", count=2)
    assert fake["built"] == [] and second.simulations == 0 and all(o.reused for r in second.reports for o in r.results)
    assert first.comparison()["cycles"] == second.comparison()["cycles"]
    assert [c["detail"].split(":")[0] for c in second.verdicts()["fast"]["checks"]] == \
           [c["detail"].split(":")[0] for c in first.verdicts()["fast"]["checks"]]  # fmt: skip
    monkeypatch.setattr(qualify, "operands_digest", lambda arrays: "other operands")
    third = _sites(fake, tmp_path / "3", "slow", "fast", count=2)
    assert third.simulations == 4  # the same programs on other operands are run again


# ---- choosing a version ---------------------------------------------------------------------------------


@pytest.mark.parametrize("invalid", [True, math.inf, -math.inf, math.nan])
def test_a_version_needs_finite_measurements_to_win_or_clear_a_gate(invalid):
    grading = SimpleNamespace(
        labels=["base", "candidate"], baseline=0, comparison=lambda: {},
        verdicts=lambda: {name: {"passed": True, "metrics": {"speedup": speed, "coverage": coverage}}
                          for name, speed, coverage in [("base", 1, 1), ("candidate", invalid, 2)]},
    )
    for gates, metric in [(["passed"], "speedup"), (["speedup >= 1"], "coverage")]:
        decision = versions.select(grading, gates, metric)
        assert decision.winner == "base" and not decision.fallback
        assert decision.ranking[-1]["reasons"]
        json.dumps(decision.to_dict(), allow_nan=False)


def test_select_takes_the_fastest_passing_version_ties_to_the_earlier_and_falls_back_to_the_baseline(tmp_path, fake):
    grading = _sites(fake, tmp_path, "slow", "picky", "fast", "fast_copy", "broken", count=None, max_macs=0)
    chosen = versions.select(grading, ["passed"], "speedup")
    assert (chosen.winner, chosen.fallback) == ("fast", False)
    assert [r["label"] for r in chosen.ranking] == ["fast", "fast_copy", "slow", "picky", "broken"]
    assert [r["eligible"] for r in chosen.ranking] == [True, True, True, False, False]
    assert chosen.ranking[3]["reasons"][0].startswith("failed: merlin_fixture/int8: 2/3 contraction sites correct")
    assert chosen.ranking[4]["reasons"][-1] == "no speedup"  # it passes no site: no speed to rank
    assert versions.select(grading, ["forward.matmul_0"], "speedup").winner == "fast"  # picky passes this site
    gated = versions.select(grading, ["passed", "speedup >= 5"], "speedup")
    assert (gated.winner, gated.fallback) == ("slow", True)
    assert [r["label"] for r in gated.ranking] == ["slow", "picky", "fast", "fast_copy", "broken"]
    assert gated.ranking[2]["reasons"] == ["speedup 4.0 is not >= 5"]
    own = versions.select(grading, [lambda label, v: "not this one" if label == "fast" else None], "speedup")
    assert own.winner == "fast_copy" and {r["label"]: r["reasons"] for r in own.ranking}["fast"] == ["not this one"]
    lowest = versions.select(grading, ["passed"], "sites_chosen")  # a verdict metric; all equal: the first
    assert lowest.winner == "slow" and versions.select(grading, ["passed"], "speedup").to_dict()["winner"] == "fast"


# ---- a staged pipeline's tiers --------------------------------------------------------------------------


def test_compile_only_compiles_and_links_every_phase_and_runs_none(tmp_path, fake, phases, capsys, monkeypatch):
    result = phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=tmp_path / "o", sims=fake["sims"], tools=_tools(),
                                 fidelity="functional", compile_only=True)  # fmt: skip
    assert result["passed"] and fake["executed"] == [] and len(fake["built"]) == len(phases)
    assert result["summary"] == "3/3 phases compile and link (not executed)"
    assert result["metrics"]["compile_only"] and "cycles" not in result["metrics"]
    assert all(c["detail"].startswith("compiled and linked; not executed") for c in result["checks"])
    monkeypatch.setenv("MERLIN_BUNDLE_TEST", str(BUNDLE))
    monkeypatch.delenv(cli.QUALIFY_BUNDLE, raising=False)
    argv = ["qualify", str(fake["repos"]["fast"]), "--bundle-env", "MERLIN_BUNDLE_TEST", "--whole-phase",
            "--compile-only", "--sims", str(fake["sims"]), "--out", str(tmp_path / "cli"), "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"] and verdict["metrics"]["engine"] == "compile-only" and fake["executed"] == []
    assert cli.main(["qualify", "--bundle-env", "MERLIN_BUNDLE_NONE", "--verdict"]) == 2
    assert "set MERLIN_BUNDLE_NONE" in capsys.readouterr().err
    assert cli.main(["qualify", "--bundle", str(BUNDLE), "--compile-only", "--verdict"]) == 2  # whole phases only


def test_programs_without_a_cycle_estimate_are_correct_named_and_left_out_of_the_speedup():
    def outcomes(*cycles):
        return [execution.Outcome(f"p{i}", "matmul", {}, True, cycles=c) for i, c in enumerate(cycles)]

    report = execution.RunReport("spike-timing", 1, results=outcomes(100, None, 300, 50))
    base = execution.RunReport("spike-timing", 1, results=outcomes(200, 400, None, 100))
    verdict = execution.verdict(report, base)
    metrics = verdict["metrics"]
    assert verdict["passed"] and metrics["untimed"] == ["p1", "p2"] and metrics["untimed_count"] == 2
    assert metrics["speedup_by_program"] == {"p0": 2.0, "p3": 2.0} and metrics["speedup"] == 2.0
    assert "2 correct with no cycle estimate" in verdict["summary"]
    assert "untimed" not in execution.verdict(execution.RunReport("e", 1, results=outcomes(5)))["metrics"]


def test_min_speedup_fails_a_version_not_faster_by_enough():
    report = execution.RunReport("gsim", 1, results=[execution.Outcome("p", "matmul", {}, True, cycles=100)])
    base = execution.RunReport("gsim", 1, results=[execution.Outcome("p", "matmul", {}, True, cycles=110)])
    verdict = execution.verdict(report, base)
    assert cli.min_speedup(verdict, 1.0, True)["passed"]
    slower = cli.min_speedup(verdict, 1.2, True)
    assert not slower["passed"] and slower["checks"][-1]["detail"] == ("geomean speedup over the baseline 1.1x, needs "
                                                                     "at least 1.2x")  # fmt: skip
    alone = execution.verdict(report)
    assert not cli.min_speedup(alone, 1.0, False)["passed"]  # nothing measured is not a confirmation


def test_a_program_the_engine_gives_no_result_is_judged_on_another_fidelity(tmp_path, fake):
    repo = fake["repos"]["fast"]
    first = execution.run(repo, fidelity="cycle-approx", count=3, seed=5, families=("matmul",), sims=fake["sims"],
                          out=tmp_path / "o", tools=_tools())  # fmt: skip
    crashed = first.results[1]
    crashed.passed, crashed.cycles = False, None
    crashed.detail = "spike-timing exit 1 with no result (a trap, hang or crash): bad address"
    first.results[2].passed, first.results[2].detail = False, "3 output elements wrong; first: x"  # a real failure
    fake["executed"].clear()
    again = execution.escalate(repo, first, fidelity="cycle-accurate", count=3, families=("matmul",),
                               sims=fake["sims"], tools=_tools())  # fmt: skip
    assert len(fake["executed"]) == 1  # only the program that gave no result runs again
    escalated = again.results[1]
    assert escalated.passed and escalated.cycles is None and escalated.program == crashed.program
    assert escalated.detail.startswith("correct on local-cycle-accurate; local-cycle-approx gave no result")
    assert escalated.profile["escalated"]["fidelity"] == "cycle-accurate" and escalated.profile["escalated"]["cycles"]
    assert not again.results[2].passed  # wrong outputs are not escalated
    assert execution.verdict(again)["metrics"]["untimed"] == [crashed.program]


def test_placement_can_replay_a_completed_invocation_without_crediting_refused_cycles(tmp_path, monkeypatch):
    from merlin.oot.engines.drivers.annotated_spike import REPORT_SCHEMA, summarize
    from merlin.oot.grading import dispatch_trace, window_evidence

    path = tmp_path / "report.json"
    scope = dict(elf_sha256="elf", begin_pc=8, end_pc=32)
    refusal = "typed masked-write source epoch intersects unsupported external shared-cache service before full fence"
    timing = dict(schema=REPORT_SCHEMA, execution_completed=True, functional_status="PASS",
                  scope_binding=scope, counter_windows=[dict(scope, estimated_cycles=200)],
                  timing_complete=False, estimated_cycles=None, unresolved=[refusal],
                  model_sha256="model", elf_sha256="elf")
    outcome = engines.Outcome("program", "whole", {}, True, sha256="elf", profile=summarize(timing, path))
    choice = SimpleNamespace(engine=SimpleNamespace(driver="annotated-spike"),
                             engine_build={"pinned": True, "sha256": {"model": "model"}})
    seen = []
    monkeypatch.setattr(dispatch_trace, "replay", lambda _, binding, *a, **kw: seen.append(binding))

    def check(**change):
        measurement.write(path, timing | change)
        window_evidence._placement_calls(outcome, [], None, "device", None, timeout=1, choice=choice)

    check()
    assert seen == [scope] and outcome.cycles is None and not outcome.profile["timing_complete"]
    with pytest.raises(ValueError, match="complete, digest-bound timing"):
        dispatch_trace.capture(outcome, [], None, "device", None, timeout=1, choice=choice)
    for change in (dict(model_sha256="other"), dict(elf_sha256="other"), dict(execution_completed=False),
                   dict(counter_windows=[]), dict(scope_binding=dict(scope, end_pc=88)), dict(estimated_cycles=200),
                   dict(functional_status="FAIL"), dict(unresolved=[refusal, "missing commands"]), dict(unresolved=[])):
        with pytest.raises(ValueError, match="placement replay"):
            check(**change)
    assert seen == [scope]


def test_only_a_bound_window_can_explain_a_phase_mac_shortfall(monkeypatch):
    from merlin.oot.grading import window_evidence

    geometry = dict(input_shape=[1, 1, 2, 1], kernel=[1, 2], stride=[1, 1], dilation=[1, 1],
                    padding=[0, 1, 0, 0], filters=2)
    route = dict(unit="device", variant=1, parameters={"direct_convolution": geometry})
    site = dict(site="padded", placed="device", variant=1, alternatives=[route],
                kind="integer", shape=[2, 2, 2, 2])
    placement = {"sites": [site]}
    # The second, unpadded contraction still owes all 12 of its MACs.
    native = site | {"shape": [1, 1, 1, 3, 2, 1, 1, 2], "output_shape": [1, 2, 1, 2]}
    assert window_evidence.selected_windows({"sites": [native]}) == window_evidence.selected_windows(placement)
    with pytest.raises(ValueError, match="output dimensions disagree"):
        window_evidence.selected_windows({"sites": [native | {"output_shape": [1, 2, 2, 1]}]})
    original = dict(passed=False, eligible_on_host=[], observed_device_computes=4,
                    expected_contraction_macs=20, observed_device_macs=18, elf_sha256="measured")
    proof = dict(elf_sha256="measured", calls=[dict(dense_macs=8, executed_macs=6, computes=3)])
    monkeypatch.setattr(window_evidence, "verify", lambda *args: proof)
    result = original.copy()
    window_evidence.reconcile(result, placement, None, None)
    assert result["passed"] and result["omitted_padding_macs"] == 2
    for change in (dict(elf_sha256="stale"), dict(observed_device_computes=2), dict(eligible_on_host=["other"]),
                   dict(observed_device_macs=17), dict(observed_device_macs=19)):
        result = original | change
        window_evidence.reconcile(result, placement, None, None)
        assert not result["passed"]
    with pytest.raises(ValueError, match="dimensions disagree"):
        window_evidence.selected_windows({"sites": [site | {"shape": [2, 3, 3, 2]}]})


def test_reference_reports_only_complete_matched_families_and_separates_hardware():
    cases = {"a": {"family": "dense"}, "b": {"family": "dense"}, "c": {"family": "other"}}
    ref = {"cases": {k: dict(cycles=100, firesim_cycles=90) for k in cases}}
    measured = {"a": dict(passed=True, status="timed", cycles=102),
                "b": dict(passed=True, status="timed", cycles=103),
                "c": dict(passed=False, status="failed", cycles=1)}
    model = historical_series._paired_panel(cases, ref, measured, hardware=False)
    assert model["all"] == dict(paired=2, total=3, speedup=None, within_2pct=1, missing=["c"], regressions=["b"])
    assert model["families"]["dense"]["speedup"] == execution.geomean([100 / 102, 100 / 103])
    assert historical_series._paired_panel(cases, ref, {}, hardware=True)["all"]["paired"] == 0
    hw = historical_series._paired_panel(cases, ref, measured, hardware=True)
    assert hw["all"]["regressions"] == ["a", "b"]


def test_a_whole_phase_on_functional_spike_must_obey_the_command_rules(atlas, monkeypatch):
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: host_work.HostWork())
    monkeypatch.setattr(phase.command_rules, "declared", lambda *_: "rules")
    monkeypatch.setattr(phase.command_rules, "measure", lambda *_, **__: "no fence")
    result = atlas("rules")
    assert not result["passed"] and all("unsafe on the hardware: no fence" in check["detail"] for check in result["checks"])


def test_a_run_of_no_program_does_not_pass():
    assert not execution.verdict(execution.RunReport("local", 0))["passed"]


def test_a_sandboxed_compile_cannot_read_the_bundle_the_run_or_the_private_inputs(tmp_path, fake, phases, monkeypatch):
    denied = []
    monkeypatch.setattr(phase, "_jail", lambda paths: denied.extend(paths))
    out, private = tmp_path / "o", tmp_path / "seeds"
    phase.qualify_phase(fake["repos"]["fast"], BUNDLE, out=out, sims=fake["sims"], tools=_tools(), sandbox=True, private_inputs=(private,))
    assert {Path(BUNDLE).resolve(), out.resolve(), private} <= set(denied)
