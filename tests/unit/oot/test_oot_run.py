"""Executed grading without an engine: the C ABI, the compile record's artifact, the harness, verdicts, seeds."""

import hashlib
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises
from oot_fixtures import make_compiler

from merlin.oot import cli
from merlin.oot.grading import probe
from merlin.oot.grading import run as execution
from merlin.oot.repository import provenance, scaffold
from merlin.verification import reference


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="requires Linux process descriptors")
def test_compile_timeout_reaps_a_compiler_in_a_nested_session(tmp_path, monkeypatch):
    from merlin.oot.repository import driver

    child = tmp_path / "child"
    parent = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"pathlib.Path({str(child)!r}).write_text(str(p.pid)); time.sleep(60)"
    )
    real_stop = driver._stop_compile

    def check_stopped(proc):
        fd = os.pidfd_open(int(child.read_text()))
        try:
            real_stop(proc)
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            assert poll.poll(1000), "nested compiler is still running"
        finally:
            os.close(fd)

    monkeypatch.setattr(driver, "_stop_compile", check_stopped)
    assert driver.run_command(("{python}", "-c", parent), tmp_path, {}, 1) == "timed out after 1s"


def test_the_abi_comes_from_the_program_signature():
    plain = execution.signature(probe.matmul_program(3, 5, 7))
    biased = execution.signature(probe.matmul_bias_program(3, 5, 7))
    assert execution.prototype(plain) == "void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out)"
    assert execution.prototype(biased) == (
        "void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out)"
    )
    assert [(p.name, p.shape, p.output) for p in biased] == [
        ("lhs", (3, 5), False), ("rhs", (5, 7), False), ("bias", (7,), False), ("out", (3, 7), True),
    ]  # fmt: skip


def test_the_harness_embeds_inputs_and_expected_outputs():
    text = probe.matmul_bias_program(2, 3, 4)
    params = execution.signature(text)
    inputs = execution.inputs_for(params, seed=9, index=0)
    assert [x.dtype for x in inputs] == [np.int8, np.int8, np.int32]
    assert all(np.array_equal(a, b) for a, b in zip(inputs, execution.inputs_for(params, 9, 0), strict=True))
    expected = reference.evaluate(reference.parse(text), inputs)
    source = execution.harness("p", params, inputs, expected)
    assert execution.prototype(params) + ";" in source
    before, timed = source.split("uint64_t start = cycle();")
    assert 'volatile("rdcycle %0" : "=r"(value) :: "memory")' in before
    assert timed.index("forward(lhs, rhs, bias, out);") < timed.index("fence rw, rw") < timed.index("cycle() - start")
    assert f"out_expected[8] __attribute__((aligned(64))) = {{\n  {int(expected[0].ravel()[0])}," in source
    assert "0x5a5a5a5a" in source  # outputs start as a sentinel, not zeros


def test_the_harness_embeds_a_storage_only_float_as_its_raw_words():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    values = np.array([35.5, -1.0], dtype=ml_dtypes.bfloat16)
    assert "= {\n  16910, 49024\n}" in execution._array("uint16_t", "out_expected", values)


def test_a_block_scaled_tile_program_is_drawn_inside_its_reference_domain():
    pytest.importorskip("ml_dtypes")
    from types import SimpleNamespace

    design = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini"
    manifest = SimpleNamespace(tile_mappings=("projection",), outlined_dispatches=True)
    (program,) = probe.draw(1, 5, kinds=("dispatch_tile",), unit="mx_gemmini", manifest=manifest, design=design)
    inputs = execution.program_inputs(program, execution.signature(program.text), "mx_gemmini", None, 5, 0)
    (expected,) = reference.evaluate(reference.parse(program.text), inputs)
    # Uniform bytes hold nonfinite codes and overflowing sums: the reference then returns infinities and NaNs.
    assert np.isfinite(expected.astype(np.float32)).all()
    assert program.exact_float


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
def test_float_programs_are_drawn_in_every_form_that_placement_hands_over(name):
    from types import SimpleNamespace

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined
    from merlin.contracts import load_design
    from merlin.oot.repository.forms import forms_of

    path = Path(__file__).resolve().parents[3] / "examples/designs" / name
    design, options = load_design(path / "spec"), dict(unit=name, design=path, max_dim=9, plain=True,
                                                       manifest=SimpleNamespace(outlined_dispatches=True))
    products, reads, ranks = set(), set(), set()
    for program in probe.draw(240, 5, kinds=("dispatch", "dispatch_batched", "dispatch_elementwise"), **options):
        dispatch, = outlined.dispatches(ir.parse(program.text))
        ranks.add((forms_of(program.text)[0]["form"], len(dispatch.call.result_types[0].get_shape())))
        if program.family != "dispatch_elementwise":
            product, = dispatch.projections()
            products.add((product.transposed, len(set(product.operands))))
        elif len(getattr(found := dispatch.elementwise(design), "operands", ())) == 2 and len(shape := tuple(found.shape)) > 1:
            forms = {None: "number", shape: "whole", shape[-1:]: "row", (*shape[:-1], 1): "column"}
            reads |= {(forms[None if index is None else tuple(dispatch.call.operand_types[index].get_shape())], slot)
                      for slot, index in enumerate(found.operands)}
    assert products == {(False, 1), (False, 2)} | ({(True, 1), (True, 2)} if name == "atlas" else set())
    assert ranks == {("dispatch", 2), ("dispatch_batched", 3), *(("dispatch_elementwise", rank) for rank in (1, 2, 3))}
    assert reads > {("whole", 0), *((form, 1) for form in ("whole", "row", "column", "number"))}
    first = [{program.name.rsplit("_", 1)[0] for program in probe.draw(4, seed, kinds=("dispatch_elementwise",), **options)}
             for seed in (1, 2)]
    assert first[0] != first[1]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"artifact": "forward.o", "abi": "merlin.c"}, ""),
        ({"artifact": "forward.s", "abi": "merlin.c"}, ""),
        ({"artifact": "forward.c", "abi": "merlin.c"}, "not an object or assembly file"),
        ({"artifact": "missing.o", "abi": "merlin.c"}, "missing, empty or outside"),
        ({"artifact": "../outside.o", "abi": "merlin.c"}, "missing, empty or outside"),
        ({"artifact": "forward.o"}, "artifact abi None"),
        ({}, ""),
    ],
)
def test_the_compile_record_may_name_an_artifact(tmp_path, record, message):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("forward.o", "forward.s", "forward.c"):
        (out / name).write_text("x")
    (tmp_path / "outside.o").write_text("x")
    from merlin.runtime.artifact import check_artifact

    detail = check_artifact(record, out)
    assert (message in detail) if message else detail == ""


def test_scaffolds_return_final_llvm_to_merlin(tmp_path):
    for flavor in ("xdsl", "cpp"):
        repo = tmp_path / flavor
        scaffold.create(repo, target="gemmini", flavor=flavor, levels=["tile", "isa"])
        driver = (repo / "tools/compile.py").read_text()
        assert '"merlin.c"' in driver
        assert "mlir-translate" not in driver and "llc" not in driver
    assert 'getattr(module, "emit", None)' in (tmp_path / "xdsl/tools/compile.py").read_text()


def test_the_probe_takes_its_seed_from_the_evaluation_and_lists_its_programs(tmp_path, monkeypatch):
    repo = make_compiler(tmp_path / "r")
    monkeypatch.setenv("MERLIN_EVAL_SEED", "17")
    report = probe.probe(repo, count=2)
    assert report.seed == 17 and report.passed
    again = probe.probe(repo, count=2, seed=17)
    assert report.programs == again.programs
    assert probe.probe(repo, count=2, seed=18).programs != report.programs  # an explicit seed wins
    for entry, program in zip(report.programs, probe.draw(2, 17), strict=True):
        assert entry == {"name": program.name, "family": "matmul", "shape": program.shape,
                         "sha256": hashlib.sha256(program.text.encode()).hexdigest()}  # fmt: skip


def test_families_choose_what_is_drawn(tmp_path, capsys):
    repo = make_compiler(tmp_path / "r")
    report = probe.probe(repo, count=3, seed=1, families=("matmul_bias",))
    assert {p["family"] for p in report.programs} == {"matmul_bias"}
    assert all(r.program.startswith("matmul_bias_") for r in report.results)
    assert cli.main(["probe", str(repo), "--count", "2", "--seed", "4", "--families", "matmul,matmul_bias",
                     "--verdict"]) == 0  # fmt: skip
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["seed"] == 4 and [p["family"] for p in verdict["programs"]] == ["matmul", "matmul_bias"]
    with raises(ValueError, contains="unknown program classes"):
        probe.probe(repo, count=1, seed=1, families=("attention",))


def test_engine_output_is_read_strictly():
    ok = "Gemmini extension configured\nmerlin-oot-run cycles=1234 mismatches=0\n"
    assert execution.read_result(ok, 0) == (True, 1234, "1234 cycles")
    bad = "merlin-oot-run first mismatch: out[3] = 1, expected 2\nmerlin-oot-run cycles=99 mismatches=5\n"
    assert execution.read_result(bad, 1) == (False, 99, "5 output elements wrong; first: out[3] = 1, expected 2")
    assert execution.read_result(ok, 1)[0] is False  # a correct line does not excuse a failing exit
    passed, cycles, detail = execution.read_result("*** FAILED *** (tohost = 1337)\n", 57, "spike")
    assert not passed and cycles is None and "no result" in detail
    passed, cycles, detail = execution.read_result("Gemmini extension configured\n", execution.STACK_OVERRUN_EXIT)
    assert not passed and cycles is None and "overran its 128 KiB stack" in detail


def _report(cycles, engine="spike", failed=()):
    results = [execution.Outcome(name, "matmul", {}, name not in failed, "", c, f"/runs/{name}.elf", "ab" * 32)
               for name, c in cycles.items()]  # fmt: skip
    return execution.RunReport(engine, 3, [{"name": n} for n in cycles], results, fidelity="functional")


def test_a_verdict_names_what_is_wrong_apart_from_what_is_slow():
    report = _report({"late": None, "wrong": 100}, engine="spike-timing", failed=("late", "wrong"))
    report.results[0].profile["timeout_s"] = 600
    report.results[0].detail = "execution interrupted"
    report.results[1].detail = "3 output elements wrong; timed out after 600s"
    verdict = execution.verdict(report, require_candidate_timing=True)
    assert verdict["metrics"]["incorrect"] == ["wrong"]
    assert verdict["metrics"]["timed_out"] == ["late"]
    assert verdict["summary"].startswith("0/2 programs correct")
    assert len(verdict["checks"]) == 3


def test_complete_timing_requires_every_candidate_and_baseline_measurement():
    candidate = _report({"same": 50, "valid": 100}, engine="spike-timing")
    baseline = _report({"same": 100, "valid": None}, engine="spike-timing")
    assert execution.verdict(candidate, baseline)["metrics"]["speedup"] == 2
    verdict = execution.verdict(candidate, baseline, require_full_timing=True)
    assert not verdict["passed"]
    assert verdict["metrics"]["speedup"] is None
    assert verdict["checks"][-1]["name"] == "complete-timing"
    assert verdict["summary"].startswith("2/2 programs correct")
    assert verdict["metrics"]["missing_timing"] == ["valid"]
    assert verdict["metrics"]["incorrect"] == []
    assert "valid" in verdict["checks"][-1]["detail"]
    recovered = execution.verdict(candidate, baseline, require_candidate_timing=True)
    assert recovered["passed"]
    assert recovered["metrics"]["speedup"] == 2
    candidate.results[1].cycles, candidate.results[1].detail = None, "correct; no cycle estimate: pending store"
    untimed = execution.verdict(candidate, baseline, require_full_timing=True)["checks"][-1]["detail"]
    assert untimed.endswith("valid; correct; no cycle estimate: pending store")
    assert recovered["metrics"]["candidate_timed_count"] == 2
    assert recovered["metrics"]["paired_timing_count"] == 1
    assert not execution.verdict(baseline, baseline, require_candidate_timing=True)["passed"]


def test_the_verdict_reports_cycles_and_artifacts():
    verdict = execution.verdict(_report({"a": 100, "b": 400}))
    assert verdict["passed"] and verdict["seed"] == 3
    assert verdict["metrics"] == {"cycles": 200.0, "cycles_by_program": {"a": 100, "b": 400}, "engine": "spike",
                                  "fidelity": "functional",
                                  "engine_build": {"pinned": False, "state": "unchecked"}}  # fmt: skip
    assert verdict["artifacts"][0] == {"path": "/runs/a.elf", "sha256": "ab" * 32, "run": "fpga-run-elf /runs/a.elf a"}
    assert "cycles" not in verdict["summary"]  # cycles reach the agent only at the performance feedback level
    failing = execution.verdict(_report({"a": 100, "b": 400}, failed=("b",)))
    assert not failing["passed"] and failing["metrics"]["cycles_by_program"] == {"a": 100}


def test_checked_programs_keep_only_their_records(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv(execution.KEEP_ENV, raising=False)
    monkeypatch.setenv(execution.CAP_ENV, str(10_000))

    def program(name, passed, elf_bytes=4000):
        d = tmp_path / name
        (d / "compile").mkdir(parents=True)
        (d / "compile" / "compile.json").write_text("{}")
        (d / "compile" / "forward.o").write_bytes(b"o" * 100)
        (d / f"{name}.elf").write_bytes(b"e" * elf_bytes)
        (d / "spike.log").write_text("merlin-oot-run cycles=1 mismatches=0")
        return execution.Outcome(name, "matmul", {}, passed, elf=str(d / f"{name}.elf"), sha256="ab" * 32)

    results = [program("ok", True), *(program(f"bad{i}", False) for i in range(4))]
    report = execution.RunReport("spike", 3, results=results)
    execution.prune(report, tmp_path)
    assert sorted(p.name for p in (tmp_path / "ok").rglob("*") if p.is_file()) == ["compile.json", "spike.log"]
    assert report.results[0].pruned
    assert (tmp_path / "bad0" / "bad0.elf").exists() and (tmp_path / "bad1" / "bad1.elf").exists()
    assert not (tmp_path / "bad3" / "bad3.elf").exists()  # over the cap: failing programs after the first two thin out
    assert execution.verdict(report)["artifacts"][0]["pruned"]
    monkeypatch.setenv("MERLIN_FINAL", "1")  # a final tier keeps its ELFs: they are the run's artifacts
    kept = execution.RunReport("spike", 3, results=[program("final", True)])
    execution.prune(kept, tmp_path)
    assert (tmp_path / "final" / "final.elf").exists() and not kept.results[0].pruned


def test_a_baseline_gates_on_both_and_reports_speedups():
    verdict = execution.verdict(_report({"a": 100, "b": 400}), _report({"a": 400, "b": 400}))
    assert verdict["passed"]
    assert verdict["metrics"]["speedup_by_program"] == {"a": 4.0, "b": 1.0}
    assert verdict["metrics"]["speedup"] == 2.0 and verdict["metrics"]["baseline_cycles"] == 400.0
    broken = execution.verdict(_report({"a": 100, "b": 400}), _report({"a": 400, "b": 400}, failed=("a",)))
    assert not broken["passed"] and "baseline failed" in broken["checks"][0]["detail"]


def test_the_verdict_states_each_programs_share_of_the_hardware_peak():
    from merlin.oot.grading.probe import matmul_program

    gemmini = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "spec"
    assert execution._peak_cycles(matmul_program(32, 48, 16), gemmini) == 32 * 48 * 16 / 256
    report = _report({"a": 400, "b": 400, "c": 400}, failed=("b",))
    report.fidelity = "cycle-approx"
    for result in report.results[:2]:
        result.peak_cycles = 100
    metrics = execution.verdict(report)["metrics"]
    assert metrics["peak_percent_by_program"] == {"a": 25.0}
    assert "peak_percent" not in metrics


def test_small_measured_peak_shares_remain_distinct_and_cannot_lose_to_a_timeout():
    report = _report({"first": 1_000_000, "second": 2_000_000})
    report.fidelity = "cycle-approx"
    first, second = report.results
    first.peak_cycles = second.peak_cycles = 4
    before = execution.verdict(report)["metrics"]
    assert before["peak_percent_by_program"] == {"first": 0.0004, "second": 0.0002}
    first.cycles //= 2
    after = execution.verdict(report)["metrics"]
    assert after["peak_percent"] / before["peak_percent"] == pytest.approx(2 ** 0.5)
    second.cycles = None
    incomplete = execution.verdict(report)["metrics"]
    assert incomplete["peak_percent_by_program"] == {"first": 0.0008}
    assert "peak_percent" not in incomplete
    assert incomplete["untimed"] == ["second"]


def test_elfs_go_to_the_run_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("MERLIN_LOOP_ROUND", "4")
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    assert execution.default_out("spike", 9) == tmp_path / "oot-run" / "round-004-spike-seed9"
    monkeypatch.setenv("MERLIN_FINAL", "1")
    assert execution.default_out("verilator", 9) == tmp_path / "oot-run" / "final-verilator-seed9"


def test_the_report_renders_the_final_evaluation():
    rec = {"created_at": "now", "run": {"name": "r"}}
    assert "Final evaluation" not in provenance.report_markdown(rec, [], {})
    rec["final"] = {
        "passed": True, "fraction": 1.0, "seed": 42, "commit": "c" * 40, "graders": {"probe-final": "d" * 64},
        "verdict": {"summary": "verilator: 2/2 programs correct", "metrics": {"cycles": 1234.5},
                    "artifacts": [{"path": "/r/a.elf", "sha256": "e" * 64, "run": "fpga-run-elf /r/a.elf a"}]},
    }  # fmt: skip
    text = provenance.report_markdown(rec, [], {})
    assert "## Final evaluation" in text and "| verdict | **pass** (100% of checks) |" in text
    assert "| seed | 42 |" in text and "probe-final `dddddddddddd`" in text and "1,234.5" in text
    assert "`fpga-run-elf /r/a.elf a`" in text


def test_the_baseline_comes_from_the_environment_only_when_the_tier_asks(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_BASELINE", raising=False)
    assert execution.baseline_repo(None, True) is None  # an unseeded run has no baseline
    monkeypatch.setenv("MERLIN_BASELINE", str(tmp_path / "seed"))
    assert execution.baseline_repo(None, False) is None
    assert execution.baseline_repo(None, True) == tmp_path / "seed"
    assert execution.baseline_repo(tmp_path / "given", True) == tmp_path / "given"


def test_engines_have_a_fidelity_and_a_batching_engine_gets_every_elf_at_once(tmp_path, monkeypatch):
    from merlin.oot import engines
    from merlin.oot.engines import base

    sims = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/sims"
    found = {n: engines.engine(n, "gemmini", sims=sims).fidelity for n in ("spike", "verilator")}
    assert found == {"spike": "functional", "verilator": "cycle-accurate"}
    seen = []

    class Remote(engines.Engine):
        driver, batch_default = "remote-test", 3

        def command(self, tools, elf, *, isa=None):
            return ["remote"]

        def execute(self, tools, jobs, timeout_s):
            seen.append([j.elf.name for j in jobs])
            for j in jobs:
                j.outcome.passed, j.outcome.cycles, j.outcome.profile = True, 7, {"busy": {"mesh": 3}}

    monkeypatch.setitem(base._DRIVERS, "remote-test", Remote)
    option = {"name": "remote-test", "driver": "remote-test", "binaries": {}}
    (tmp_path / "sims").mkdir()
    (tmp_path / "sims" / "fpga-sim.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "t",
                                                                 "fidelity": "fpga-sim", "options": [option]}))

    def build(repo, command, plan, program, index, seed, dest, **kwargs):
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        return outcome, engines.Job(Path(f"{program.name}.elf"), dest, "t", outcome)

    monkeypatch.setattr(execution, "_build", build)
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"compile_env": lambda self: {}})()
    report = execution.run(tmp_path, fidelity="fpga-sim", count=4, seed=5, out=tmp_path / "o", tools=tools,
                           sims=tmp_path / "sims")  # fmt: skip
    assert [len(group) for group in seen] == [3, 1] and report.passed
    verdict = execution.verdict(report)
    assert verdict["metrics"]["fidelity"] == "fpga-sim" and len(verdict["metrics"]["profile_by_program"]) == 4
    assert verdict["metrics"]["engine_choice"] == {"by": "fidelity", "preferred": "remote-test", "rank": 0,
                                                   "skipped": []}  # fmt: skip


def test_how_many_programs_run_at_once(monkeypatch):
    from merlin.common import cpu_pool

    monkeypatch.delenv(execution.JOBS_ENV, raising=False)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "16")  # the default is the whole allowance: the CPU pool is the limit
    assert [execution.jobs_for(n) for n in (0, 1, 3, 20)] == [1, 1, 3, 16]
    assert execution.jobs_for(20, 2) == 2 and execution.jobs_for(2, 16) == 2
    with cpu_pool.slot(2):  # inside a held slot, no more than its CPUs
        assert execution.jobs_for(20) == 2 and execution.jobs_for(20, 8) == 2
    monkeypatch.setenv(execution.JOBS_ENV, "1")
    assert execution.jobs_for(20) == 1


def test_a_local_engine_runs_programs_at_once_and_keeps_their_order(tmp_path, monkeypatch):
    import threading
    import time

    from merlin.oot import engines
    from merlin.oot.engines import base

    class Local(engines.Engine):
        driver = "local-test"

        def command(self, tools, elf, *, isa=None):
            return ["local"]

    monkeypatch.setitem(base._DRIVERS, "local-test", Local)
    option = {"name": "local-test", "driver": "local-test", "binaries": {}}
    (tmp_path / "sims").mkdir()
    (tmp_path / "sims" / "functional.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "t",
                                                                   "fidelity": "functional", "options": [option]}))
    running, peak, lock = [0], [0], threading.Lock()

    def one(repo, command, plan, program, index, seed, dest, **kwargs):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05 * (4 - index))  # the first program finishes last
        with lock:
            running[0] -= 1
        return execution.Outcome(program.name, program.family, program.shape, True, cycles=index)

    monkeypatch.setattr(execution, "_one", one)
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"compile_env": lambda self: {}})()
    report = execution.run(tmp_path, fidelity="functional", count=4, seed=5, out=tmp_path / "o", tools=tools,
                           sims=tmp_path / "sims", jobs=4)  # fmt: skip
    assert [r.cycles for r in report.results] == [0, 1, 2, 3] and report.jobs == 4 and peak[0] > 1
    assert [r.program for r in report.results] == [p["name"] for p in report.programs]


def test_the_shared_harness_objects_are_compiled_once_and_linked_from_the_cache(tmp_path, monkeypatch):
    from merlin.runtime import toolchain

    bin_dir, tests = tmp_path / "bin", tmp_path / "riscv-tests"
    common = tests / "benchmarks" / "common"
    common.mkdir(parents=True)
    (tests / "env").mkdir()
    for name in ("crt.S", "syscalls.c", "test.ld"):
        (common / name).write_text(name)
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    gcc = bin_dir / toolchain.GCC  # records each command line and writes whatever -o names
    gcc.write_text(f'#!/bin/sh\necho "$@" >> {calls}\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2"; shift; done\n')
    gcc.chmod(0o755)
    monkeypatch.setattr(toolchain, "_RUNTIME", {})
    tools = toolchain.Tools(bin_dir, tests)
    assert tools.link([tmp_path / "harness.c"], tmp_path / "a.elf") == ""
    assert tools.link([tmp_path / "harness.c"], tmp_path / "b.elf") == ""
    lines = calls.read_text().splitlines()
    assert sum(" -c " in f" {line} " for line in lines) == 2  # crt.S and syscalls.c, once each
    links = [line for line in lines if " -c " not in f" {line} " and "-T" in line]
    assert len(links) == 2 and all("crt.o" in line and "crt.S" not in line for line in links)
    assert all(line.index("crt.o") < line.index("syscalls.o") < line.index("harness.c") for line in links)
    monkeypatch.setattr(toolchain, "_RUNTIME", {})  # a new process: the cache entry is found, nothing recompiled
    assert toolchain.Tools(bin_dir, tests).runtime()[0].name == "crt.o"
    assert sum(" -c " in f" {line} " for line in calls.read_text().splitlines()) == 2


def test_connected_program_preserves_both_results_through_saturation():
    text = probe.matmul_chain_program(3, 5, 7)
    module = reference.parse(text)
    module.verify()
    params = execution.signature(text)
    assert [p.shape for p in params if p.output] == [(3, 7), (3, 5)]
    a, b, weights = execution.inputs_for(params, 17, 0)
    first = a.astype(np.int32) @ b.astype(np.int32)
    assert first.min() < -128 and first.max() > 127
    second = np.clip(first, -128, 127) @ weights.astype(np.int32)
    raw, final = reference.evaluate(module, [a, b, weights])
    np.testing.assert_array_equal(raw, first)
    np.testing.assert_array_equal(final, second)


def test_gemmini_experiment_starts_with_generated_isa_and_grades_connected_programs(tmp_path):
    from merlin.agent.config import load_config
    from merlin.contracts.dialects.machine_check import check

    root = Path(__file__).resolve().parents[3]
    config = load_config(root / "tests/fixtures/agent/gemmini/compiler/run.yaml", run_dir=tmp_path)
    oot = config.oot
    assert oot is not None
    repo = tmp_path / "starter"
    scaffold.create(repo, target=oot.target, flavor=oot.flavor, levels=list(oot.levels),
                    design=config.inputs[oot.design_input])
    assert check(repo)["operations"] == 30
    assert "from .machine import Machine as GemminiIsa" in (repo / "dialect/isa/__init__.py").read_text()
    # This is the API the scaffold exposes to the sandboxed driver. Block Merlin even
    # if the developer happens to have an editable installation in the test environment.
    code = """import sys
from _repo import install
install()
sys.modules["merlin"] = None
from gemmini_mlir.dialect.isa import GemminiIsa
assert len(list(GemminiIsa.operations)) == 30
"""
    subprocess.run([sys.executable, "-c", code], cwd=repo / "tools", check=True)
    phase_tiers = [t for t in config.tiers if "--whole-phase" in t.argv]
    assert {t.final for t in phase_tiers} == {True, False}
    public = next(t for t in phase_tiers if t.name == "public-phase")
    assert (public.cwd / public.argv[public.argv.index("--bundle") + 1] / "bundle.json").is_file()
    for tier in config.tiers:
        if "run" in tier.argv or "probe" in tier.argv:
            families = tier.argv[tier.argv.index("--families") + 1].split(",")
            assert set(families) <= {*probe.PROGRAMS, *oot.accepts, "dispatch_region"}
            # A tier of product programs grades the connected case; the model's families are their own tiers.
            assert "matmul_chain" in families or not any(f.startswith("matmul") for f in families)


def test_manifest_driver_receives_candidates_for_the_actual_input(tmp_path, monkeypatch):
    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(spec))
    source = tmp_path / "program.mlir"
    source.write_text(probe.matmul_chain_program(2, 3, 4))
    receipt = tmp_path / "receipt.json"
    command = ("{python}", "-c", "import os, shutil, sys; shutil.copyfile(os.environ['MERLIN_DISPATCH_CANDIDATES'], sys.argv[1])", "{out}")
    assert not probe._run(command, tmp_path, {"input": str(source), "out": str(receipt)}, 15)
    data = json.loads(receipt.read_text())
    assert data["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(data["regions"]) >= 2 and data["device_execution"] == "unverified"


def test_workers_parse_while_another_thread_has_an_implicit_builder_open():
    # xDSL before 0.80 shares one insertion hook between threads: the workers' parses of linalg.fill's hidden
    # body then fail with "Could not build linalg op".
    from xdsl.builder import ImplicitBuilder
    from xdsl.dialects.test import TestOp
    from xdsl.ir import Block

    from merlin.compiler.frontend import ir

    fill = """func.func @forward(%value: i32, %out: tensor<4xi32>) -> tensor<4xi32> {
      %filled = linalg.fill ins(%value : i32) outs(%out : tensor<4xi32>) -> tensor<4xi32>
      func.return %filled : tensor<4xi32>
    }"""
    with ImplicitBuilder(block := Block()):
        modules = execution.ordered(ir.parse, [fill, fill], 2)
        mine = TestOp()
    for module in modules:
        module.verify()
    assert list(block.ops) == [mine]  # nothing from the workers, and this thread's op once


def test_the_costliest_programs_start_first_and_results_keep_their_order(monkeypatch):
    import threading

    from merlin.common import cache

    started, lock, gate = [], threading.Lock(), threading.Barrier(2)

    def work(item):
        with lock:
            started.append(item)
        if len(started) <= 2:
            gate.wait(5)  # both workers start before either takes another item
        return item * 10

    assert execution.ordered(work, [1, 5, 3, 4], 2, cost=lambda item: item) == [10, 50, 30, 40]
    assert sorted(started[:2]) == [4, 5] and sorted(started[2:]) == [1, 3]  # the two costliest first
    programs = [probe.Program(f"matmul_{i}_{m}x{k}x{n}", "", {"m": m, "k": k, "n": n})
                for i, (m, k, n) in enumerate([(4, 4, 4), (8, 8, 8), (2, 2, 2)])]  # fmt: skip
    assert execution.expected_costs(programs) == [64.0, 512.0, 8.0]  # no history: sizes
    for program, seconds in zip(programs[:2], (9.0, 1.0), strict=True):
        staging = cache.area("runs") / f".stage-{program.name}"
        staging.mkdir()
        (staging / "outcome.json").write_text(json.dumps({"seconds": seconds}))
        cache.publish("runs", cache.key(program.name, {"x": 1}), staging, move=True)
    assert execution.expected_costs(programs) == [64.0, 512.0, 8.0]  # history for only some: still sizes
    staging = cache.area("runs") / ".stage-last"
    staging.mkdir()
    (staging / "outcome.json").write_text(json.dumps({"seconds": 4.0}))
    cache.publish("runs", cache.key(programs[2].name, {"x": 1}), staging, move=True)
    assert execution.expected_costs(programs) == [9.0, 1.0, 4.0]  # history for all: the seconds they took


def test_forked_workers_run_at_once_and_only_their_results_come_back(monkeypatch):
    import multiprocessing

    monkeypatch.setattr(execution, "_can_fork", lambda: True)
    here, meet = [], multiprocessing.get_context("fork").Barrier(2)

    def work(item):
        here.append(item)
        meet.wait(20)  # passes only if two items run at once
        if item == 9:
            raise ValueError("nine")
        return item * 10, os.getpid()

    results = execution.ordered(work, [1, 5, 3, 4], 2, processes=True)
    assert [value for value, _ in results] == [10, 50, 30, 40] and here == []
    assert len({pid for _, pid in results} - {os.getpid()}) == 2
    with pytest.raises(ValueError, match="nine"):
        execution.ordered(work, [1, 9], 2, processes=True)


def test_a_run_compiles_in_a_cpu_slot_and_simulates_under_the_engine_cap(tmp_path, monkeypatch):
    import threading
    import time

    from merlin.common import cpu_pool
    from merlin.oot import engines
    from merlin.oot.engines import base

    running, peak, lock, seen = [0], [0], threading.Lock(), []

    class Local(engines.Engine):
        driver = "local-test"

        def command(self, tools, elf, *, isa=None):
            return ["local"]

        def execute(self, tools, jobs, timeout_s):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                seen.append(("sim", cpu_pool.held()))
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            for job in jobs:
                job.outcome.passed, job.outcome.cycles = True, 1

    def compile_and_link(repo, command, plan, program, index, seed, dest, **kwargs):
        holders = cpu_pool.status()["holders"]
        with lock:
            seen.append(("compile", cpu_pool.held(), {h["priority"] for h in holders if "compile" in h["label"]}))
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        return outcome, engines.Job(Path(f"{program.name}.elf"), dest, "t", outcome)

    monkeypatch.setitem(base._DRIVERS, "local-test", Local)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "8")
    monkeypatch.setenv(cpu_pool.PRIORITY_ENV, "check")
    option = {"name": "local-test", "driver": "local-test", "binaries": {}, "run": {"concurrency": 1, "cpus": 2}}
    (tmp_path / "sims").mkdir()
    (tmp_path / "sims" / "functional.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "t",
                                                                   "fidelity": "functional", "options": [option]}))
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"compile_env": lambda self: {}})()
    report = execution.run(tmp_path, fidelity="functional", count=4, seed=5, out=tmp_path / "o", tools=tools,
                           sims=tmp_path / "sims")  # fmt: skip
    assert report.passed and report.jobs == 4 and peak[0] == 1
    assert sorted(s for s in seen if s[0] == "sim") == [("sim", 2)] * 4
    assert all(s[1] == 1 and cpu_pool.CHECK in s[2] for s in seen if s[0] == "compile")
    assert cpu_pool.status()["held_cpus"] == 0


def test_a_run_inside_a_held_slot_draws_on_it_instead_of_waiting(tmp_path, monkeypatch):
    """One CPU, held around the whole run (a caller that does not pass priority=): inner slots must not wait."""
    import threading

    from merlin.common import cpu_pool
    from merlin.oot import engines
    from merlin.oot.engines import base

    class Local(engines.Engine):
        driver = "local-test"

        def command(self, tools, elf, *, isa=None):
            return ["local"]

        def execute(self, tools, jobs, timeout_s):
            for job in jobs:
                job.outcome.passed, job.outcome.cycles = True, cpu_pool.held()

    def compile_and_link(repo, command, plan, program, index, seed, dest, **kwargs):
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        return outcome, engines.Job(Path(f"{program.name}.elf"), dest, "t", outcome)

    monkeypatch.setitem(base._DRIVERS, "local-test", Local)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    option = {"name": "local-test", "driver": "local-test", "binaries": {}, "run": {"concurrency": 1}}
    (tmp_path / "sims").mkdir()
    (tmp_path / "sims" / "functional.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": "t",
                                                                   "fidelity": "functional", "options": [option]}))
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"compile_env": lambda self: {}})()
    reports = []

    def outer():
        with cpu_pool.slot(1, priority=cpu_pool.CHECK, label="whole run"):
            reports.append(execution.run(tmp_path, fidelity="functional", count=3, seed=5, out=tmp_path / "o",
                                         tools=tools, sims=tmp_path / "sims", jobs=4))  # fmt: skip

    thread = threading.Thread(target=outer, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the run waited for a slot its own caller holds"
    assert reports[0].passed and reports[0].jobs == 1 and [r.cycles for r in reports[0].results] == [1, 1, 1]


def test_rtl_confirms_the_same_binary_and_never_supplies_the_model_score(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    elf = tmp_path / "program.elf"
    elf.write_bytes(b"first")
    result = execution.Outcome("test", "matmul", {}, True, cycles=21, elf=str(elf),
                               sha256=hashlib.sha256(elf.read_bytes()).hexdigest())

    def fail(tools, jobs, timeout_s):
        job, = jobs
        assert job.elf == elf and job.outcome is not result
        job.outcome.detail = "wrong output"
        job.outcome.cycles = 13

    engine = SimpleNamespace(name="rtl", hold=lambda **kwargs: nullcontext(), execute=fail)
    choice = SimpleNamespace(engine=engine, engine_build={"sha256": "runner"})
    execution.confirm_runtime(result, choice, "target", None, 30)
    assert not result.passed and "wrong output" in result.detail
    assert result.cycles == 21 and result.profile["runtime_confirmation"]["cycles"] == 13
    report = execution.RunReport("model", 0, [], [result], fidelity="cycle-approx")
    assert not execution.verdict(report)["metrics"]["cycles_by_program"]
    elf.write_bytes(b"second")
    with pytest.raises(ValueError, match="ELF changed"):
        execution.confirm_runtime(result, choice, "target", None, 30)


def test_proof_follows_only_the_original_parameter_permutation(tmp_path):
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.normalize import normalize
    from merlin.oot.grading import panel

    source = """module {
      func.func @forward(%w: tensor<2x2xi8> {prov.arg_kind = "parameter", prov.arg_name = "weight"}) -> tensor<2x2xi8> {
        %empty = tensor.empty() : tensor<2x2xi8>
        %t = linalg.transpose ins(%w : tensor<2x2xi8>) outs(%empty : tensor<2x2xi8>) permutation = [1, 0]
        return %t : tensor<2x2xi8>
      }
    }"""
    captured = FrontendProgram.from_prepared_ir("forward", source)
    program = probe.Program("forward", source, {}, captured=captured)
    normalized = normalize(captured)
    assert normalized.layouts[0].permutation == (1, 0)
    (tmp_path / "input.interface.mlir").write_text(normalized.text)
    lowering = {"normalized": normalized.record(), "interface": {"sha256": normalized.sha256}}
    path = tmp_path / "input.lowering.json"
    path.write_text(json.dumps(lowering))
    proof = reference.parse(panel._proof_source(program, tmp_path))
    weight = np.arange(4, dtype=np.int8).reshape(2, 2)
    output, = reference.evaluate(proof, normalized.bind([weight]))
    np.testing.assert_array_equal(output, weight.T)
    # Same dimensions and dtype. Shape checks alone cannot catch this swap.
    lowering["normalized"]["weight_layouts"][0]["permutation"] = [0, 1]
    path.write_text(json.dumps(lowering))
    with pytest.raises(ValueError, match="do not match"):
        panel._proof_source(program, tmp_path)


@pytest.mark.parametrize("name", ["abi.py", "rv64_libc.c", "memref_copy.c", "bf16.c", "errno.c"])
def test_a_changed_harness_file_runs_every_program_again(tmp_path, monkeypatch, name):
    from types import SimpleNamespace

    monkeypatch.delenv(execution.FRESH_ENV, raising=False)
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv("MERLIN_FROZEN_EVALUATION", raising=False)
    monkeypatch.setattr(execution.HostProfile, "load", lambda _: execution.HostProfile())
    manifest = SimpleNamespace(compile=[], build=[], target="toy")
    report = execution.RunReport("local", 0)
    report.engine_build = {"pinned": True}

    def identity():
        return execution._identity(tmp_path, manifest, report, SimpleNamespace(), None, batch=1)

    before, sha256 = identity(), execution.cache.sha256
    assert before is not None and before == identity()
    monkeypatch.setattr(execution.cache, "sha256", lambda path: "changed" if Path(path).name == name else sha256(path))
    assert identity() != before
