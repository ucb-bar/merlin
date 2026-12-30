"""The spike-timing engine without its binary: the timed window, the scope binding and the report."""

import hashlib
import json
import stat
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.oot import designs, engines
from merlin.oot.engines import Job, ToolsMissing, declarations
from merlin.oot.engines.drivers import annotated_spike as spike_timing
from merlin.oot.engines.drivers.annotated_spike import ScopeError, counter_window, scope_binding, summarize
from merlin.oot.grading.run import Outcome

SIMS = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/sims"


def _engine():
    return engines.build(declarations.option(SIMS, "spike-timing"))

# objdump -d --no-show-raw-insn of a harness's main (riscv64-unknown-elf-objdump, chipyard 1.14), shortened.
MAIN = """
t.elf:     file format elf64-littleriscv

Disassembly of section .text:

0000000080002000 <forward>:
    80002000:	csrr	a5,mcycle
    80002004:	ret

00000000800027ce <main>:
    800027ce:	addi	sp,sp,-64
    800027d0:	sd	ra,56(sp)
    800027e0:	csrr	s0,mcycle
    800027e4:	auipc	a2,0x0
    800027e8:	addi	a2,a2,1180 # 80002c80 <out>
    800027fc:	jal	80002000 <forward>
    80002800:	csrr	s6,mcycle
    80002804:	sub	s6,s6,s0
    80002808:	fence
    80002810:	csrr	a0,mcycle

0000000080002900 <exit>:
    80002900:	csrr	a1,mcycle
"""
# The same lines as plain objdump -d prints them, raw encodings included (a compressed one too).
RAW = """
00000000800027ce <main>:
    800027ce:	7139                	addi	sp,sp,-64
    800027e0:	b0002473          	csrr	s0,mcycle
    800027fc:	804ff0ef          	jal	80002000 <forward>
    80002800:	b0002b73          	csrr	s6,mcycle
"""


def test_the_window_is_the_mcycle_reads_around_the_call():
    window = counter_window(MAIN)
    assert (window["begin_pc"], window["end_pc"]) == (0x800027E0, 0x80002800)
    assert window["lines"] == ["800027e0:\tcsrr\ts0,mcycle", "800027fc:\tjal\t80002000 <forward>",
                               "80002800:\tcsrr\ts6,mcycle"]  # fmt: skip
    assert (counter_window(RAW)["begin_pc"], counter_window(RAW)["end_pc"]) == (0x800027E0, 0x80002800)


def test_the_window_also_takes_rdcycle_reads():
    # the harness reads the user counter; objdump prints csrrs rd,cycle,zero as rdcycle
    text = RAW.replace("b0002473          \tcsrr\ts0,mcycle", "c0002473          \trdcycle\ts0").replace(
        "b0002b73          \tcsrr\ts6,mcycle", "c0002b73          \tcsrr\ts6,cycle")
    assert "rdcycle" in text and ",cycle" in text
    assert (counter_window(text)["begin_pc"], counter_window(text)["end_pc"]) == (0x800027E0, 0x80002800)


@pytest.mark.parametrize(
    "text, message",
    [
        (MAIN.replace("<main>:", "<start>:"), "no function <main>"),
        (MAIN.replace("jal\t80002000 <forward>", "nop"), "calls <forward> 0 times"),
        (MAIN.replace("80002804:\tsub", "80002804:\tjal\t80002000 <forward>\n    80002806:\tsub"), "2 times"),
        (MAIN.replace("800027e0:\tcsrr\ts0,mcycle", "800027e0:\tcsrr\ts0,minstret"), "no cycle-counter read"),
    ],
)
def test_no_single_timed_window_is_refused(text, message):
    with raises(ScopeError, contains=message):
        counter_window(text)


def test_the_binding_names_its_evidence():
    window = counter_window(MAIN)
    binding, evidence = scope_binding(window, elf_sha256="e" * 64, scope_sha256="5" * 64)
    assert set(binding) == {"schema", "elf_sha256", "input_sha256", "scope_sha256", "begin_pc", "end_pc",
                            "occurrence", "evidence_sha256"}  # the observer refuses any other key  # fmt: skip
    assert binding["schema"] == "merlin.spike_scope_binding" and binding["occurrence"] == 0
    assert binding["input_sha256"] == binding["elf_sha256"] == "e" * 64  # the inputs are inside the ELF
    assert binding["begin_pc"] == 0x800027E0 and binding["end_pc"] == 0x80002800
    assert evidence["lines"] == window["lines"] and evidence["elf_sha256"] == "e" * 64
    assert binding["evidence_sha256"] == hashlib.sha256(spike_timing._canonical(evidence)).hexdigest()


def report(**changes) -> dict:
    """A merlin.annotated_spike_report report, cut down from a real run of a harness ELF."""
    base = {
        "schema": "merlin.annotated_spike_report", "profile": "phase1-public", "model_sha256": "9c" * 32,
        "timing_complete": True, "estimated_cycles": 4627, "engine_qualification": "not_established",
        "functional_status": "PASS", "instructions": 10000,
        "feature_observation": {"complete": True, "scope_instructions": 2412, "unresolved": [],
                                "primary_cpu_features": ["cpu.branch", "cpu.custom", "cpu.integer", "cpu.load"]},
        "feature_counts": {"cpu.branch": 338, "cpu.branch_taken": 257, "cpu.custom": 0, "cpu.integer": 1241,
                           "cpu.load": 512, "modeled.cache.l1d.hits": 570},
        "unresolved": [],
        "scoped_resource_activity": {"resources": [
            {"resource_id": 0, "name": "cpu.issue", "busy_unit_cycles": 2412},
            {"resource_id": 2, "name": "cpu.muldiv", "busy_unit_cycles": 2048},
            {"resource_id": 7, "name": "accelerator.controller.execute", "busy_unit_cycles": 0}]},
        "scope_binding": {"begin_pc": 2147493856, "end_pc": 2147493888, "occurrence": 0},
        "counter_windows": [{"begin_pc": 2147493856, "end_pc": 2147493888, "instructions": 2412,
                             "estimated_cycles": 4627}],
    }  # fmt: skip
    return base | changes


def test_a_complete_report_gives_the_window_estimate_and_its_profile(tmp_path):
    profile = summarize(report(), tmp_path / "r.json")
    assert profile["estimated_cycles"] == 4627 and profile["timing_complete"]
    assert profile["engine_qualification"] == "not_established" and profile["instructions"] == 2412
    assert profile["busy_cycles"] == {"cpu.issue": 2412, "cpu.muldiv": 2048}  # zeros left out
    assert profile["instruction_classes"] == {"cpu.branch": 338, "cpu.integer": 1241, "cpu.load": 512}
    assert profile["report"] == str(tmp_path / "r.json") and "unresolved" not in profile


def test_an_incomplete_report_has_no_estimate_and_says_why():
    reasons = ["posted_target:fsm_instruction", "price:unknown.latency_cycles"]
    profile = summarize(report(timing_complete=False, estimated_cycles=None, unresolved=reasons))
    assert profile["estimated_cycles"] is None and not profile["timing_complete"]
    assert profile["unresolved"] == reasons
    # A complete-looking number in an incomplete report is not an estimate.
    assert summarize(report(timing_complete=False))["estimated_cycles"] is None
    with raises(ValueError, contains="annotated_spike_report"):
        summarize({"schema": "something.else"})


# ---- the engine, with stand-ins for spike and objdump --------------------------------------------


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


FAKE_SPIKE = """import json, sys
args = dict(a.split("=", 1) for a in sys.argv[1:-1] if a.startswith("--") and "=" in a)
print("merlin-oot-run cycles=2412 mismatches=0")
if "--timing-report" in args:
    report = json.loads(open(sys.argv[0] + ".report").read())
    report["argv"] = sys.argv[1:]
    open(args["--timing-report"], "w").write(json.dumps(report))
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    build, bin_ = tmp_path / "build", tmp_path / "bin"
    build.mkdir(), bin_.mkdir()
    spike = _script(build / "spike", FAKE_SPIKE)
    spike.with_name("spike.report").write_text(json.dumps(report()))
    for name in ("libtiming_provider.so", "libgemmini.so"):
        (build / name).write_bytes(b"\x7fELF")
    (build / "model.json").write_text(json.dumps({"cpu": {"isa": "rv64imafdc_zicntr"},
                                                  "domain": {"scope_sha256": "5" * 64}}))  # fmt: skip
    _script(bin_ / spike_timing.OBJDUMP, f"print({MAIN!r})\n")
    monkeypatch.setenv("MERLIN_EXT_SPIKE_TIMING", str(build))

    class Tools:
        bin = bin_

    return Tools(), build


def _job(tmp_path) -> Job:
    dest = tmp_path / "prog"
    dest.mkdir()
    (dest / "prog.elf").write_bytes(b"elf bytes")
    return Job(dest / "prog.elf", dest, "gemmini", Outcome("prog", "matmul", {}, False))


def test_the_engine_times_the_window_and_reports_the_estimate(fake, tmp_path):
    tools, build = fake
    engine = _engine()
    assert (engine.fidelity, engine.driver) == ("cycle-approx", "annotated-spike")
    job = _job(tmp_path)
    engine.run_one(tools, job, 30)
    outcome = job.outcome
    assert outcome.passed and outcome.cycles == 4627  # the estimate, not the guest's mcycle (2412)
    assert outcome.detail == "4627 cycles (cycle-approx)"
    assert outcome.profile["busy_cycles"]["cpu.muldiv"] == 2048
    binding = json.loads((job.dest / spike_timing.SCOPE).read_text())
    assert binding["elf_sha256"] == hashlib.sha256(b"elf bytes").hexdigest() and binding["begin_pc"] == 0x800027E0
    argv = json.loads((job.dest / spike_timing.REPORT).read_text())["argv"]
    assert argv[:2] == [f"--extlib={build / 'libgemmini.so'}", f"--extlib={build / 'libtiming_provider.so'}"]
    assert "--isa=rv64imafdc_zicntr" in argv and f"--timing-input-sha256={binding['elf_sha256']}" in argv
    assert "--extension=gemmini" in argv and "-m0x80000000:0x400000000" in argv  # from the declaration's run


def test_trace_can_reuse_archived_scope_without_overwriting_timing(fake, tmp_path):
    tools, _ = fake
    engine = _engine()
    job = _job(tmp_path)
    engine.run_one(tools, job, 30)
    receipt = job.dest / spike_timing.REPORT
    original = receipt.read_bytes()
    moved = job.elf.rename(tmp_path / "archived.elf")
    replay = tmp_path / "replay.json"
    command = engine.command(tools, moved, scope_path=job.dest / spike_timing.SCOPE, report_path=replay)
    subprocess.run(command, check=True, capture_output=True)
    assert receipt.read_bytes() == original
    assert f"--timing-scope-binding={job.dest / spike_timing.SCOPE}" in json.loads(replay.read_text())["argv"]


def test_untimeable_code_is_still_checked_but_has_no_cycles(fake, tmp_path):
    tools, build = fake
    reasons = ["posted_target:fsm_instruction", "price:unknown.latency_cycles"]
    (build / "spike.report").write_text(json.dumps(report(timing_complete=False, unresolved=reasons)))
    job = _job(tmp_path)
    _engine().run_one(tools, job, 30)
    assert job.outcome.passed and job.outcome.cycles is None
    assert (
        job.outcome.detail == "correct; no cycle estimate: posted_target:fsm_instruction (+1 more in spike-timing.json)"
    )


def test_binary_console_output_without_a_result_fails_only_the_case(fake, tmp_path):
    tools, build = fake
    _script(build / "spike", 'import sys\nsys.stdout.buffer.write(b"\\x00\\x01\\x80\\n")\nsys.exit(1)\n')
    job = _job(tmp_path)
    _engine().run_one(tools, job, 30)

    assert not job.outcome.passed and job.outcome.cycles is None
    assert "exit 1 with no result" in job.outcome.detail
    assert "\\x80" in (job.dest / "spike-timing.log").read_text()


@pytest.mark.parametrize("complete", [False, True])
def test_timeout_keeps_partial_output_and_preserves_observer_report(fake, tmp_path, monkeypatch, complete):
    tools, build = fake
    observer = report() if complete else {
        "schema": spike_timing.REPORT_SCHEMA, "timing_complete": False, "status": "running",
    }
    run = subprocess.run

    def expire(command, **kwargs):
        if Path(command[0]) != build / "spike":
            return run(command, **kwargs)
        path = next(Path(arg.split("=", 1)[1]) for arg in command if arg.startswith("--timing-report="))
        path.write_text(json.dumps(observer))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], b"partial stdout\n", b"partial stderr\n")

    monkeypatch.setattr(subprocess, "run", expire)
    job = _job(tmp_path)
    engine = _engine()
    engine.run_one(tools, job, 2)

    assert job.outcome.passed is None and job.outcome.cycles is None
    assert "not measured: spike-timing reached the 2s time limit" in job.outcome.detail
    assert job.outcome.profile["timing_complete"] is False and job.outcome.profile["report"] is None
    receipt = json.loads(Path(job.outcome.profile["timeout_receipt"]).read_text())
    assert (receipt["status"], receipt["timeout_s"]) == ("timed_out", 2)
    assert receipt["observer_report"] == (spike_timing.REPORT if complete else spike_timing.STARTUP_REPORT)
    assert json.loads((job.dest / receipt["observer_report"]).read_text()) == observer
    assert (job.dest / spike_timing.REPORT).is_file() is complete
    assert (job.dest / receipt["console"]).read_text() == "partial stdout\npartial stderr\n"
    assert (job.dest / receipt["scope_binding"]).is_file()

    monkeypatch.setattr(subprocess, "run", run)
    engine.run_one(tools, job, 2)
    assert job.outcome.passed and job.outcome.cycles == 4627
    assert "timeout_s" not in job.outcome.profile and "timeout_receipt" not in job.outcome.profile
    assert not (job.dest / spike_timing.TIMEOUT_RECEIPT).exists()


def test_an_elf_without_a_timed_window_never_starts_an_untimed_run(fake, tmp_path):
    tools, _ = fake
    _script(tools.bin / spike_timing.OBJDUMP, f"print({MAIN.replace('<forward>', '<other>')!r})\n")
    job = _job(tmp_path)
    _engine().run_one(tools, job, 30)
    assert not job.outcome.passed and job.outcome.cycles is None
    assert not (job.dest / "spike-timing.log").exists()
    assert "calls <forward> 0 times" in job.outcome.detail
    assert not (job.dest / spike_timing.REPORT).exists() and job.outcome.profile["report"] is None


def test_no_build_is_tools_missing(monkeypatch):
    monkeypatch.setattr(designs, "env", lambda name, design: None)
    with raises(ToolsMissing, contains="MERLIN_EXT_SPIKE_TIMING"):
        _engine().command(None, Path("forward.elf"))


@pytest.mark.parametrize(("reason", "category"), [
    ("typed masked-write source epoch intersects unsupported external shared-cache service before full fence",
     "write_epoch_shared_cache"),
    ("posted LOAD requires source-bound local packet mapping", "load_packet_mapping"),
])
def test_timing_refusal_exposes_a_category_without_an_estimate(reason, category):
    profile = summarize(report(timing_complete=False, unresolved=[reason, "secondary diagnostic"]))
    assert profile["timing_refusal"] == category
    assert profile["estimated_cycles"] is None
    assert "timing_refusal" not in summarize(report(timing_complete=False, unresolved=["other"]))
