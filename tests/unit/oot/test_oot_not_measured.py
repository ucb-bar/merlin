"""A simulator the clock stops leaves a program not measured: neither right nor wrong, and never a pass.

Every simulator here is a shell script, so the time limits are real.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oot_fixtures import make_compiler
from test_oot_qualify import BUNDLE
from tests.assertions import raises

from merlin.common.digest import sha256_file
from merlin.oot import designs, engines
from merlin.oot.engines import base
from merlin.oot.grading import command_rules, dispatch_trace, host_work, offload, phase, rtlchecks, versions
from merlin.oot.grading import run as execution
from merlin.oot.repository import scaffold

RIGHT = f"echo '{engines.MARKER} cycles=5 mismatches=0'"
WRONG = f"echo '{engines.MARKER} cycles=5 mismatches=2'; exit 1"
HANG = "exec sleep 60"
CYCLE_LIMIT = "echo 'out of cycles'; exit 124"
TRAP = "echo 'bad trap'; kill -TERM $$"  # not SEGV: a crash reporter can take longer than LIMIT_S
LIMIT_S = 2


def _repo(path, target):
    scaffold.create(path, target=target, flavor="xdsl", levels=["tile", "isa"])
    return path


@pytest.fixture(params=["gemmini", "toy"])
def shell(request, tmp_path, monkeypatch):
    """A compiler whose programs are shell scripts, and one simulator per fidelity that runs them.

    ``state[fidelity]`` lists each program's script in the drawn order.
    """
    target = request.param
    state = {"runs": [], "option": {}, "target": target}

    class Shell(engines.Engine):
        driver = "shell-test"

        def command(self, tools, elf, *, isa=None):
            if not elf.name.isdigit():  # a probe of the declaration, not a program
                return ["true"]
            state["runs"].append((self.fidelity, elf.name))
            return ["sh", "-c", state[self.fidelity][int(elf.name)]]

    def compile_and_link(repo, command, plan, program, index, seed, dest, **_):
        outcome = execution.Outcome(program.name, program.family, program.shape, False)
        if index in state.get("compile_timeouts", ()):
            outcome.detail = "compile: timed out after 2s"
            return outcome, None
        dest.mkdir(parents=True)
        outcome.elf, outcome.sha256 = str(dest / str(index)), f"elf-{index}"
        return outcome, engines.Job(dest / str(index), dest, target, outcome)

    def grade(count, **options):
        sims = tmp_path / "sims"
        sims.mkdir(exist_ok=True)
        for level in ("functional", "cycle-accurate"):
            option = {"name": f"shell-{level}", "driver": Shell.driver, "binaries": {}, "sources": [],
                      "run": state["option"]}  # fmt: skip
            (sims / f"{level}.json").write_text(json.dumps({"schema": "merlin.oot.sims", "target": target,
                                                            "fidelity": level, "options": [option]}))  # fmt: skip
        state["grades"] = state.get("grades", 0) + 1
        state["repo"], state["options"] = repo, dict(count=count, families=("matmul",), sims=sims, tools=tools)
        return execution.run(repo, fidelity="functional", seed=5, out=tmp_path / f"o{state['grades']}",
                             **{"timeout_s": LIMIT_S, **state["options"], **options})  # fmt: skip

    monkeypatch.setitem(base._DRIVERS, Shell.driver, Shell)
    monkeypatch.setattr(execution, "_compile_and_link", compile_and_link)
    monkeypatch.delenv(execution.FRESH_ENV, raising=False)
    repo, tools = _repo(tmp_path / "repo", target), SimpleNamespace(compile_env=dict, bin="")
    state["grade"] = grade
    return state


def test_only_the_clock_leaves_a_program_not_measured(shell):
    shell["functional"] = [RIGHT, WRONG, HANG, CYCLE_LIMIT, TRAP]
    report = shell["grade"](5)
    names = [r.program for r in report.results]
    assert [r.passed for r in report.results] == [True, False, None, False, False]
    verdict = execution.verdict(report)
    assert verdict["counts"] == {"passed": 1, "failed": 3, "not_measured": 1}
    assert verdict["not_measured"] == [names[2]] and names[2] not in verdict["metrics"]["incorrect"]
    assert f"1/5 programs correct on shell-functional (seed 5); 3 failed, 1 not measured ({names[2]})" in verdict["summary"]
    assert verdict["checks"][2]["passed"] is None and verdict["checks"][2]["detail"].startswith("not measured: ")
    saved = json.loads(json.dumps(report.to_dict()))
    assert (saved["counts"], saved["not_measured"], saved["passed"]) == (verdict["counts"], [names[2]], False)


def test_a_program_that_prints_bytes_that_are_no_text_fails_alone(shell):
    shell["functional"] = [RIGHT, r"printf '\321'; exit 57", RIGHT]
    assert [r.passed for r in shell["grade"](3).results] == [True, False, True]


def test_waiting_for_the_simulator_does_not_use_up_a_programs_time_limit(shell, monkeypatch):
    monkeypatch.setenv(execution.JOBS_ENV, "4")
    shell["option"] = {"concurrency": 1}
    shell["functional"] = [f"sleep {LIMIT_S * 0.4}; {RIGHT}"] * 4  # the last one waits longer than the limit
    assert [r.passed for r in shell["grade"](4).results] == [True] * 4


def test_a_run_with_an_unmeasured_program_does_not_pass(shell):
    shell["functional"] = [RIGHT, HANG]
    report = shell["grade"](2)
    assert report.passed is False and execution.verdict(report)["passed"] is False
    correct = execution.RunReport("e", 5, results=[execution.Outcome(r.program, r.family, r.shape, True, cycles=1)
                                                   for r in report.results])  # fmt: skip
    gated = execution.verdict(correct, report)  # the baseline is the one nobody measured
    assert gated["passed"] is False and gated["counts"] == {"passed": 1, "failed": 0, "not_measured": 1}
    assert "baseline not measured: " in gated["checks"][1]["detail"]


def test_only_a_measured_result_is_remembered(shell):
    shell["functional"] = [RIGHT, HANG]
    assert [r.passed for r in shell["grade"](2).results] == [True, None]
    shell["functional"] = [WRONG, RIGHT]
    again = shell["grade"](2).results
    assert [(r.passed, r.reused) for r in again] == [(True, True), (True, False)]


def test_another_simulator_judges_a_program_the_clock_stopped_but_not_a_slow_compile(shell):
    shell["functional"] = [RIGHT, HANG, TRAP, HANG, None]
    shell["cycle-accurate"] = [None, RIGHT, RIGHT, HANG, RIGHT]
    shell["compile_timeouts"] = [4]
    first = shell["grade"](5)
    shell["runs"].clear()
    report = execution.escalate(shell["repo"], first, fidelity="cycle-accurate", timeout_s=LIMIT_S, **shell["options"])
    assert sorted(shell["runs"]) == [("cycle-accurate", "1"), ("cycle-accurate", "2"), ("cycle-accurate", "3")]
    assert [r.passed for r in report.results] == [True, True, True, None, False]
    assert execution.verdict(report)["counts"] == {"passed": 3, "failed": 1, "not_measured": 1}


def test_versions_that_share_an_unmeasured_elf_are_both_not_measured(tmp_path, shell):
    shell["functional"] = [RIGHT, HANG]
    shell["grade"](1)
    options = {**shell["options"], "count": 2}
    copy = _repo(tmp_path / "copy", shell["target"])
    grading = versions.grade([str(shell["repo"]), str(copy)], fidelity="functional", seed=5, timeout_s=LIMIT_S,
                             out=tmp_path / "versions", **options)  # fmt: skip
    verdict = grading.verdict()
    assert not verdict["passed"] and [c["passed"] for c in verdict["checks"]] == [None, None]
    assert all(v["counts"] == {"passed": 1, "failed": 0, "not_measured": 1} for v in verdict["versions"].values())
    assert grading.comparison()["differences"] == {}


def test_waiting_for_a_place_under_the_cap_uses_none_of_the_time_limit(shell):
    """Six one-second programs, one at a time: the last waits longer than its own limit."""
    shell["functional"] = [f"sleep 1; {RIGHT}"] * 6
    shell["option"] = {"concurrency": 1, "batch": 3}
    report = shell["grade"](6, timeout_s=3)
    assert report.passed and report.jobs > 1


# ---- simulators read while they run -------------------------------------------------------------


@pytest.fixture
def toolchain(tmp_path):
    """``nm`` that knows ``forward``, a silent ``readelf``, a linker that writes a file, and ``spike`` as given."""
    folder = tmp_path / "bin"
    folder.mkdir()

    def script(name, body):
        path = folder / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return path

    script("riscv64-unknown-elf-nm", "echo '0000000080002000 T forward'")
    script("riscv64-unknown-elf-readelf", "")

    def link(sources, elf, **_):
        Path(elf).write_bytes(b"linked")

    return SimpleNamespace(bin=folder, script=script, compile_env=dict, link=link)


def _engine(spike):
    return SimpleNamespace(name="spike", driver="spike", fidelity="functional", env=lambda job: None,
                           hold=execution.cpu_pool.slot,
                           command=lambda tools, elf, *, isa=None: [str(spike), "--extension=x", str(elf)])  # fmt: skip


@pytest.mark.parametrize("body,passed,detail", [
    (HANG, None, "host work was not measured"), ("exit 0", False, "did not return"),
])  # fmt: skip
def test_the_host_work_limit_tells_a_stopped_count_from_a_program_that_ended(tmp_path, toolchain, body, passed, detail):
    elf = tmp_path / "p.elf"
    elf.write_bytes(b"linked")
    outcome = execution.Outcome("p", "whole_phase", {}, True, elf=str(elf))
    (captured,) = phase.prepare(phase.load_bundle(BUNDLE))
    phase._limit_host_work(outcome, captured, host_work.Limits(), _engine(toolchain.script("spike", body)), toolchain, 0.5, None)
    assert outcome.passed is passed and detail in outcome.detail


def test_a_program_that_ends_early_in_the_command_check_fails_alone(tmp_path, toolchain):
    outcome = execution.Outcome("p", "whole_phase", {}, True, elf=str(tmp_path / "p.elf"))
    rules = command_rules.declared("gemmini", designs.root() / "gemmini")
    phase._check_commands(outcome, rules, _engine(toolchain.script("spike", "exit 0")), toolchain, 5, None)
    assert outcome.passed is False and "did not return" in outcome.detail


@pytest.mark.parametrize("body,measured", [(HANG, False), ("exit 0", True)])
def test_a_command_replay_tells_the_clock_from_a_program_that_ended(tmp_path, toolchain, body, measured):
    elf = tmp_path / "p.elf"
    elf.write_bytes(b"linked")
    digest = sha256_file(elf)
    outcome = execution.Outcome("p", "phase", {}, True, elf=str(elf), sha256=digest)
    choice = SimpleNamespace(engine=_engine(toolchain.script("spike", body)), engine_build={"pinned": True})
    with raises(ValueError, contains="did not complete" if measured else "not measured") as caught:
        dispatch_trace.replay(outcome, {"elf_sha256": digest, "begin_pc": 1, "end_pc": 2},
                              [{"symbol": "forward", "inputs": [], "outputs": []}], toolchain, "gemmini", None,
                              timeout=0.5, choice=choice)  # fmt: skip
    assert isinstance(caught.value, engines.NotMeasured) is not measured


@pytest.fixture
def compiled(monkeypatch):
    def compile_case(invoke, command, repo, plan, program, source, out, *_):
        (out / "compile.json").write_text("{}")
        (out / "forward.o").touch()

    for module in (offload, rtlchecks):
        monkeypatch.setattr(module, "compile_case", compile_case)
        monkeypatch.setattr(module, "_grading_artifact", lambda compiled, *_: (compiled / "forward.o", None))
    monkeypatch.setattr("merlin.oot.grading.forbidden.check_binary", lambda *_, **__: "")


def test_offload_does_not_call_a_stopped_program_host_work(tmp_path, toolchain, compiled, monkeypatch):
    monkeypatch.setattr(execution, "select", lambda *_, **__: None)
    monkeypatch.setattr(dispatch_trace, "product_trace", lambda job, *_, **__: setattr(job.outcome, "passed", True))
    toolchain.script("spike", HANG)
    report = offload.offload(make_compiler(tmp_path / "r"), count=1, seed=3, out=tmp_path / "o", tools=toolchain,
                             timeout_s=0.5)  # fmt: skip
    verdict = offload.verdict(report)
    assert not verdict["passed"] and verdict["counts"] == {"passed": 0, "failed": 0, "not_measured": 1}
    assert "not measured: spike reached" in verdict["checks"][0]["detail"] and "1 not measured" in verdict["summary"]


@pytest.mark.parametrize("body,stopped", [(HANG, True), ("exit 0", False)])
def test_a_missing_trace_never_passes_the_rtl_gate(tmp_path, toolchain, compiled, body, stopped):
    toolchain.script("spike", body)
    report = rtlchecks.rtl_checks(make_compiler(tmp_path / "r"), count=1, seed=3, out=tmp_path / "o",
                                  tools=toolchain, timeout_s=0.5)  # fmt: skip
    (program,) = [r.program for r in report.results]
    verdict = rtlchecks.gated(rtlchecks.verdict(report), ("fence_before_return",))
    assert not verdict["passed"] and [c["passed"] for c in verdict["checks"]] == [None if stopped else False]
    assert verdict["not_measured"] == ([program] if stopped else [])
    assert (f"not measured: {program}" in verdict["summary"]) is stopped


def test_a_device_image_that_was_not_measured_is_not_a_pass(tmp_path):
    from merlin.oot.grading import image_panel

    panel = tmp_path / "panel"
    panel.touch()
    row = {"summary": "", "cycles": 1}
    verdict = image_panel.result_record(panel, panel, "0", {"a": row | {"passed": True}, "b": row | {"passed": None}},
                                        interlocked=True)
    assert not verdict["passed"] and verdict["counts"] == {"passed": 1, "failed": 0, "not_measured": 1}


def test_an_rv64_case_that_was_not_measured_is_not_a_pass(tmp_path, monkeypatch):
    from merlin.oot.grading import rv64_panel

    panel, engine = tmp_path / "panel", SimpleNamespace(name="timed")
    panel.write_text("module {}")
    design = SimpleNamespace(name="toy", sha256="0")
    chain = SimpleNamespace(manifest=SimpleNamespace(target="toy", compile=[]))
    record = {"design_sha256": "0", "cases": {name: {"engine": "timed"} for name in "ab"}}
    for name, value in {
            "load_design": design, "resolve": chain, "load_panel": (record, dict.fromkeys("ab", (panel, panel, "forward"))),
            "_engines": {"timed": SimpleNamespace(engine=engine, engine_build={})}, "forms_of": ["raw"],
            "load_bundle": SimpleNamespace(program=lambda _: SimpleNamespace(name="forward")),
            "load_program": SimpleNamespace(arguments=[], goldens=[])}.items():
        monkeypatch.setattr(rv64_panel, name, lambda *_, value=value, **__: value)
    monkeypatch.setattr(rv64_panel.outlined, "verify", lambda *_: None)
    monkeypatch.setattr(rv64_panel, "forbidden", SimpleNamespace(load=lambda *_: None, fail_outcome=lambda *_: None))
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls, *, repo: SimpleNamespace(compile_env=dict)))
    monkeypatch.setattr(execution, "_one", lambda *args, **_: execution.Outcome("forward", "", {}, [True, None][args[4]], cycles=1))
    verdict = rv64_panel.grade(tmp_path, panel, tmp_path, tmp_path / "out", design=tmp_path)
    assert not verdict["passed"] and verdict["counts"] == {"passed": 1, "failed": 0, "not_measured": 1}
