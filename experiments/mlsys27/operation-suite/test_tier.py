"""What the tier tells a compiler author."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tier  # noqa: E402

CASE = dict(name="case", golden=[1, 2, 3], expected=dict(kind="tensor"))
ON_CPU = "computed on the CPU: this case must run on the accelerator"


def rejection(function, *arguments):
    with pytest.raises(tier.Rejected) as caught:
        function(*arguments)
    return str(caught.value)


def host_work(monkeypatch, outcome, verdict, why="detail"):
    from merlin.targetgen import offload_census

    monkeypatch.setattr(offload_census, "program_row", lambda *_: dict(outcome=outcome))
    monkeypatch.setattr(offload_census, "_source_host_compute", lambda *_, **__: dict(verdict=verdict, why=why))
    return rejection(tier.check_host_work, CASE, {}, "", "unit0")


def test_declared_host_placement_is_named_as_a_failure(monkeypatch):
    message = host_work(monkeypatch, "host_only", "declared_host", "placed on the host; reported, not judged")
    assert message == f"{ON_CPU}, and declaring host placement does not pass it"


def test_every_other_host_work_failure_starts_with_what_is_wrong(monkeypatch):
    assert host_work(monkeypatch, "offloaded", "host_compute_in_accelerator_group").startswith("too much CPU work: ")
    assert host_work(monkeypatch, "offloaded", "unknown").startswith("CPU work not countable: ")
    assert host_work(monkeypatch, "silent", "clean").startswith("no accelerator work declared: ")


def test_a_wrong_result_says_where_and_not_what_was_expected():
    message = rejection(tier.compare, CASE, ["out"], {"out": [1, 7, 3]})
    assert message.startswith("wrong result: ")
    assert message.endswith("out: 1 of 3 elements differ, the first at flat index 1")
    assert (
        rejection(tier.compare, CASE, ["out"], {"out": [1]}) == "wrong result: out must have 3 elements, and it has 1"
    )


def test_a_result_in_another_type_does_not_pass():
    def message(stored, *results):
        expected = [dict(kind="tensor", dtype=name, shape=[3]) for name in results]
        case = dict(CASE, expected=dict(kind="tuple", items=expected) if len(results) > 1 else expected[0])
        cb = dict(tensors={f"out{i}": dict(dtype=name) for i, name in enumerate(stored)})
        return tier.check_declared_results(case, cb, list(cb["tensors"])) or "passes"

    assert message(["i64"], "int64") == message(["i8", "f32"], "int8", "float32") == "passes"
    assert rejection(message, ["i32"], "int64").endswith("out0 must be int64, and it is declared i32")
    assert rejection(message, ["i8", "i8"], "int8", "int32").endswith("out1 must be int32, and it is declared i8")


def test_a_result_in_another_shape_does_not_pass():
    def message(declared):
        case = dict(CASE, expected=dict(kind="tensor", dtype="int8", shape=[2, 3]))
        return (
            tier.check_declared_results(case, dict(tensors=dict(out=dict(dtype="i8") | declared)), ["out"]) or "passes"
        )

    assert message(dict(shape=[2, 3])) == message({}) == "passes"
    assert rejection(message, dict(shape=[3, 2])).endswith("out must be [2, 3], and it is declared [3, 2]")
    assert rejection(message, dict(shape=[6])).startswith("wrong result shape: ")


def test_the_sign_of_zero_is_part_of_a_float_result():
    negative = dict(CASE, golden=[-0.0, 0.0])
    tier.compare(negative, ["out"], {"out": [-0.0, 0.0]})
    assert "1 of 2 elements differ" in rejection(tier.compare, negative, ["out"], {"out": [0.0, 0.0]})
    tier.compare(dict(CASE, golden=[0, 0]), ["out"], {"out": [0, 0]})


def test_nan_equals_nan_and_nothing_else():
    case = dict(CASE, golden=[float("nan")])
    tier.compare(case, ["out"], {"out": [float("nan")]})
    assert rejection(tier.compare, case, ["out"], {"out": [0.0]})


def fail(failure):
    def grade_case(case, work):
        with tier.required("the compiler failed: it must succeed"):
            raise failure

    return grade_case


def test_declined_failed_timed_out_and_not_run(monkeypatch, tmp_path):
    from merlin.targetgen.package_runtime import BackendDeclined

    def detail(name, failure):
        monkeypatch.setattr(tier, "grade_case", fail(failure))
        return tier.run_one((CASE, str(tmp_path / name), float("inf")))

    assert detail("a", BackendDeclined("no rule")).startswith("declined: this case must run on the accelerator")
    assert detail("b", subprocess.TimeoutExpired("compile", 1)).startswith("timed out: ")
    assert detail("c", RuntimeError("boom")) == "the compiler failed: it must succeed. RuntimeError: boom"
    assert tier.run_one((CASE, str(tmp_path / "d"), 0)).startswith("not run: ")


def test_the_trace_command_keeps_the_declared_machine_and_drops_the_register_log(monkeypatch):
    from merlin.perf import executed_trace

    invocation = ["engine", "--extension", "-l", "--log-commits", "/a.elf"]
    monkeypatch.setattr(executed_trace, "trace_invocation", lambda target, elf: (invocation, {}))
    pinned = SimpleNamespace(execution_argv_template=lambda engine: ("--isa=x", "{elf}"))
    assert tier.traced_command(pinned, "/a.elf", "unit0")[0] == ["engine", "--extension", "-l", "--isa=x", "/a.elf"]
    assert tier.traced_command(object(), "/a.elf", "unit0")[0] == ["engine", "--extension", "-l", "/a.elf"]


def test_a_tensor_without_a_declared_source_is_the_compilers_failure(monkeypatch, tmp_path):
    from merlin.targetgen import capsule_lane_evidence

    def refuse(*_, **__):
        raise ValueError("materialized tensors lack source or temporary provenance")

    monkeypatch.setattr(tier, "grader", lambda *_: ("unit0", None, None, None, None))
    monkeypatch.setattr(tier, "lower", lambda *_: ({}, ""))
    monkeypatch.setattr(tier, "pointer_names", lambda *_: ([], []))
    monkeypatch.setattr(tier, "with_inputs", lambda *_: {})
    monkeypatch.setattr(capsule_lane_evidence, "oracle_source_scope", refuse)
    case = dict(CASE, compiler=("package", "calls"), inputs=[])
    assert rejection(tier.grade_case, case, tmp_path).startswith("wrong interface: every tensor in the command buffer")
