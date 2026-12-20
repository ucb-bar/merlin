# Migrated from merlin-scheduling@06d11f6e6: merlin/tests/infra/test_static_schedule.py
"""Checked fixed-latency schedules and completion tokens on a small synthetic machine."""

from dataclasses import replace

import pytest
from xdsl.dialects.builtin import ModuleOp

from merlin.compiler.dialects import schedule, xdsl_context
from merlin.compiler.schedule.kernel_ir import timing
from merlin.compiler.schedule.kernel_ir.ir import EncodedAccess, Kernel, call, loop


def advance(op):
    return op.arg("slots").value if op.instr == "idle" else 1


def delay(slots):
    return (call("idle", slots=slots),)


def project(op):
    if op.instr == "idle":
        return timing.TimedEffects("idle", advance(op))
    addr = op.arg("addr").value
    access = EncodedAccess("reg", addr, 1, writes=op.instr == "write")
    return timing.TimedEffects(
        op.instr, 4, (timing.TimedAccess(access, 0, 4),), (timing.ResourceUse(f"port{addr % 2}", 0, 2),)
    )


MODEL = {"model_identity": "two-banks", "clock": "core"}
CHECK = dict(**MODEL, project=project, capacities={"port0": 1, "port1": 1})
OPTIONS = dict(**CHECK, issue_gap=advance)


def roundtrip(plan):
    module = xdsl_context.roundtrip(ModuleOp([plan]), schedule.get_dialect())
    return module.body.block.first_op


def test_backend_reorder_fills_an_issue_gap_without_changing_the_source():
    source = Kernel("k", (), (call("write", addr=0), call("read", addr=0), call("read", addr=1)))
    serial = timing.schedule_fixed_block(source, mode="serial", **OPTIONS)
    overlapped = timing.schedule_fixed_block(source, **OPTIONS)
    assert timing.verify_timing_plan(source, serial, **CHECK)[0] == (0, 4, 8)
    assert timing.verify_timing_plan(source, overlapped, **CHECK)[0] == (0, 4, 5)
    plan = roundtrip(timing.make_timing_plan(source, (0, 4, 1), overlaps=[(0, 2, "require")], drain=8, **MODEL))
    emitted = timing.materialize_timing_plan(source, plan, delay=delay, **OPTIONS)
    assert emitted.source_positions == (0, 3, 1)
    assert timing.verify_timed_emission(source, plan, emitted, **OPTIONS) == ((0, 1, 2, 4, 5), 8)
    assert tuple(emitted.kernel.body[i] for i in emitted.source_positions) == source.body
    with pytest.raises(ValueError, match="drain"):
        short = replace(emitted.kernel, body=emitted.kernel.body[:-1])
        timing.verify_timed_emission(source, plan, replace(emitted, kernel=short), **OPTIONS)
    with pytest.raises(ValueError, match="current kernel"):
        timing.verify_timing_plan(replace(source, name="other"), plan, **CHECK)


@pytest.mark.parametrize("first,second", [("write", "read"), ("read", "write"), ("write", "write")])
def test_conflicting_bytes_keep_source_order(first, second):
    source = Kernel("k", (), (call(first, addr=0), call(second, addr=0)))
    for starts in ((0, 3), (4, 0)):
        with pytest.raises(ValueError, match="memory dependence"):
            timing.verify_timing_plan(source, timing.make_timing_plan(source, starts, **MODEL), **CHECK)


def test_two_readers_compete_for_a_port_until_the_interval_ends():
    source = Kernel("k", (), (call("read", addr=0), call("read", addr=2)))
    plan = timing.schedule_fixed_block(source, **OPTIONS)
    assert timing.verify_timing_plan(source, plan, **CHECK) == ((0, 2), (4, 6))
    with pytest.raises(ValueError, match="over capacity"):
        timing.verify_timing_plan(source, timing.make_timing_plan(source, (0, 1), **MODEL), **CHECK)
    with pytest.raises(ValueError, match="unknown capacity"):
        timing.schedule_fixed_block(source, **{**OPTIONS, "capacities": {}})


@pytest.mark.parametrize("change", [
    {"clock": "other"}, {"model_identity": "other"}, {"drain": 4}, {"completions": (4, 4)},
    {"overlaps": [(0, 1, "forbid")]},
])
def test_annotations_are_checked_against_target_effects(change):
    source = Kernel("k", (), (call("read", addr=0), call("read", addr=1)))
    plan = timing.make_timing_plan(source, (0, 1), **{**MODEL, **change})
    with pytest.raises(ValueError):
        timing.verify_timing_plan(source, plan, **CHECK)


def test_async_launch_waits_inside_the_loop_and_never_uses_a_fixed_delay():
    launch = call("transfer", produces="ready")
    source = Kernel("copy", (), (loop("i", 3, launch),))
    plan = roundtrip(timing.make_completion_plan(source))
    result = timing.apply_completion_plan(source, plan, wait=lambda op: call("join", awaits=op.produces))
    assert result.body == (loop("i", 3, launch, call("join", awaits="ready")),)
    with pytest.raises(ValueError, match="completion token"):
        timing.apply_completion_plan(source, plan, wait=lambda op: call("idle", slots=10))
    with pytest.raises(ValueError, match="plain straight-line"):
        timing.schedule_fixed_block(Kernel("copy", (), (launch,)), **OPTIONS)
    plan.body.block.erase_op(plan.body.block.last_op)
    with pytest.raises(ValueError, match="completion wait"):
        timing.apply_completion_plan(source, plan, wait=lambda op: call("join", awaits=op.produces))


def test_reordered_delayed_read_still_observes_the_producer():
    source = Kernel("k", (), (call("write", addr=0), call("read", addr=0)))

    def delayed(op):
        effect = project(op)
        if op.instr == "idle":
            return effect
        access, = effect.accesses
        start = 3 if op.instr == "read" else 0
        return replace(effect, accesses=(replace(access, begin=start, end=start + 1),), resources=())

    options = {**OPTIONS, "project": delayed}
    plan = timing.make_timing_plan(source, (1, 0), drain=5, **MODEL)
    emission = timing.materialize_timing_plan(source, plan, delay=delay, **options)
    assert emission.source_positions == (1, 0)
    too_late = timing.make_timing_plan(source, (3, 0), drain=7, **MODEL)
    with pytest.raises(ValueError, match="memory dependence"):
        timing.materialize_timing_plan(source, too_late, delay=delay, **options)
