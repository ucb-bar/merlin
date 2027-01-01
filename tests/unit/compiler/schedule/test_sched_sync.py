"""Synchronisation: what the IR can say about it, and what each machine makes of the same kernel.

The point this file exists to pin is that ONE kernel gets DIFFERENT verdicts on different machines, with
no instruction changed. Where hardware tracks dependencies, a missing wait is not a defect and no
correctness check can refute a reordering. Where the compiler separates hazards, the identical omission
returns wrong data at full speed. A checker that asked one question would be wrong on half the corpus,
and wrong in the dangerous direction on the half it passed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.assertions import raises

from merlin.compiler.schedule.commands.verify import check_sync
from merlin.compiler.schedule.commands.ir import CommandSchedule, Stage, TensorArg, call, loop
from merlin.compiler.schedule.commands.ir import check_structure
from merlin.compiler.schedule.machine import Latency, Machine, Memory, Sync, Unit, Unknown
from merlin.compiler.schedule.commands.primitives import (
    Cursor,
    NotApplicable,
    PrimitiveError,
    multi_buffer,
    pipeline,
    place,
    proof_of,
)


ARG = (TensorArg("a", (8,), "i8", "read"),)
UNITS = (Unit(name="dma", kind="dma", queue="q"), Unit(name="mesh", kind="systolic", queue="q"))
COSTS = (
    #: A bulk transfer whose duration is data-dependent: a consumer polls for it.
    Latency(instr="ld", unit="dma", issue=1, result=33, completion="polled", source="test"),
    #: An instruction whose result is visible to the next one: nothing to wait for.
    Latency(instr="mm", unit="mesh", issue=1, result=None, completion="immediate", source="test"),
)


def _machine(hazards: str | None) -> Machine:
    unknowns = () if hazards else (Unknown("hazard_resolution", "not declared by this target"),)
    return Machine(
        target="t",
        hazard_resolution=hazards,
        units=UNITS,
        latencies=COSTS,
        delay_instruction="DELAY",
        unknowns=unknowns,
    )


def _placed() -> CommandSchedule:
    k = CommandSchedule("k", ARG, (call("ld"), call("mm")))
    k = place(k, Cursor(index=0), unit="dma", machine=_machine("explicit"))
    return place(k, Cursor(index=1), unit="mesh", machine=_machine("explicit"))


# -- what the IR can now say ---------------------------------------------------------------------


def test_a_synchronous_kernel_prints_and_digests_exactly_as_before():
    """The asynchrony decorates a call; it does not replace it.

    If adding these fields changed the text of a kernel that uses none of them, every recorded schedule
    digest in the repo would move and every measurement keyed on one would be invalidated.
    """
    plain = CommandSchedule("k", ARG, (call("mm", n=1),))
    assert plain.text() == "schedule k(a: i8[8] read)\n  mm(n=1)\n"


def test_the_text_form_carries_where_it_runs_and_what_it_waits_for():
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("mm", unit="mesh", awaits="t0")))
    assert "t0 = ld() on dma" in k.text()
    assert "mm() on mesh after t0" in k.text()
    assert check_structure(k) == []


@pytest.mark.parametrize(
    "body,expect",
    [
        ((call("mm", awaits="t9"),), "which no earlier call produces"),
        ((call("ld", produces="t0"), call("ld2", produces="t0")), "already a live token"),
    ],
)
def test_token_structure_is_checked_without_a_machine(body, expect):
    """Target-free: a token awaited before it is produced is wrong on any hardware."""
    problems = check_structure(CommandSchedule("k", ARG, body))
    assert any(expect in p for p in problems), problems


def test_whether_an_unawaited_token_is_a_defect_is_NOT_asked_here():
    """It depends on the hardware, so the target-free checker must not answer it.

    Answering it here would make the structural check wrong on one archetype -- and silently, since it
    would simply pass or fail everything of that shape.
    """
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("mm", unit="mesh")))
    assert check_structure(k) == [], "the target-free check took a position that belongs to the machine"


# -- the archetype split -------------------------------------------------------------------------


def test_the_same_kernel_gets_opposite_verdicts_on_the_two_archetypes():
    """THE test. One kernel, no instruction changed, two machines, two answers."""
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("mm", unit="mesh")))

    interlocked = check_sync(k, _machine("interlocked"))
    assert interlocked.ok, "hardware that tracks dependencies does not need the compiler's wait"
    assert "cannot refute a reordering" in interlocked.reason

    explicit = check_sync(k, _machine("explicit"))
    assert not explicit.ok, "a machine where the compiler separates hazards accepted a missing wait"
    assert any("nothing awaits" in p for p in explicit.problems)
    assert any("wrong answer at full speed" in p for p in explicit.problems)


def test_a_machine_with_no_hazard_model_answers_neither():
    """Undecidable is a third state, and its empty problem list does NOT mean nothing is wrong.

    Reading `problems == []` as clean is exactly the mistake: `decidable` is the field that says whether
    the question was asked at all.
    """
    report = check_sync(CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"),)), _machine(None))
    assert not report.decidable and not report.ok
    assert report.problems == ()
    assert "cannot be answered" in report.reason
    assert "accept every illegal schedule" in report.reason


def test_a_call_placed_on_a_unit_the_machine_lacks_is_wrong_on_both_archetypes():
    k = CommandSchedule("k", ARG, (call("ld", unit="nonexistent"),))
    for hazards in ("interlocked", "explicit"):
        report = check_sync(k, _machine(hazards))
        assert any("does not have" in p for p in report.problems), hazards


def test_the_checker_reports_how_much_it_looked_at():
    """A report with no problems over zero calls is not a clean kernel; it is an empty one."""
    report = check_sync(CommandSchedule("k", ARG, (loop("i", 4, call("mm", unit="mesh")),)), _machine("explicit"))
    assert report.checked == 1, "calls inside loops were not examined"
    assert check_sync(CommandSchedule("k", ARG, ()), _machine("explicit")).checked == 0


# -- the primitives ------------------------------------------------------------------------------


@pytest.mark.parametrize("primitive", (place, pipeline), ids=lambda p: p.__name__)
def test_each_declares_its_obligation(primitive):
    assert proof_of(primitive) == "bounded_check"


def test_place_binds_a_call_to_a_unit_and_refuses_one_the_machine_lacks():
    machine = _machine("explicit")
    k = place(CommandSchedule("k", ARG, (call("ld"),)), Cursor(index=0), unit="dma", machine=machine)
    assert "on dma" in k.text()
    with raises(PrimitiveError, contains="no unit named"):
        place(k, Cursor(index=0), unit="nope", machine=machine)


def test_pipeline_records_the_dependence_on_both_ends_or_neither():
    """A producer with a token nothing awaits is the state the explicit-machine check rejects.

    Splitting this into two primitives would make that state reachable one call at a time, so the
    kernel between the two calls would be one the checker calls wrong.
    """
    machine = _machine("explicit")
    before = _placed()
    assert check_sync(before, machine).ok
    after = pipeline(before, Cursor(index=0), Cursor(index=1), token="t0", machine=machine)
    assert "t0 = ld() on dma" in after.text() and "after t0" in after.text()
    assert check_sync(after, machine).ok, "the edge this inserted is one the machine rejects"
    assert after.digest() != before.digest()


def test_pipeline_refuses_an_instruction_with_nothing_to_wait_for():
    """An instruction whose result is visible to the next one has no completion.

    Inventing a token for it would record a dependence the hardware never has -- a constraint on every
    later reordering, bought for nothing.
    """
    machine = _machine("explicit")
    k = _placed()
    # mm completes immediately; put it first so the ordering check is not what refuses.
    swapped = CommandSchedule("k", ARG, (k.body[1], k.body[0]))
    with raises(NotApplicable, contains="completes immediately"):
        pipeline(swapped, Cursor(index=0), Cursor(index=1), token="t0", machine=machine)


def test_pipeline_refuses_when_the_machine_declares_no_cost():
    """A token invented here would ASSERT the producer is asynchronous, which nothing derived."""
    machine = Machine(target="t", hazard_resolution="explicit", units=UNITS)
    with raises(NotApplicable, contains="declares no cost"):
        pipeline(_placed(), Cursor(index=0), Cursor(index=1), token="t0", machine=machine)


@pytest.mark.parametrize(
    "producer,consumer,expect",
    [
        (1, 0, "does not follow"),
        (0, 0, "does not follow"),
    ],
)
def test_pipeline_refuses_a_consumer_that_does_not_follow_its_producer(producer, consumer, expect):
    with raises(NotApplicable, contains=expect):
        pipeline(_placed(), Cursor(index=producer), Cursor(index=consumer), token="t", machine=_machine("explicit"))


def test_pipeline_refuses_to_reuse_a_live_token():
    machine = _machine("explicit")
    once = pipeline(_placed(), Cursor(index=0), Cursor(index=1), token="t0", machine=machine)
    with raises(PrimitiveError, contains="already produced"):
        pipeline(once, Cursor(index=0), Cursor(index=1), token="t0", machine=machine)


def test_an_unplaced_producer_has_nothing_to_overlap_with():
    k = CommandSchedule("k", ARG, (call("ld"), call("mm")))
    with raises(NotApplicable, contains="not placed on a unit"):
        pipeline(k, Cursor(index=0), Cursor(index=1), token="t0", machine=_machine("explicit"))


# -- distinct sync kinds --------------------------------------------------------------------------

SYNCS = (
    Sync(instr="drain", orders="completion", source="test"),
    Sync(instr="ready", orders="issue", source="test"),
    Sync(instr="fence_s", orders="visibility", scope="smem", source="test"),
    Sync(instr="barrier", orders="arrival", scope="warps", source="test"),
    Sync(instr="drain_to", orders="completion", depth=2, source="test"),
)


def _with_syncs(hazards: str) -> Machine:
    return Machine(
        target="t",
        hazard_resolution=hazards,
        units=UNITS,
        latencies=COSTS,
        delay_instruction="DELAY",
        syncs=SYNCS,
    )


def test_only_a_completion_wait_discharges_a_dependence():
    """The distinction one `fence` concept cannot express, and therefore cannot check."""
    assert [s.instr for s in SYNCS if s.discharges_dependence] == ["drain", "drain_to"]
    for instr in ("ready", "fence_s", "barrier"):
        declared = next(s for s in SYNCS if s.instr == instr)
        assert not declared.discharges_dependence, f"{instr} would be accepted as establishing a result"


@pytest.mark.parametrize("hazards", ("interlocked", "explicit"))
@pytest.mark.parametrize(
    "waiter,ok", [("drain", True), ("drain_to", True), ("ready", False), ("fence_s", False), ("barrier", False)]
)
def test_the_wrong_kind_of_wait_is_caught_on_both_archetypes(hazards, waiter, ok):
    """Wrong on BOTH, so it is checked before the archetype split.

    Hardware that tracks its own dependencies still cannot know that the compiler intended a
    backpressure poll to mean completion.
    """
    machine = _with_syncs(hazards)
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call(waiter, awaits="t0"), call("mm", unit="mesh")))
    report = check_sync(k, machine)
    wrong_kind = [p for p in report.problems if "not completion" in p]
    assert (not wrong_kind) == ok, f"{waiter} on {hazards}: {report.problems}"


def test_a_machine_declaring_no_sync_instructions_makes_no_claim():
    """An empty declaration is a statement about the DECLARATION, not about the hardware.

    Reporting every wait as suspect where a target has declared nothing would bury the real findings,
    and inventing a default fence would assert a primitive the target may not have.
    """
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("ready", awaits="t0")))
    assert not [p for p in check_sync(k, _machine("explicit")).problems if "not completion" in p]


def test_a_machine_declaring_no_sync_instructions_says_the_question_went_unasked():
    """ "No claim" has to be visible in the report, or it reads as a clean bill of health.

    When a machine declares no sync instructions in `Machine.syncs`, this class of check returns
    immediately. An empty problem list would then say "nothing wrong with the waits" when the truth
    is "nobody declared what a wait orders". The check is not wrong; its silence must stay
    distinguishable from a pass.
    """
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("ready", awaits="t0")))
    report = check_sync(k, _machine("explicit"))
    assert report.unchecked, "a whole class of check was skipped and the report did not say so"
    assert "Machine.syncs is empty" in report.unchecked[0]


def test_a_machine_that_declares_its_sync_instructions_has_nothing_unchecked():
    """The control: without it the test above would pass for a report that always cries unchecked."""
    k = CommandSchedule("k", ARG, (call("ld", unit="dma", produces="t0"), call("ready", awaits="t0")))
    assert check_sync(k, _with_syncs("explicit")).unchecked == ()



def test_a_partial_drain_declares_the_depth_it_drains_to():
    """A drain to depth n is not a full drain, and a model that could not say so would let one stand
    in for the other."""
    partial = next(s for s in SYNCS if s.instr == "drain_to")
    assert partial.depth == 2 and partial.discharges_dependence
    assert next(s for s in SYNCS if s.instr == "drain").depth is None


def test_the_sync_vocabulary_is_closed_and_the_discharging_set_is_one():
    """Widening `DISCHARGES_DEPENDENCE` is the single edit that would make the check above vacuous."""
    from merlin.compiler.schedule.machine import DISCHARGES_DEPENDENCE, SYNC_ORDERS

    assert set(DISCHARGES_DEPENDENCE) == {"completion"}
    assert set(SYNC_ORDERS) >= {"completion", "issue", "visibility", "arrival"}
    with pytest.raises(Exception):
        Sync(instr="x", orders="fence")


def test_out_of_order_wait_can_leave_the_next_ring_slot_busy_across_a_loop():
    wait = Sync("drain", "completion", scope="tag", producers=("fetch",), ring_slots=3)
    machine = replace(_machine("explicit"), syncs=(wait,))

    def check(count):
        body = (call("fetch", tag=7), loop("i", count, call("fetch", tag=1), call("drain", tag=1)),
                call("drain", tag=7))
        return check_sync(CommandSchedule("fetch_loop", ARG, body), machine)

    assert check(2).ok
    assert "ring slot 0" in check(3).problems[0]


def test_command_effect_wait_checks_channel_and_issuing_instruction():
    from merlin.compiler.schedule.commands.verify import _wrong_kind_of_wait

    wait = Sync("wait", "completion", scope="channel", source="command effects", producers=("load",))
    machine = Machine("device", "explicit", syncs=(wait,), unknowns=(Unknown("sync.completion", "unknown", "delay"),))
    issued = call("load", channel=2, produces="ready")
    assert not _wrong_kind_of_wait([issued, call("wait", channel=2, awaits=("ready",))], machine)[0]
    assert _wrong_kind_of_wait([issued, call("wait", channel=3, awaits=("ready",))], machine)[0]
    assert _wrong_kind_of_wait([issued, call("delay", channel=2, awaits=("ready",))], machine)[0]
    assert _wrong_kind_of_wait([issued, call("read", awaits=("ready",))], machine)[0]
    other = call("compute", channel=2, produces="ready")
    assert _wrong_kind_of_wait([other, call("wait", channel=2, awaits=("ready",))], machine)[0]


# -- a completion wait precedes every call that touches a transfer's rows ------------------------

LOADED = Stage("spad", 0, 8, writes=True)
READ = Stage("spad", 0, 8)
COPY0, COPY1 = Stage("spad", 0, 8, writes=True), Stage("spad", 8, 8, writes=True)


def _staged_machine(hazards: str = "explicit") -> Machine:
    return Machine(
        target="t",
        hazard_resolution=hazards,
        units=UNITS,
        memories=(Memory("spad", rows=64, row_bytes=16, banks=None),),
        latencies=COSTS,
        delay_instruction="DELAY",
        syncs=SYNCS,
    )


def _coverage(*body, hazards: str = "explicit"):
    return check_sync(CommandSchedule("k", ARG, body), _staged_machine(hazards))


def _read(stage: Stage) -> Stage:
    return replace(stage, writes=False)


def test_a_read_of_a_transfers_rows_before_its_wait_is_refused():
    """Every token is awaited, so the end-of-kernel check passes; the read still runs one call early.

    This is control (c) of the library report, with the rows each call touches declared.
    """
    report = _coverage(
        call("ld", unit="dma", produces="t0", stages=(LOADED,)),
        call("vload", unit="mesh", stages=(READ,)),
        call("mm", unit="mesh", awaits="t0"),
    )
    assert not report.ok
    assert [p for p in report.problems if p.startswith("vload: reads spad[0:8], which ld still writes")], report.problems
    assert all("'t0'" in p for p in report.problems)


@pytest.mark.parametrize(
    "body",
    [
        (call("drain", awaits="t0"), call("vload", unit="mesh", stages=(READ,))),
        (call("vload", unit="mesh", awaits="t0", stages=(READ,)),),
    ],
    ids=("separate_wait", "consumer_awaits"),
)
def test_the_same_read_after_a_completion_wait_is_accepted(body):
    report = _coverage(call("ld", unit="dma", produces="t0", stages=(LOADED,)), *body)
    assert report.ok, report.problems


@pytest.mark.parametrize("waiter", ("ready", "fence_s", "barrier"))
def test_only_a_completion_wait_covers_the_rows(waiter):
    """An issue, visibility or arrival wait is not a completion wait, so the read is still early."""
    report = _coverage(
        call("ld", unit="dma", produces="t0", stages=(LOADED,)),
        call(waiter, awaits="t0"),
        call("vload", unit="mesh", stages=(READ,)),
    )
    assert any(p.startswith("vload: reads spad[0:8]") for p in report.problems), report.problems


def test_overwriting_a_transfers_rows_before_its_wait_is_refused():
    """Two loads into the same rows: which one lands last is not ordered by issue."""
    report = _coverage(
        call("ld", unit="dma", produces="t0", stages=(LOADED,)),
        call("ld", unit="dma", produces="t1", stages=(LOADED,)),
        call("drain", awaits=("t0", "t1")),
    )
    assert [p for p in report.problems if p.startswith("ld: writes spad[0:8], which ld still writes")], report.problems


def test_writing_rows_an_outstanding_transfer_still_reads_is_refused():
    """A store out of the scratchpad reads its rows until it completes; refilling them first is WAR."""
    report = _coverage(
        call("st", unit="dma", produces="s0", stages=(READ,)),
        call("ld", unit="dma", produces="t1", stages=(LOADED,)),
        call("drain", awaits=("s0", "t1")),
    )
    assert [p for p in report.problems if p.startswith("ld: writes spad[0:8], which st still reads")], report.problems


def test_two_reads_of_one_rows_need_no_wait_between_them():
    report = _coverage(
        call("st", unit="dma", produces="s0", stages=(READ,)),
        call("vload", unit="mesh", stages=(READ,)),
        call("drain", awaits="s0"),
    )
    assert report.ok, report.problems


def test_a_double_buffered_schedule_reads_one_copy_while_the_other_lands():
    """The overlap double buffering exists for: a read of copy 0 while copy 1 is still outstanding."""
    report = _coverage(
        call("ld", unit="dma", produces="t0", stages=(COPY0,)),
        call("ld", unit="dma", produces="t1", stages=(COPY1,)),
        call("mm", unit="mesh", awaits="t0", stages=(_read(COPY0),)),
        call("mm", unit="mesh", awaits="t1", stages=(_read(COPY1),)),
    )
    assert report.ok, report.problems


def _unrolled_pipeline() -> tuple:
    """Three tiles through two copies: prologue, steady state and epilogue, each read after its wait."""
    return (
        call("ld", unit="dma", produces="t0", stages=(COPY0,)),
        call("ld", unit="dma", produces="t1", stages=(COPY1,)),
        call("mm", unit="mesh", awaits="t0", stages=(_read(COPY0),)),
        call("ld", unit="dma", produces="t2", stages=(COPY0,)),
        call("mm", unit="mesh", awaits="t1", stages=(_read(COPY1),)),
        call("mm", unit="mesh", awaits="t2", stages=(_read(COPY0),)),
    )


def test_an_unrolled_double_buffered_pipeline_is_accepted():
    report = _coverage(*_unrolled_pipeline())
    assert report.ok, report.problems


@pytest.mark.parametrize("index", (2, 4, 5))
def test_moving_any_one_of_its_waits_to_the_end_is_refused(index):
    """Each wait in the pipeline above is load-bearing: deferring any one of them reads early."""
    body = list(_unrolled_pipeline())
    token = body[index].awaits[0]
    body[index] = replace(body[index], awaits=())
    report = _coverage(*body, call("drain", awaits=token))
    assert any(f"before any completion wait for {token!r}" in p for p in report.problems), report.problems


def test_a_rotated_ring_awaited_every_iteration_is_accepted():
    """multi_buffer over the phase loop: each iteration fills a copy and reads it after its wait."""
    machine = _staged_machine()
    k = CommandSchedule("k", ARG, (loop(
        "ki", 2,
        call("ld", unit="dma", stages=(LOADED,), row=0),
        call("mm", unit="mesh", stages=(READ,), row=0),
    ),))
    k = pipeline(k, Cursor(("ki",), 0), Cursor(("ki",), 1), token="t0", machine=machine)
    for index in (0, 1):
        k = multi_buffer(k, Cursor(("ki",), index), memory="spad", depth=2, machine=machine,
                         rotate="row", over="ki", advance=8)
    assert "x2" in k.text() and "after t0" in k.text()
    report = check_sync(k, machine)
    assert report.ok, report.problems


def test_a_transfer_its_loop_leaves_outstanding_is_caught_on_the_next_iteration():
    """The first iteration is clean; the second reads rows the first one's load is still writing."""
    report = _coverage(
        loop(
            "i", 2,
            call("mm", unit="mesh", stages=(READ,)),
            call("ld", unit="dma", produces="t0", stages=(LOADED,)),
        ),
        call("drain", awaits="t0"),
    )
    assert any(p.startswith("mm: reads spad[0:8]") and "later iteration" in p for p in report.problems), report.problems
    once = _coverage(
        loop("i", 1, call("mm", unit="mesh", stages=(READ,)), call("ld", unit="dma", produces="t0", stages=(LOADED,))),
        call("drain", awaits="t0"),
    )
    assert once.ok, once.problems


def test_an_interlocked_machine_needs_no_wait_before_the_read():
    report = _coverage(
        call("ld", unit="dma", produces="t0", stages=(LOADED,)),
        call("vload", unit="mesh", stages=(READ,)),
        call("mm", unit="mesh", awaits="t0"),
        hazards="interlocked",
    )
    assert report.ok, report.problems


def test_a_transfer_with_no_footprint_says_its_coverage_went_unchecked():
    """Without a Stage nothing names the transfer's rows, so a clean report would be a silent pass."""
    report = _coverage(
        call("ld", unit="dma", produces="t0"),
        call("vload", unit="mesh"),
        call("mm", unit="mesh", awaits="t0"),
    )
    assert report.problems == ()
    assert any("no Stage footprint" in note for note in report.unchecked), report.unchecked


@pytest.mark.parametrize("hazards", ["interlocked", "explicit"])
@pytest.mark.parametrize("change, reason", [
    ("full", None),
    ("partial", "no qualified full completion"),
    ("wait_domain", "wait: tag is outside"),
    ("launch_domain", "load: tag is outside"),
    ("different_tag", "same qualified tag"),
    ("wrong_producer", "no qualified launch"),
    ("override_constant", "no qualified launch"),
])
def test_counted_and_scf_waits_require_the_same_launch_evidence(hazards, change, reason):
    from merlin.compiler.target.common.loops.scf_commands import materialize_scf_commands, verify_scf_completion

    wait = Sync("wait", "completion", depth=2 if change == "partial" else 0,
                scope=None if change == "wrong_producer" else "tag", producers=("load",),
                producer_requirements=(("load", "size % quantum == 0", ("size", "quantum")),),
                constants=(("quantum", 4),), scope_domains=(("load", 0, 2, 1), ("wait", 0, 3, 1)))
    machine = Machine("device", hazards, syncs=(wait,))
    tag = {"launch_domain": 3, "wait_domain": 4}.get(change, 1)
    operands = dict(size=7, quantum=1) if change == "override_constant" else dict(size=8)
    launch = call("other" if change == "wrong_producer" else "load", tag=tag, produces="e",
                  stages=(LOADED,), **operands)
    finish = call("wait", tag=2 if change == "different_tag" else tag, awaits="e")
    schedule = CommandSchedule("copy", ARG, (launch, finish, call("use", stages=(READ,))))
    module = materialize_scf_commands(schedule)
    problems = check_sync(schedule, machine).problems
    if reason is None:
        assert not problems
        assert verify_scf_completion(module, machine)["completion_binding"]["checked_launch_wait_pairs"]
    else:
        assert any(reason in problem for problem in problems)
        if hazards == "explicit":
            assert any("before any completion wait" in problem for problem in problems)
        with pytest.raises(ValueError, match=reason):
            verify_scf_completion(module, machine)


def test_ambiguous_completion_rules_are_refused():
    from merlin.compiler.schedule.machine import MachError

    wait = Sync("wait", "completion")
    with pytest.raises(MachError, match="duplicate sync"):
        Machine("unit", "explicit", syncs=(wait, wait))
    with pytest.raises(MachError, match="conflicting"):
        Machine("unit", "explicit", syncs=(wait,), unknowns=(Unknown("sync.completion", "unverified", "wait"),))
    with pytest.raises(MachError, match="selector domain"):
        replace(wait, scope_domains=(("wait", 0, 4, 0),))
