"""Products on units with numbered slots: the order follows from the design's cycle counts."""

import random
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.compiler.lower.checks import check_schedules
from merlin.compiler.target.common.contraction.slots import (
    SlotsRefused,
    cycles,
    plan,
    rotate_slots,
)
from merlin.compiler.target.common.loops.scf_commands import (
    print_schedules,
    read_schedules,
)
from merlin.compiler.target.systolic.dense import products
from merlin.contracts import load_design
from merlin.verification.schedule import ScheduleError

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
ATLAS = load_design(DESIGNS / "atlas" / "spec")


def printed(shape, design, mapping):
    return print_schedules({"p": plan(shape, design, mapping)})


@pytest.mark.parametrize("mapping, shape, expected", [
    pytest.param("mxu0_matmul", (64, 128, 32), 833, id="streaming-two-tile-rows"),
    ("mxu1_matmul", (32, 128, 32), 447), ("mxu0_matmul", (96, 32, 96), 1262),
])
def test_rotation_is_shorter_and_still_correct(mapping, shape, expected):
    before = printed(shape, ATLAS, mapping)
    after = rotate_slots(before, ATLAS)
    old, new = (check_schedules(None, text, ATLAS)["p"]["cycles"] for text in (before, after))
    assert new == expected < old and cycles(read_schedules(after)["p"], ATLAS) == new  # two separate clocks agree
    assert rotate_slots(after, ATLAS) == after
    fills = [call for call in read_schedules(after)["p"].body if call.instr == "weight_fill"]
    assert {dict(call.args)["weight_slot"].value for call in fills} == {0, 1}


@pytest.mark.parametrize("depth, expected", [(32, 238), (128, 454)])
def test_streaming_one_output_already_hides_the_fill(depth, expected):
    text = printed((32, depth, 32), ATLAS, "mxu0_matmul")
    assert rotate_slots(text, ATLAS) == text
    assert check_schedules(None, text, ATLAS)["p"]["cycles"] == expected


def test_streaming_fill_releases_the_first_row_but_not_a_shared_port():
    mapping = "mxu0_matmul"
    design = deepcopy(ATLAS)
    timing = design.software["timing"]["mappings"][mapping]
    shape = 32, 32, 32
    streaming = printed(shape, design, mapping)

    def duration(text):
        return check_schedules(None, text, design)["p"]["cycles"]

    shortest = duration(streaming)
    timing["serialize_weight_fill"] = True
    with pytest.raises(ScheduleError, match="still loading"):
        duration(streaming)
    assert duration(printed(shape, design, mapping)) == shortest + timing["rows"] - 1
    timing.update(serialize_weight_fill=False, read_ports=1)
    with pytest.raises(ScheduleError, match="only read port"):
        duration(streaming)
    assert duration(printed(shape, design, mapping)) == shortest + timing["rows"] - 1


def invented(rng):
    """Atlas with other slot, register and cycle counts."""
    software, isa = deepcopy(ATLAS.software), deepcopy(ATLAS.isa)
    count = rng.choice((4, 7, 64))
    isa["state"]["mreg"]["count"] = count
    # Preserve uniform bank depth even for a prime number of registers.
    for group in isa["stream"]["lockstep_reads"]:
        if group["file"] == "mreg":
            group["banks"] = min(count, group["banks"])
            software["programming"]["row_ports"]["banks"] = group["banks"]
    slots = rng.randint(1, 4)
    isa["state"]["mxu_weight_slot"]["count"] = slots
    isa["state"]["mxu_accumulator_slot"]["count"] = rng.randint(1, 3)
    for name, unit in software["timing"]["mappings"].items():
        software["mappings"][name]["weight_slots"] = slots
        unit["first_result_cycles"] = rng.randint(1, 90)
        unit["last_result_cycles"] = unit["first_result_cycles"] + unit["last_row_launch"]
        unit.update(weight_read_cycles=rng.randint(1, 120), tracker_depth=rng.randint(1, 4),
                    read_ports=rng.randint(1, 2), row_ii=1)
    software["timing"]["issue_period"] = rng.randint(1, 3)
    software["timing"]["transfers"] = {name: rng.randint(1, 80) for name in ("VLOAD", "VSTORE")}
    return replace(ATLAS, software=software, isa=isa)


@pytest.mark.parametrize("seed", range(12))
def test_the_pass_holds_on_machines_nobody_designed_it_for(seed):
    rng = random.Random(seed)
    design, mapping = invented(rng), rng.choice(("mxu0_matmul", "mxu1_matmul"))
    before = printed(tuple(32 * rng.randint(1, 3) for _ in range(3)), design, mapping)
    old, new = (check_schedules(None, text, design)["p"]["cycles"] for text in (before, rotate_slots(before, design)))
    assert new <= old


def test_a_unit_with_one_slot_has_nothing_to_rotate():
    gemmini = load_design(DESIGNS / "gemmini" / "spec")
    text = print_schedules({"p": products.plan((40, 40, 40), gemmini)})
    assert rotate_slots(text, gemmini) == text


@pytest.mark.parametrize("name, mapping, shape, reason", [
    ("gemmini", "matmul", (16, 16, 16), "timing.mappings.matmul is unknown"),
    ("mx_gemmini", "projection", (16, 16, 16), "weight_slots is unknown"),
    ("atlas", "mxu0_matmul", (32, 40, 32), "pad it first"),
    ("atlas", "mxu0_matmul", (32, 32 * 30_000, 32), "more than"),
])
def test_what_cannot_be_scheduled_is_refused_with_the_reason(name, mapping, shape, reason):
    with pytest.raises(SlotsRefused, match=reason):
        plan(shape, load_design(DESIGNS / name / "spec"), mapping)
