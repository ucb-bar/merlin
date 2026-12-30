"""Saturating sums as command schedules: on Gemmini, on units that do not exist, and with one number wrong."""

import random
from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from merlin.compiler.lower.device_commands import admit_form
from merlin.compiler.schedule.commands.ir import Const, Loop, Ptr, add, evaluate, instances
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.elementwise.sums import plan_sum
from merlin.compiler.lower.checks import check_schedules
from merlin.verification.schedule import ScheduleError
from tests.unit.compiler.target.test_windows import GEMMINI, UNITS

SHAPES = [(1, 3, 5, 7), (40, 16), (3, 257), (1,), (2, 1100)]


def execute(schedule, a, b, lanes=16):
    """What the commands store, when a load that sets a row wins every race with one that adds to it.

    A row of ``lanes`` columns continues ``lanes`` rows further on.
    """
    sums, out = {}, np.zeros(a.size, np.int64)
    for call, env in instances(schedule):
        values = {name: evaluate(v.offset if isinstance(v, Ptr) else v, env) for name, v in call.args}
        at, tiles = values.get("host"), range(0, values.get("cols", 0), lanes)
        for row, part in product(range(values.get("rows", 0)), tiles):
            held, columns = values["accumulator_row"] + row + part, min(lanes, values["cols"] - part)
            if call.instr == "sum_fill":
                sums[held] = np.full(columns, values["value"], np.int64)
                continue
            where = slice(at + row * values["stride"] + part, at + row * values["stride"] + part + columns)
            if call.instr == "sum_store":
                out[where] = np.clip(sums[held], 0 if schedule.sum_relu else -128, 127)
            else:
                source = {"lhs": a, "rhs": b}[dict(call.args)["host"].tensor].ravel()[where]
                sums[held] = source + sums[held] if values["accumulate"] else source.astype(np.int64)
    return out.reshape(a.shape)


def draw(shape):
    return np.random.default_rng(3).integers(-128, 128, (2, *shape))


@pytest.mark.parametrize("design", UNITS.values(), ids=UNITS)
@pytest.mark.parametrize("offset", [0, -128, 5])
def test_each_sum_is_computed_on_each_unit(design, offset):
    for shape in SHAPES:
        schedule, (a, b) = plan_sum(shape, design, offset=offset), draw(shape)
        text = print_schedules({"p": schedule})
        assert print_schedules(read_schedules(text)) == text
        assert check_schedules(text, text, design)["p"]["commands"] == sum(call.instr != "fence" for call, _ in instances(schedule))
        lanes = design.software["mappings"]["matmul"]["tile"][2]
        assert np.array_equal(execute(schedule, a, b, lanes), np.clip(a + b + offset, -128, 127))
    if design is GEMMINI:   # the others have its instructions, whose wide rows continue 16 rows further on
        admit_form(design, {"elementwise"})


def test_a_sum_moves_rows_as_wide_as_the_data_mover_allows():
    moves = [dict(call.args) for call, _ in instances(plan_sum((2, 1024), GEMMINI)) if call.instr != "fence"]
    assert {(call["rows"], call["cols"]) for call in moves} == {(Const(16), Const(64))} and len(moves) == 2 * 3


def test_transfer_choice_preserves_tail_and_offset_with_asymmetric_store():
    from merlin.compiler.target.systolic.dense.products import ScheduleRefused

    software = deepcopy(GEMMINI.software)
    for mover in software["transfers"].values():
        mover["load"]["max_row_bytes"] = 128
    design = replace(GEMMINI, software=software)
    shape = (3, 257)
    a, b = draw(shape)
    for tiles in (None, 1, 2, 4):
        schedule = plan_sum(shape, design, transfer_tiles=tiles, offset=-128)
        assert np.array_equal(execute(schedule, a, b, 16), np.clip(a + b - 128, -128, 127))
        check_schedules(print_schedules({"p": schedule}), print_schedules({"p": schedule}), design)
    for tiles in (True, 0, 5):
        with pytest.raises(ScheduleRefused, match="sum transfers"):
            plan_sum(shape, design, transfer_tiles=tiles)


def test_loads_that_finish_in_order_need_no_fence():
    software = deepcopy(GEMMINI.software)
    for mover in software["transfers"].values():
        mover.pop("unordered")
    ordered = replace(GEMMINI, software=software)
    text = print_schedules({"p": plan_sum((40, 16), ordered)})
    assert "fence" not in text
    check_schedules(None, text, ordered)
    with pytest.raises(ScheduleError, match="may still be running"):
        check_schedules(None, text, GEMMINI)


@pytest.mark.parametrize("order", ["interleave", "stage", "drain", "separate"])
@pytest.mark.parametrize("offset", [0, -3])
def test_sum_orders_preserve_each_part_and_exact_readout(order, offset):
    from merlin.compiler.target.systolic.dense.products import resolve

    unit = resolve(GEMMINI)
    m, _, n = unit.tile
    capacity = unit.sum_rows // m * m * n
    for tail in (0, n + 1):
        shape = (2 * capacity + tail,)
        a, b = draw(shape)
        schedule = plan_sum(shape, GEMMINI, offset=offset, transfer_tiles=1, relu=True, readout=order)
        text = print_schedules({"p": schedule})
        check_schedules(text, text, GEMMINI)
        assert np.array_equal(execute(schedule, a, b), np.clip(a + b + offset, 0, 127))
        commands = [call.instr for call, _ in instances(schedule)]
        parts = 2 + bool(tail)
        drains = parts - 1 if order in ("drain", "separate") else 0
        assert commands.count("fence") == parts + drains + (parts if order == "separate" else 0)
        first = commands.index("sum_store")
        assert (commands[first - 1] == "fence") == (order == "separate")
        assert commands[first + 1] == ("sum_load" if order == "interleave" else "sum_store")


def test_unknown_readout_order_refused():
    from merlin.compiler.target.systolic.dense.products import ScheduleRefused

    with pytest.raises(ScheduleRefused, match="readout"):
        plan_sum((4, 4), GEMMINI, readout="unspecified")


def test_placed_sum_accepts_a_compiler_policy_without_changing_its_contract():
    from merlin.compiler.interface.elementwise import sum_witness
    from merlin.compiler.target.systolic.dense.products import SumPolicy, plan_dispatches

    source = sum_witness(GEMMINI, "byte_sum", (3, 257), -3, relu=True)
    dispatches = [dict(index=0, function="region", unit=GEMMINI.name, mapping="byte_sum")]
    default = plan_dispatches(source, GEMMINI, dispatches)
    staged = plan_dispatches(source, GEMMINI, dispatches, sums=SumPolicy(transfer_tiles=1, readout="stage"))
    assert default != staged
    check_schedules(default, staged, GEMMINI)
    schedule, = read_schedules(staged).values()
    assert schedule.offset == -3 and schedule.sum_relu
    assert all(dict(call.args)["cols"].value <= 16 for call, _ in instances(schedule) if call.instr != "fence")


def change(body, at, rng):
    """``body`` with one number of one command changed, or one command dropped or repeated."""
    statement = body[at]
    if isinstance(statement, Loop):
        new = replace(statement, body=change(statement.body, rng.randrange(len(statement.body)), rng)) if rng.random() < .9 else (
            replace(statement, extent=max(1, statement.extent + rng.choice((-1, 1)))))
    elif not statement.args or rng.random() < .15:
        return (*body[:at], *[statement] * rng.choice((0, 2)), *body[at + 1:])
    else:
        which, by = rng.randrange(len(statement.args)), rng.choice((-16, -1, 1, 16))
        name, value = statement.args[which]
        value = replace(value, offset=add(value.offset, by)) if isinstance(value, Ptr) else add(value, by)
        new = replace(statement, args=(*statement.args[:which], (name, value), *statement.args[which + 1:]))
    return *body[:at], new, *body[at + 1:]


def test_an_accepted_change_still_computes_the_sum():
    """Change one number of one command, anywhere: the checker refuses it, or the result is the same."""
    rng, schedule, (a, b) = random.Random(7), plan_sum((3, 257), GEMMINI, offset=5), draw((3, 257))
    want, accepted = execute(schedule, a, b), 0

    for _ in range(400):
        other = replace(schedule, body=change(schedule.body, rng.randrange(len(schedule.body)), rng))
        try:
            check_schedules(None, print_schedules({"p": other}), GEMMINI)
        except (ScheduleError, ValueError):
            continue
        accepted += 1
        assert np.array_equal(execute(other, a, b), want)
    assert 0 < accepted < 100


def test_another_offset_is_another_sum():
    text, other = (print_schedules({"p": plan_sum((4, 4), GEMMINI, offset=offset)}) for offset in (1, 2))
    with pytest.raises(ScheduleError, match="changed which products"):
        check_schedules(text, other, GEMMINI)
    wrong = replace(plan_sum((4, 4), GEMMINI, offset=1), offset=2)
    with pytest.raises(ScheduleError, match="with 1, not 2"):
        check_schedules(None, print_schedules({"p": wrong}), GEMMINI)
    assert Const(1) in dict(wrong.body[0].args).values()
