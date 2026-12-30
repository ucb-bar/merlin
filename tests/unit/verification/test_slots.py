"""The wait checker refuses a program that is one cycle too early anywhere, or computes something else."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.compiler.lower.checks import check_schedules
from merlin.compiler.schedule.commands.ir import Const
from merlin.compiler.target.common.contraction.slots import plan, rotate_slots
from merlin.compiler.target.common.loops.scf_commands import (
    print_schedules,
    read_schedules,
)
from merlin.contracts import load_design
from merlin.verification.schedule import ScheduleError

ATLAS = load_design(Path(__file__).resolve().parents[3] / "examples" / "designs" / "atlas" / "spec")
SCHEDULES = {unit: read_schedules(rotate_slots(print_schedules({"p": plan((64, 64, 32), ATLAS, unit)}), ATLAS))["p"]
             for unit in ("mxu0_matmul", "mxu1_matmul")}


def check(schedule):
    return check_schedules(None, print_schedules({"p": schedule}), ATLAS)["p"]


def changed(schedule, index, **fields):
    call = schedule.body[index]
    args = tuple((name, Const(fields[name]) if name in fields else value) for name, value in call.args)
    return replace(schedule, body=(*schedule.body[:index], replace(call, args=args), *schedule.body[index + 1:]))


def find(schedule, name, number=0):
    return [i for i, call in enumerate(schedule.body) if call.instr == name][number]


@pytest.mark.parametrize("unit", SCHEDULES)
def test_every_wait_is_needed_in_full_and_a_longer_one_is_harmless(unit):
    schedule = SCHEDULES[unit]
    waits = [i for i, call in enumerate(schedule.body) if call.instr == "wait" and call.args[0][1].value]
    assert waits
    for index in waits:
        length = schedule.body[index].args[0][1].value
        with pytest.raises(ScheduleError, match="issues at cycle"):
            check(changed(schedule, index, cycles=length - 1))
        assert check(changed(schedule, index, cycles=length + 5))["cycles"] == check(schedule)["cycles"] + 5


@pytest.mark.parametrize("name, number, fields, reason", [
    ("product", 1, {"weight_slot": 0}, "multiplies K tile 1 of lhs with K tile 0 of rhs|still loading"),
    ("product", 1, {"accumulate": 0}, "overwrites accumulator"),
    ("product", 0, {"accumulate": 1}, "holds another output"),
    ("product", 0, {"register": 9}, "holds no left tile"),
    ("product", 0, {"weight_slot": 2}, "weight slot 2 does not exist"),
    ("readout", 0, {"accumulator": 1}, "the first row of accumulator 1 is not there"),
    ("weight_fill", 0, {"register": 0}, "holds no weight tile"),
    ("wait", 0, {"cycles": -1}, "negative"),
])
def test_a_wrong_operand_is_refused(name, number, fields, reason):
    schedule = SCHEDULES["mxu1_matmul"]
    with pytest.raises(ScheduleError, match=reason):
        check(changed(schedule, find(schedule, name, number), **fields))


def test_k_steps_must_stay_in_order_because_each_one_rounds():
    # Swap the K tiles of both operands: the same terms, added in another order.
    schedule = plan((32, 64, 32), ATLAS, "mxu1_matmul")
    loads = [i for i, call in enumerate(schedule.body) if call.instr == "tile_load"]
    body = list(schedule.body)
    for first, second in (loads[0::2], loads[1::2]):
        a, b = body[first], body[second]
        body[first], body[second] = replace(a, args=(a.args[0], b.args[1])), replace(b, args=(b.args[0], a.args[1]))
    with pytest.raises(ScheduleError, match="adds K tile 1 where K tile 0 is next"):
        check(replace(schedule, body=tuple(body)))


def test_a_missing_store_or_final_wait_is_refused():
    schedule = SCHEDULES["mxu0_matmul"]
    with pytest.raises(ScheduleError, match="the last command still runs"):
        check(replace(schedule, body=schedule.body[:-1]))
    store = find(schedule, "tile_store", -1)
    with pytest.raises(ScheduleError, match="1 registers of the output are never stored"):
        check(replace(schedule, body=schedule.body[:store] + schedule.body[store + 1:]))


@pytest.mark.parametrize("unit", SCHEDULES)
def test_profile_measures_whole_register_payloads(unit):
    schedule = SCHEDULES[unit]
    text = print_schedules({"p": schedule})
    result = check_schedules(text, text, ATLAS, profile=True)["p"]
    assert result["before"]["tensor_payloads"] == result["tensor_payloads"]
    for tensor in schedule.args:
        transfer = result["tensor_payloads"][tensor.name]
        assert transfer["direction"] == ("load" if tensor.access == "read" else "store")
        assert transfer["bytes"] >= tensor.nbytes


def test_traversal_must_preserve_each_output_reduction():
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    names = tuple(SCHEDULES)
    x = bytes((0x38, 0x18, 0x18)) + bytes(1021)
    results = [evaluate_virtual_tile(ATLAS, name, x, x) for name in names]
    assert [int.from_bytes(y[:2], "little") for y in results] == [0x3f80, 0x3f81]
    versions = [print_schedules({"p": plan((32, 32, 32), ATLAS, name)}) for name in names]
    with pytest.raises(ScheduleError, match="numerical contract of an output tile"):
        check_schedules(*versions, ATLAS)

    def mixed(left, right):
        schedule = plan((64, 32, 32), ATLAS, names[0])
        index = 0
        body = []
        for call in schedule.body:
            if call.unit is not None:
                call = replace(call, unit=(left, right)[index])
            body.append(call)
            index += int(call.instr == "readout")
        return print_schedules({"p": replace(schedule, body=tuple(body))})

    forward, reverse = mixed(*names), mixed(*reversed(names))
    first, second = [check_schedules(None, s, ATLAS)["p"]["arithmetic"] for s in (forward, reverse)]
    assert first["contracts"] == second["contracts"]
    assert first["placement_sha256"] != second["placement_sha256"]
    with pytest.raises(ScheduleError, match="numerical contract"):
        check_schedules(forward, reverse, ATLAS)


@pytest.mark.parametrize("arg,dtype", [(0, "i8"), (1, "i8"), (2, "i16")])
def test_a_schedule_cannot_relabel_equal_sized_operands(arg, dtype):
    schedule = next(iter(SCHEDULES.values()))
    args = list(schedule.args)
    args[arg] = replace(args[arg], dtype=dtype)
    with pytest.raises(ScheduleError, match="requires fp8 operands and a bf16 result"):
        check(replace(schedule, args=tuple(args)))


@pytest.mark.parametrize("index,original,direction", [(0, 7, "write"), (1, 6, "read")])
def test_register_rename_checks_interleaved_bank(index, original, direction):
    from merlin.compiler.target.common.contraction.slots import SlotsRefused, cycles

    source = SCHEDULES[f"mxu{index}_matmul"]

    def rename(reg):
        result = source
        for i, call in enumerate(result.body):
            if dict(call.args).get("register") == Const(original):
                result = changed(result, i, register=reg)
        return result

    with pytest.raises(ScheduleError, match=f"bank 9 {direction} port"):
        check(rename(41))
    with pytest.raises(SlotsRefused, match="before cycle"):
        cycles(rename(41), ATLAS)
    assert check(rename(45)) == check(source)


def test_port_claims_depend_on_actual_bank_geometry():
    from copy import deepcopy

    design = deepcopy(ATLAS)
    ports = design.software["programming"]["row_ports"]
    ports["banks"] = 64
    with pytest.raises(ValueError, match="disagree"):
        design.validate()
    ports["banks"] = 32
    ports["result_write"] = -1
    with pytest.raises(ValueError, match="offset"):
        design.validate()
    del design.software["programming"]["row_ports"]
    with pytest.raises(ValueError, match="row port declaration"):
        check_schedules(None, print_schedules({"p": next(iter(SCHEDULES.values()))}), design)
