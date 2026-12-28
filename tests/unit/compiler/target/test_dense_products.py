"""Whole-product schedules: the planner and the passes that edit its text."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.compiler.lower.checks import APART, check_schedules, issued
from merlin.compiler.lower.device_commands import admit
from merlin.compiler.schedule.commands.ir import Loop, add, instances
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.dense.passes import overlap_loads, reuse_array, reuse_operands, widen_loads
from merlin.compiler.target.systolic.dense.products import ScheduleRefused, adapter, plan, plan_function
from merlin.contracts import load_design
from merlin.verification.command_stream import check_matmul

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
GEMMINI = load_design(DESIGNS / "gemmini" / "spec")


def planned(*shape):
    return print_schedules({"p": plan(shape, GEMMINI)})


def counts(text):
    return Counter(call.instr for call, _ in instances(read_schedules(text)["p"]))


def order(text):
    return [call.instr for call, _ in instances(read_schedules(text)["p"])]


def test_each_pass_changes_only_the_commands_it_is_for():
    # 16 blocks of the left operand; one right operand that fits and every block reads.
    text = planned(784, 512, 128)
    before, text = counts(text), reuse_operands(text, GEMMINI)
    after = counts(text)
    assert after["weight_load"] == 512 // 16 * 128 // 16 < before["weight_load"]
    assert {**after, "weight_load": 0} == {**before, "weight_load": 0}

    before, text = after, reuse_array(text, GEMMINI)
    after = counts(text)
    assert after["preload"] + after["preload_resident"] == before["preload"] and after["preload_resident"] > 0
    assert after["lhs_load"] == before["lhs_load"] and after["store"] == before["store"]

    before, text = after, widen_loads(text, GEMMINI)
    after = counts(text)  # four 16-byte tiles fit one 64-byte row
    assert after["lhs_load"] * 4 == before["lhs_load"] and after["store"] == before["store"]

    text = planned(1, 256, 48)
    assert order(text).index("compute") > max(i for i, name in enumerate(order(text)) if name == "weight_load")
    early = overlap_loads(text, GEMMINI)  # 16 steps of three weight tiles, each loaded while the step before runs
    assert counts(early) == counts(text)
    assert [name for name in order(early) if name in ("weight_load", "compute")] == [
        *["weight_load"] * 6, *(["compute"] * 3 + ["weight_load"] * 3) * 14, *["compute"] * 6]


@pytest.mark.parametrize("shape", [(1, 1, 1), (17, 20, 16), (33, 46, 68), (1, 70, 47)])
def test_the_text_and_the_emitted_instructions_compute_the_same_product(shape):
    """The instructions chosen from the design, decoded from their register values, multiply the two operands."""
    text = planned(*shape)
    for rewrite in (reuse_operands, reuse_array, widen_loads, overlap_loads):
        text = rewrite(text, GEMMINI)
    assert check_schedules(planned(*shape), text, GEMMINI)["p"]["commands"] == sum(counts(text).values())

    schedule, (m, k, n) = read_schedules(text)["p"], shape
    check_matmul(GEMMINI, issued(schedule, GEMMINI), {"name": "lhs", "address": APART, "bytes": 1, "shape": [m, k]},
                 {"name": "rhs", "address": 2 * APART, "bytes": 1, "shape": [k, n]},
                 {"name": "output", "address": 3 * APART, "bytes": 4, "shape": [m, n]})


def test_loop_names_survive_printing():
    def names(body):
        return [name for s in body if isinstance(s, Loop) for name in (s.var, *names(s.body))]

    schedule = plan((17, 64, 64), GEMMINI)
    assert set(names(read_schedules(print_schedules({"p": schedule}))["p"].body)) == set(names(schedule.body))


def test_the_placed_product_preserves_typed_frontend_provenance():
    from xdsl.dialects.builtin import ArrayAttr, StringAttr

    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared
    from merlin.compiler.placement.outlined import dispatches
    from merlin.oot.grading.probe import matmul_program

    prepared = FrontendProgram.from_prepared_ir("forward", matmul_program(17, 20, 16))
    source = lower_prepared(prepared, [GEMMINI], {"schema": "merlin.plan"}, outlined=True)
    dispatch, = dispatches(ir.parse(source.text))
    product = dispatch.function.body.block.last_op.operands[0].owner
    initializer = product.outputs[0].owner
    initializer.attributes["prov.original_sites"] = ArrayAttr([StringAttr("_int_mm")])
    product.attributes["prov.int_mm_lhs_dtype"] = StringAttr("int8")

    schedule = plan_function(dispatch.function, GEMMINI, name="product", mapping=dispatch.mapping)
    assert [arg.shape for arg in schedule.args] == [(17, 20), (20, 16), (17, 16)]
    assert "prov.original_sites" in initializer.attributes
    product.attributes["library_call"] = StringAttr("another_product")
    with pytest.raises(ValueError, match="unknown operation attributes"):
        plan_function(dispatch.function, GEMMINI, name="product", mapping=dispatch.mapping)


def test_a_frozen_pipeline_reschedules_when_the_local_memory_is_smaller():
    from merlin.verification.schedule import ScheduleError

    software = deepcopy(GEMMINI.software)
    mapping = software["mappings"]["matmul"]
    scratchpad = software["memories"][mapping["operand_storage"]]
    scratchpad["bytes"] //= 2
    smaller = replace(GEMMINI, software=software)
    shape = (33, 46, 68)
    normal = planned(*shape)
    with pytest.raises(ScheduleError, match="scratchpad has no row"):
        check_schedules(None, normal, smaller)

    baseline = print_schedules({"p": plan(shape, smaller)})
    rewritten = baseline
    for rewrite in (reuse_operands, reuse_array, widen_loads, overlap_loads):
        rewritten = rewrite(rewritten, smaller)
    assert check_schedules(baseline, rewritten, smaller)["p"]["commands"] > 0


@pytest.mark.parametrize("name, reason", [
    ("atlas", "mxu0_matmul keeps its partial sums in the unit"),
    ("mx_gemmini", "one accumulator row must hold one row of a tile"),
])
def test_a_design_whose_unit_cannot_be_addressed_is_refused_with_the_reason(name, reason):
    with pytest.raises(ScheduleRefused, match=reason):
        admit(load_design(DESIGNS / name / "spec"))


def test_a_command_must_move_the_tile_its_coordinates_name():
    schedule = plan((17, 20, 16), GEMMINI)
    project = adapter(schedule.args).project
    call = next(call for call, _ in instances(schedule) if call.instr == "lhs_load")
    project(call)
    host = dict(call.args)["host"]
    moved = replace(call, args=tuple((name, replace(host, offset=add(host.offset, 1)) if name == "host" else v)
                                     for name, v in call.args))
    with pytest.raises(ValueError, match="moves another tile"):
        project(moved)


def test_a_checker_does_not_take_the_meaning_of_a_shared_command_from_its_caller():
    from merlin.compiler.target.systolic.dense.verification import _project

    schedule = plan((17, 20, 16), GEMMINI)
    honest = adapter(schedule.args)
    assert _project(schedule, honest)

    def another_row(call):
        operation = honest.project(call)
        return replace(operation, dram_row=operation.dram_row + 16) if call.instr == "lhs_load" else operation

    with pytest.raises(ValueError, match="reads lhs_load as another operation"):
        _project(schedule, replace(honest, project=another_row))

    # An adapter that never looks at the address does not hide that a command moves another tile.
    def moved(call):
        return replace(call, args=tuple((name, replace(value, offset=add(value.offset, 1)) if name == "host" else value)
                                        for name, value in call.args))

    calls = [call for call, _ in instances(schedule)]
    first = next(i for i, call in enumerate(calls) if call.instr == "lhs_load")
    shifted = replace(schedule, body=(*calls[:first], moved(calls[first]), *calls[first + 1:]))
    blind = replace(honest, project=lambda call: honest.project(calls[first]) if call == moved(calls[first]) else honest.project(call))
    with pytest.raises(ValueError, match="moves another tile"):
        _project(shifted, blind)


def test_a_change_that_makes_the_program_too_large_is_left_out(monkeypatch):
    from merlin.compiler.target.systolic.dense import passes

    def refuse(program):
        raise ValueError("too large")

    monkeypatch.setattr(passes, "materialize_scf_commands", refuse)
    why, text = {}, planned(1, 256, 48)
    assert overlap_loads(text, GEMMINI, why) == text and [*why.values()] == [["too large"]]


def test_command_inspection_and_product_replay_accept_the_same_oot_ir(tmp_path, capsys):
    import argparse
    import json

    from merlin.compiler.schedule.cli import register

    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    source = tmp_path / "commands.mlir"
    source.write_text(planned(16, 64, 64))
    args = parser.parse_args(["commands", str(source), "--effects"])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["source_schedule_sha256"]
    source.write_text(print_schedules({"first": plan((16, 64, 64), GEMMINI), "second": plan((32, 32, 32), GEMMINI)}))
    with pytest.raises(SystemExit, match="select --dispatch"):
        args.func(args)
    args.dispatch = 1
    args.func(args)
    assert json.loads(capsys.readouterr().out)["source_schedule_sha256"]
    args.dispatch = 2
    with pytest.raises(SystemExit, match="dispatch must be"):
        args.func(args)


def test_command_operand_must_dominate_its_use():
    from xdsl.dialects import arith

    from merlin.compiler.target.common.loops.scf_commands import materialize_scf_commands, read_scf_commands

    module = materialize_scf_commands(plan((32, 64, 64), GEMMINI))
    multiply = next(op for op in module.walk() if isinstance(op, arith.MuliOp))
    block = multiply.parent_block()
    block.detach_op(multiply)
    block.insert_op_before(multiply, block.last_op)
    with pytest.raises(ValueError, match="arith.muli.*before its definition"):
        read_scf_commands(module)


def test_schedule_products_reports_coalescing_and_actual_reuse(tmp_path, capsys):
    import argparse
    import json

    from merlin.compiler.schedule.cli import register

    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    before, after = tmp_path / "before.mlir", tmp_path / "after.mlir"
    source = planned(784, 512, 128)
    before.write_text(source)
    after.write_text(widen_loads(reuse_operands(source, GEMMINI), GEMMINI))
    args = parser.parse_args(["products", str(after), "--before", str(before), "--design", str(DESIGNS / "gemmini/spec")])
    args.broker_evidence = {}
    args.func(args)
    evidence = json.loads(capsys.readouterr().out)
    assert evidence == args.broker_evidence
    routine = evidence["routines"]["p"]
    old, new = routine["before"]["tensor_payloads"], routine["tensor_payloads"]
    assert old["lhs"]["bytes"] == new["lhs"]["bytes"] == 784 * 512
    assert old["lhs"]["transfers"] > new["lhs"]["transfers"]
    assert old["rhs"]["bytes"] > new["rhs"]["bytes"] == 512 * 128
    assert old["output"] == new["output"]
    assert new["output"]["direction"] == "store" and new["output"]["bytes"] == 784 * 128 * 4


@pytest.mark.parametrize("depth", [17, 63, 64, 65, 95, 127, 129])
def test_wide_rows_cover_the_exact_last_column_without_padding(depth):
    from math import ceil

    from merlin.compiler.target.systolic.dense.products import resolve

    source = planned(30, depth, 13)
    wide = widen_loads(source, GEMMINI)
    report = check_schedules(source, wide, GEMMINI, profile=True)["p"]
    unit = resolve(GEMMINI)
    loads = ceil(30 / unit.tile[0]) * ceil(depth / (unit.wide * unit.tile[1]))
    assert report["tensor_payloads"]["lhs"] == {"direction": "load", "bytes": 30 * depth, "transfers": loads}
    assert report["before"]["tensor_payloads"]["lhs"]["bytes"] == 30 * depth
    assert report["before"]["tensor_payloads"]["rhs"] == report["tensor_payloads"]["rhs"]
