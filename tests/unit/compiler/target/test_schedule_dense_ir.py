# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_schedule_dense_ir.py
"""Schedule IR choices must alter real operands and retain independent checks."""

from dataclasses import replace

import pytest

from tests.assertions import raises
from test_compact_dense import ADAPTER, fixture, schedule
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, IntegerAttr, StringAttr, i64

from merlin.compiler.target.systolic.dense.plans import dense_schedule_text, make_dense_schedule_plan, parse_dense_schedule_plan
from merlin.compiler.schedule.commands.ir import Ptr, evaluate, instances
from merlin.compiler.dialects.schedule import BindOp, HandleType

SOURCE = "a" * 64


def proposal(p, r, s, **kwargs):
    return make_dense_schedule_plan(
        p,
        r,
        s,
        ADAPTER,
        source_identity=SOURCE,
        dtypes=("i8", "i8", "i32"),
        static_budget=80,
        block_tiles=(1, 1, 1),
        **kwargs,
    )


def decision(plan):
    return list(plan.body.block.first_op.body.block.ops)[1]


def calls(result):
    def value(v, env):
        # A declared external pointer evaluates to its buffer and byte offset.
        return (v.tensor, evaluate(v.offset, env)) if type(v) is Ptr else evaluate(v, env)

    return [(call.instr, tuple((k, value(v, env)) for k, v in call.args)) for call, env in instances(result.kernel)]


def test_text_roundtrip_and_edited_knobs_drive_actual_checked_emission():
    p, r, s = fixture()
    plan = parse_dense_schedule_plan(dense_schedule_text(proposal(p, r, s)))
    baseline = schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)
    op = decision(plan)
    # A compatible edit requires no opaque backend schedule reconstruction.
    op.attributes["outer_order"] = ArrayAttr([StringAttr("n"), StringAttr("m")])
    op.attributes["row_bases"] = DenseArrayBase.from_list(i64, [3, 4, 2])
    edited = schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)
    assert calls(baseline) != calls(edited)
    assert baseline.kernel.digest() != edited.kernel.digest()
    assert edited.choice.cost_unit == "explicit_schedule_ir"
    assert edited.realization["output_tiles"] == p.tiles[0] * p.tiles[2]
    assert edited.realization["machine_emission"] == "not_established"
    assert "schedule.block_contraction" in edited.realization["schedule_ir"]["text"]
    assert edited.realization["schedule_ir"]["source_identity"] == SOURCE
    first_load = next(args for name, args in calls(edited) if name == "lhs_load")
    assert dict(first_load)["dst"] == 3
    edited.revalidate()
    # The result owns checked emitted IR; later proposal edits are not consumed.
    op.attributes["row_bases"] = DenseArrayBase.from_list(i64, [500, 500, 500])
    edited.revalidate()
    with raises(ValueError, contains="escapes"):
        schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)


def test_selected_block_is_consumed_instead_of_researched():
    p, r, s = fixture()
    small = schedule(p, r, s, schedule_plan=proposal(p, r, s), source_identity=SOURCE)
    large_plan = make_dense_schedule_plan(
        p, r, s, ADAPTER, source_identity=SOURCE, dtypes=("i8", "i8", "i32"), static_budget=80, block_tiles=(2, 2, 2)
    )
    large = schedule(p, r, s, schedule_plan=large_plan, source_identity=SOURCE)
    assert (small.choice.block.m, small.choice.block.k, small.choice.block.n) == (1, 1, 1)
    assert (large.choice.block.m, large.choice.block.k, large.choice.block.n) == (2, 2, 2)
    assert large.realization["lhs_loads"] < small.realization["lhs_loads"]
    assert large.realization["rhs_loads"] < small.realization["rhs_loads"]
    assert small.kernel.digest() != large.kernel.digest()


@pytest.mark.parametrize("change", ["source", "effects", "capacity", "storage", "bias"])
def test_original_binding_cannot_be_overridden(change):
    p, r, s = fixture()
    plan = proposal(p, r, s)
    source = SOURCE
    adapter = ADAPTER
    if change == "source":
        source = "b" * 64
    elif change == "effects":
        adapter = replace(ADAPTER, numerical_policy_identity="different-rounding")
    elif change == "capacity":
        r = replace(r, operand_bytes=r.operand_bytes + 1)
    elif change == "storage":
        s = replace(s, lhs=replace(s.lhs, backing="different-allocation"))
    else:
        p = replace(p, bias=True)
    from merlin.compiler.target.systolic.dense.compact import schedule_compact_dense

    with raises(ValueError, contains="binding"):
        schedule_compact_dense(
            p,
            r,
            s,
            adapter,
            name="dense",
            dtypes=("i8", "i8", "i32"),
            static_budget=80,
            external_buffers_disjoint=True,
            schedule_plan=plan,
            source_identity=source,
        )


def test_forged_counts_and_unsupported_decisions_are_refused():
    p, r, s = fixture()
    plan = proposal(p, r, s)
    decision(plan).attributes["static_commands"] = IntegerAttr(0, i64)
    with raises(ValueError, contains="command count"):
        schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)
    plan = proposal(p, r, s)
    plan.body.block.first_op.body.block.add_op(
        BindOp.create(properties={"target": StringAttr("unsupported-extra-decision")}, result_types=[HandleType()])
    )
    with raises(ValueError, contains="bind then"):
        schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)


def test_source_entry_supplies_original_identity_and_preserves_source_custody(tmp_path):
    from test_dense_source import compile_source, source
    from test_selected_dense_contracts import inputs

    from merlin.compiler.ir.certificates import ir_digest

    model = inputs(tmp_path)
    selected, p, s, adapter = model
    module, op = source((p.m, p.k, p.n), selected.dense.dtypes)
    r, bound = selected.dense.bind(
        p,
        s,
        adapter,
        dtypes=selected.dense.dtypes,
        hardware=selected.hardware_identity,
        policy=selected.numerical_policy,
    )
    plan = make_dense_schedule_plan(
        p,
        r,
        s,
        bound,
        source_identity=ir_digest(module),
        dtypes=selected.dense.dtypes,
        static_budget=80,
        block_tiles=(1, 1, 1),
    )
    result = compile_source(model, module, op, schedule_plan=plan)
    assert result.compiled.realization["schedule_ir"]["source_identity"] == ir_digest(module)
    result.revalidate()
    module.attributes["changed"] = StringAttr("different-original-source")
    with raises(ValueError, contains="source"):
        result.revalidate()
    with raises(ValueError, contains="binding"):
        compile_source(model, module, op, schedule_plan=plan)


def test_prospective_export_is_separate_and_has_closed_dialect_dependencies(tmp_path):
    import os
    import subprocess
    import sys

    from merlin.compiler.target.common.export import export_shared_scheduling
    from merlin.compiler.target.common.library_sources import library_modules

    assert "merlin.compiler.target.systolic.dense.plans" in library_modules()
    exported = tmp_path / "export"
    manifest = export_shared_scheduling(exported)
    assert "merlin.compiler.target.systolic.dense.plans" in manifest["public_modules"]
    env = dict(os.environ, PYTHONPATH=str(exported))
    imports = """
import importlib
import json
from pathlib import Path

root = Path("export").resolve()
manifest = json.loads((root / "shared-library.json").read_text())
for name in manifest["public_modules"]:
    assert Path(importlib.import_module(name).__file__).resolve().is_relative_to(root), name
from merlin.compiler.dialects.schedule import get_dialect
assert sorted(op.name for op in get_dialect().operations) == manifest["scheduling_capabilities"]["operations"]
from merlin.compiler.target.systolic.dense.plans import parse_dense_schedule_plan
from merlin.compiler.schedule.commands.ir import CommandSchedule
from merlin.compiler.schedule.commands.parse import parse_command_schedule
from merlin.compiler.lower import command_c, encoded_loops
from merlin.compiler.target.common.library_sources import shared_library_sources

schedule = CommandSchedule("dispatch", (), ())
assert parse_command_schedule(schedule.text()) == schedule
assert callable(command_c.emit_c_function)
assert callable(encoded_loops.plan)
identities = shared_library_sources()
members = {item["module"]: item["sha256"] for item in manifest["members"]}
assert identities and identities == {key: members[key] for key in identities}
for name in identities:
    assert Path(importlib.import_module(name).__file__).resolve().is_relative_to(root), name
"""
    subprocess.run(
        [sys.executable, "-c", imports],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("loop_order", [("m", "n"), ("n", "m")])
def test_edited_plan_executes_original_arithmetic_with_tails(monkeypatch, loop_order):
    import test_compact_dense as existing

    ordinary_schedule = existing.schedule

    def use_plan(p, r, s, **kwargs):
        order = kwargs.pop("outer_order")
        plan = make_dense_schedule_plan(
            p,
            r,
            s,
            ADAPTER,
            source_identity=SOURCE,
            dtypes=("i8", "i8", "i32"),
            static_budget=80,
            block_tiles=(2, 1, 2),
            outer_order=order,
            row_bases=(s.lhs.base + 1, s.rhs.base + 1, s.accumulator.base + 1),
        )
        return ordinary_schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE, **kwargs)

    monkeypatch.setattr(existing, "schedule", use_plan)
    # Existing independent instruction interpreter compares every output with
    # numpy matmul and checks actual transfer bytes/counts, including tails.
    existing.test_tails_reuse_and_independent_execution(loop_order, True)


def test_plan_is_no_authority_for_corrupted_actual_effects():
    from merlin.compiler.target.systolic.dense.compact import schedule_compact_dense
    from merlin.compiler.schedule.commands.ir import Const

    p, r, s = fixture()
    plan = proposal(p, r, s)

    def corrupt(operation):
        call = ADAPTER.encode(operation)
        if call.instr == "lhs_load":
            return replace(call, args=tuple((k, Const(500) if k == "dst" else v) for k, v in call.args))
        return call

    adapter = replace(ADAPTER, encode=corrupt)
    with pytest.raises(ValueError):
        schedule_compact_dense(
            p,
            r,
            s,
            adapter,
            name="dense",
            dtypes=("i8", "i8", "i32"),
            static_budget=80,
            external_buffers_disjoint=True,
            schedule_plan=plan,
            source_identity=SOURCE,
        )


def test_two_orders_on_same_original_source_change_commands_and_preserve_mac_cover(tmp_path):
    from test_dense_source import compile_source, source
    from test_selected_dense_contracts import inputs

    from merlin.compiler.ir.certificates import ir_digest

    model = inputs(tmp_path)
    selected, p, s, adapter = model
    module, op = source((p.m, p.k, p.n), selected.dense.dtypes)
    r, bound = selected.dense.bind(
        p,
        s,
        adapter,
        dtypes=selected.dense.dtypes,
        hardware=selected.hardware_identity,
        policy=selected.numerical_policy,
    )
    results = []
    for order in (("m", "n"), ("n", "m")):
        plan = make_dense_schedule_plan(
            p,
            r,
            s,
            bound,
            source_identity=ir_digest(module),
            dtypes=selected.dense.dtypes,
            static_budget=80,
            block_tiles=(1, 1, 1),
            outer_order=order,
        )
        results.append(compile_source(model, module, op, schedule_plan=plan).compiled)
    assert results[0].kernel.digest() != results[1].kernel.digest()
    assert calls(results[0]) != calls(results[1])
    for result in results:
        # Identical complete source work, no reassociation of the K reduction.
        preload = None
        macs = 0
        for name, arguments in calls(result):
            args = dict(arguments)
            if name == "preload":
                preload = args
            elif name == "compute":
                macs += args["rows"] * args["depth"] * preload["cols"]
        assert macs == p.m * p.k * p.n
        assert result.realization["output_tiles"] == p.tiles[0] * p.tiles[2]
        result.revalidate()


@pytest.mark.parametrize("mutation, reason", [
    ("duplicate", "one executable completion"),
    ("missing", "missing or unsupported"),
    ("extra", "missing or unsupported"),
    ("binding", "unsupported annotations"),
])
def test_inspection_and_lowering_reject_the_same_invalid_proposals(mutation, reason):
    from xdsl.dialects.builtin import BoolAttr
    from merlin.compiler.dialects.schedule import PanelPipelineOp
    from merlin.compiler.target.systolic.dense.plans import check_dense_schedule_proposal

    p, r, s = fixture()
    plan = proposal(p, r, s)
    block = plan.body.block.first_op.body.block
    if mutation == "duplicate":
        for _ in range(2):
            block.add_op(PanelPipelineOp(operands=[block.first_op.handle],
                                         properties={"prefetch": BoolAttr.from_bool(True)}))
    elif mutation == "missing":
        del decision(plan).attributes["row_bases"]
    elif mutation == "extra":
        decision(plan).attributes["other_order"] = StringAttr("n")
    else:
        block.first_op.attributes["override"] = StringAttr("p")
    with pytest.raises(ValueError, match=reason):
        check_dense_schedule_proposal(dense_schedule_text(plan))
    with pytest.raises(ValueError, match=reason):
        schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE)


def test_inspection_binds_static_sites_to_the_emitted_command_plan():
    from merlin.compiler.target.systolic.dense.plans import check_dense_schedule_proposal

    p, r, s = fixture()
    plan = proposal(p, r, s)
    kernel = schedule(p, r, s, schedule_plan=plan, source_identity=SOURCE).kernel
    assert check_dense_schedule_proposal(dense_schedule_text(plan), kernel=kernel)[1] == SOURCE
    decision(plan).attributes["static_commands"] = IntegerAttr(0, i64)
    with pytest.raises(ValueError, match="static command count"):
        check_dense_schedule_proposal(dense_schedule_text(plan), kernel=kernel)


def test_schedule_cli_checks_the_placed_module_even_when_the_function_digest_matches(tmp_path, capsys):
    from argparse import Namespace
    from xdsl.dialects.builtin import DictionaryAttr
    from merlin.common.placed_ir import UNITS
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.tiles import tile_program
    from merlin.compiler.ir.certificates import ir_digest
    from merlin.compiler.placement import outlined
    from merlin.compiler.schedule.cli import _verify
    from merlin.contracts import load_design
    from merlin.oot.designs import root

    design = load_design(root() / "gemmini/spec")
    module = ir.parse(tile_program(design, "matmul", outlined=True))
    dispatch, = outlined.dispatches(module)
    p, r, s = fixture(shape=(16, 16, 16))
    plan = make_dense_schedule_plan(
        p, r, s, ADAPTER, source_identity=ir_digest(dispatch.function), dtypes=("i8", "i8", "i32"),
        static_budget=80, block_tiles=(1, 1, 1),
    )
    args = Namespace(schedule=tmp_path / "plan.mlir", source=tmp_path / "placed.mlir", dispatch=0)
    args.schedule.write_text(dense_schedule_text(plan))
    args.source.write_text(ir.print_generic(module))
    _verify(args)
    assert "schedule.block_contraction" in capsys.readouterr().out
    module.attributes[UNITS] = DictionaryAttr({design.name: StringAttr("0" * 64)})
    args.source.write_text(ir.print_generic(module))
    with pytest.raises(SystemExit, match="unit pin"):
        _verify(args)
