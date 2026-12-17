"""Verify schedule bindings through ordinary placed compilation and the host ABI."""

from pathlib import Path

import pytest
from xdsl.dialects import builtin, func, scf
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import tile_program
from merlin.compiler.pipeline import lower, write
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_program
from merlin.oot.repository.forms import placed_program
from merlin.runtime.device_calls import connect

ROOT = Path(__file__).resolve().parents[4]
GEMMINI = load_design(ROOT / "examples/designs/gemmini/spec")


def test_pipeline_writes_payload_bound_program_schedule_and_preserves_host_fallback(tmp_path):
    plan = {"schema": "merlin.plan", "placement": {"units": []}}
    (result,) = lower(ROOT / "tests/fixtures/frontend/int8", [GEMMINI], plan)
    assert result.record["check"]["final"]["ok"]
    write([result], tmp_path, plan)
    artifact = tmp_path / result.name / program.FILENAME
    placed = PlacedProgram(result.text, GEMMINI, schedule=artifact.read_text())
    assert placed.schedule.sha256 == result.record["program_schedule"]["sha256"]
    assert not placed.schedule.dispatch_symbols
    assert placed.schedule.record()["steps"][0]["operations"]
    assert placed.host_graph()[0] == result.text


def test_same_typed_results_keep_ssa_identity_through_host_uses_and_repeated_returns():
    module = ir.parse(placed_program("dispatch_shared_scale", 4, 5, 4, design=GEMMINI))
    entry = ir.entry_function(module)
    call, original_return = entry.body.block.ops
    first, second = call.results
    assert first.type == second.type
    host = func.CallOp("opaque_host", [second, first, second], [first.type])
    module.body.block.add_op(func.FuncOp.external("opaque_host", [first.type] * 3, [first.type]))
    Rewriter.replace_op(original_return, [host, func.ReturnOp(host.results[0], second, second)])
    entry.properties["function_type"] = builtin.FunctionType.from_lists(
        entry.function_type.inputs, [first.type] * 3,
    )
    schedule = program.build(module)
    dispatch_step, host_step = schedule.record()["steps"]
    assert host_step["inputs"] == list(reversed(dispatch_step["outputs"]))
    second_slot = dispatch_step["outputs"][1]
    assert schedule.record()["returns"] == [host_step["outputs"][0], second_slot, second_slot]
    lifetime = schedule.record()["values"][second_slot]
    assert lifetime["producer"] == [0, 1]
    assert lifetime["consumers"] == [[1, 0]]
    assert lifetime["return_ports"] == [1, 2]
    assert schedule.record()["steps"][0]["completion"] == "host"

    changed = schedule.module.clone()
    scheduled_dispatch, scheduled_host, _ = changed.body.block.first_op.body.block.ops
    scheduled_host.operands = scheduled_dispatch.results
    with pytest.raises(ValueError, match="SSA ports"):
        program.read(ir.print_generic(changed), module)

    original = ir.print_generic(module)
    checked = PlacedProgram(original, GEMMINI, schedule=schedule.text)
    host_module = ir.parse(original)
    record = checked.schedule.record()
    record["steps"][0]["completion"] = "device"
    with pytest.raises(ValueError, match="host-materialized ABI"):
        connect(host_module, checked.contracts(), {0: "device"}, program_schedule=record)
    # Refusal leaves the original operations intact for the legal fallback.
    assert ir.print_generic(host_module) == original
    connect(host_module, checked.contracts(), {0: "device"}, program_schedule=checked.schedule.record())
    transformed_host = next(op for op in ir.entry_function(host_module).body.block.ops
                            if isinstance(op, func.CallOp) and op.callee.root_reference.data == "opaque_host")
    args = tuple(transformed_host.arguments)
    assert args[0] is args[2] and args[0] is not args[1]
    host_text = ir.print_generic(host_module)
    binding = {"0": "device"}
    proof = verify_program(original, host_text, binding, device_symbols={"device"})
    assert proof["program_schedule_sha256"] == checked.schedule.sha256
    assert proof["bindings"] == [{"index": 0, "symbol": "device"}]
    transformed_host.operands = (args[1], args[0], args[1])
    with pytest.raises(ValueError, match="SSA ports"):
        verify_program(original, ir.print_generic(host_module), binding, device_symbols={"device"})
    with pytest.raises(ValueError, match="distinct defined device symbol"):
        verify_program(original, host_text, binding, device_symbols={"unlinked"})


@pytest.mark.parametrize(("design", "mapping"), [
    ("atlas", "mxu0_matmul"),
    ("mx_gemmini", "matmul_fp6_lut"),
])
def test_program_schedule_binds_declared_targets_and_refuses_stale_payload(design, mapping):
    spec = load_design(ROOT / "examples/designs" / design / "spec")
    source = tile_program(spec, mapping, outlined=True)
    module = ir.parse(source)
    schedule = program.build(module)
    step, = schedule.record()["steps"]
    assert (step["unit"], step["mapping"], step["completion"]) == (design, mapping, "host")
    assert PlacedProgram(source, spec, schedule=schedule.text).contracts()[0]["mapping"] == mapping
    module.attributes["test.revision"] = builtin.StringAttr("different payload")
    with pytest.raises(ValueError, match="placed source"):
        program.read(schedule.text, module)


def test_host_control_flow_is_opaque_and_retains_region_captures():
    source = """
      module attributes {merlin.units = {}} {
        func.func @forward(%condition: i1, %lhs: i32, %rhs: i32) -> i32 {
          %r = scf.if %condition -> (i32) {
            %sum = arith.addi %lhs, %rhs : i32
            scf.yield %sum : i32
          } else {
            %diff = arith.subi %lhs, %rhs : i32
            scf.yield %diff : i32
          }
          return %r : i32
        }
      }
    """
    placed = ir.parse(source)
    schedule = program.build(placed)
    host, = schedule.record()["steps"]
    assert host == {"inputs": [0, 1, 2], "outputs": [3], "operations": [0]}
    assert schedule.record()["returns"] == [3]
    assert program.read(schedule.text, ir.parse(ir.print_generic(placed))).sha256 == schedule.sha256


@pytest.mark.parametrize("reference", ["nested call", "function value"])
def test_placed_functions_cannot_escape_the_scheduled_entry_call(reference):
    source = tile_program(GEMMINI, "matmul", outlined=True)
    placed = PlacedProgram(source, GEMMINI)
    module = ir.parse(source)
    entry = ir.entry_function(module).body.block
    call, ret = entry.ops
    if reference == "nested call":
        hidden_call = func.CallOp(call.callee, call.arguments, call.result_types)
        region = Region(Block([hidden_call, scf.YieldOp(*hidden_call.results)]))
        op = scf.ExecuteRegionOp.create(result_types=call.result_types, regions=[region])
    else:
        function = next(op for op in module.ops if isinstance(op, func.FuncOp)
                        and op.sym_name == call.callee.root_reference)
        op = ir.context().get_op("func.constant").create(
            properties={"value": call.callee}, result_types=[function.function_type],
        )
    entry.insert_op_before(op, ret)
    with pytest.raises(ValueError, match="one direct entry-block call site"):
        program.build(module)
    text = ir.print_generic(module)
    with pytest.raises(ValueError, match="one direct entry-block call site"):
        connect(module, placed.contracts(), {0: "device"})
    assert ir.print_generic(module) == text
