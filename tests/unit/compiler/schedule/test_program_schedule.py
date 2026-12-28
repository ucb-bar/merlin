"""Verify schedule bindings through ordinary placed compilation and the host ABI."""

from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import builtin, func, scf
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.tiles import tile_program
from merlin.compiler.pipeline import lower, lower_prepared, write
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_program
from merlin.oot.repository.forms import placed_program
from merlin.runtime.device_calls import connect
from merlin.verification.reference import evaluate

from tests.fixtures.tiles import tile_mappings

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
    scheduled_host.set_operands(scheduled_dispatch.results)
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
    transformed_host.set_operands((args[1], args[0], args[1]))
    with pytest.raises(ValueError, match="SSA ports"):
        verify_program(original, ir.print_generic(host_module), binding, device_symbols={"device"})
    with pytest.raises(ValueError, match="distinct defined device symbol"):
        verify_program(original, host_text, binding, device_symbols={"unlinked"})


@pytest.mark.parametrize(("spec", "mapping"), tuple(tile_mappings()))
def test_program_schedule_binds_declared_targets_and_refuses_stale_payload(spec, mapping):
    source = tile_program(spec, mapping, outlined=True)
    module = ir.parse(source)
    schedule = program.build(module)
    step, = schedule.record()["steps"]
    assert (step["unit"], step["mapping"], step["completion"]) == (spec.name, mapping, "host")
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


def test_schedule_refuses_retyping_an_unused_dispatch_result():
    module = ir.parse(placed_program("dispatch_shared_scale", 4, 5, 4, design=GEMMINI))
    entry = ir.entry_function(module)
    call, ret = entry.body.block.ops
    Rewriter.replace_op(ret, func.ReturnOp(call.results[0]))
    entry.update_function_type()
    schedule = program.build(module)
    tampered = schedule.module.clone()
    dispatch = tampered.body.block.first_op.body.block.first_op
    Rewriter.replace_value_with_new_type(dispatch.results[1], builtin.TensorType(builtin.i32, [4, 4]))
    tampered.verify()
    with pytest.raises(ValueError, match="SSA ports"):
        program.read(ir.print_generic(tampered), module)


def test_conditional_device_call_binds_branch_captures_and_results():
    module = ir.parse(placed_program("dispatch_shared_scale", 4, 5, 4, design=GEMMINI))
    entry = ir.entry_function(module)
    block = entry.body.block
    call, _ = block.ops
    result_types = tuple(call.result_types)
    condition = block.insert_arg(builtin.i1, len(block.args))
    entry.update_function_type()
    taken = Block([call.clone()])
    taken.add_op(scf.YieldOp(*taken.first_op.results))
    fallback = next(
        op for op in module.ops if isinstance(op, func.FuncOp) and op.sym_name == call.callee.root_reference)
    mapper = dict(zip(fallback.body.block.args, call.arguments, strict=True))
    alternate = Block(op.clone(mapper) for op in tuple(fallback.body.block.ops)[:-1])
    alternate.add_op(scf.YieldOp(*(mapper[value] for value in fallback.body.block.last_op.operands)))
    conditional = scf.IfOp(condition, result_types, Region(taken), Region(alternate))
    Rewriter.replace_op(call, conditional)

    source = ir.print_generic(module)
    placed = PlacedProgram(source, GEMMINI)
    step, = placed.schedule.record()["steps"]
    device, = program.dispatch_steps(placed.schedule.record())
    assert device["path"] == [0, 0, 0]
    assert step["inputs"][0] == len(block.args) - 1
    assert len(step["branches"][0]["returns"]) == len(result_types) == 2
    assert not tuple(program.dispatch_steps(step["branches"][1]))
    assert program.read(placed.schedule.text, module).sha256 == placed.schedule.sha256

    args = [np.ones(value.type.get_shape(), dtype=np.int8) for value in block.args[:-1]]
    observed = []
    outputs = evaluate(module, [*args, np.array(True)], observe_placed=observed.append)
    assert len(observed) == 1
    observed.clear()
    alternate_outputs = evaluate(module, [*args, np.array(False)], observe_placed=observed.append)
    assert not observed
    for left, right in zip(outputs, alternate_outputs, strict=True):
        np.testing.assert_array_equal(left, right)

    canonical = ir.parse(source)
    connect(canonical, placed.contracts(), {0: "device"}, program_schedule=placed.schedule.record())
    placed.bind(0, "device")
    host_text, _ = placed.host_graph()
    assert ir.print_generic(canonical) == host_text
    assert verify_program(source, host_text, {"0": "device"}, device_symbols={"device"})["bindings"] == [
        {"index": 0, "symbol": "device"}]
    host_branch = next(op for op in canonical.walk() if isinstance(op, scf.IfOp))
    yield_op = host_branch.true_region.block.last_op
    yield_op.set_operands(tuple(reversed(yield_op.operands)))
    with pytest.raises(ValueError, match="SSA ports"):
        verify_program(source, ir.print_generic(canonical), {"0": "device"}, device_symbols={"device"})


def test_conditional_placement_uses_ordinary_lowering_and_supports_host_fallback():
    text = """module {
      func.func @forward(%take: i1, %left: tensor<2x3xi8>, %right: tensor<3x4xi8>,
                         %otherwise: tensor<2x4xi32>) -> tensor<2x4xi32> {
        %r = scf.if %take -> (tensor<2x4xi32>) {
          %empty = tensor.empty() : tensor<2x4xi32>
          %zero = arith.constant 0 : i32
          %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x4xi32>) -> tensor<2x4xi32>
          %dot = linalg.generic {
              indexing_maps = [affine_map<(m,n,k) -> (m,k)>, affine_map<(m,n,k) -> (k,n)>,
                               affine_map<(m,n,k) -> (m,n)>], iterator_types = ["parallel", "parallel", "reduction"]
            } ins(%left, %right : tensor<2x3xi8>, tensor<3x4xi8>) outs(%init : tensor<2x4xi32>) {
          ^bb0(%a: i8, %b: i8, %acc: i32):
            %aa = arith.extsi %a : i8 to i32
            %bb = arith.extsi %b : i8 to i32
            %p = arith.muli %aa, %bb : i32
            %s = arith.addi %p, %acc : i32
            linalg.yield %s : i32
          } -> tensor<2x4xi32>
          scf.yield %dot : tensor<2x4xi32>
        } else {
          scf.yield %otherwise : tensor<2x4xi32>
        }
        return %r : tensor<2x4xi32>
      }
    }"""
    source = FrontendProgram.from_prepared_ir("forward", text)
    plan = {"schema": "merlin.plan", "placement": {"conditional": True}}
    lowered = lower_prepared(source, [GEMMINI], plan)
    assert lowered.placement["dispatches"] == 1
    assert lowered.placement["conditional_dispatches"][0]["unit"] == GEMMINI.name
    placed = ir.parse(lowered.text)
    assert len(tuple(program.dispatch_steps(program.build(placed).record()))) == 1

    fallback = lower_prepared(source, [GEMMINI], plan, supports_region=lambda row: False)
    assert fallback.placement["dispatches"] == 0
    args = [np.ones((2, 3), dtype=np.int8), np.ones((3, 4), dtype=np.int8), np.zeros((2, 4), dtype=np.int32)]
    for take in (True, False):
        (actual,) = evaluate(placed, [np.array(take), *args])
        (host,) = evaluate(ir.parse(fallback.text), [np.array(take), *args])
        np.testing.assert_array_equal(actual, 3 if take else 0)
        np.testing.assert_array_equal(actual, host)


LOOP = """module {
  func.func @forward(%left: tensor<16x16xi8>, %right: tensor<16x16xi8>,
                     %count: tensor<1xi32>, %seed: tensor<1xi32>) -> tensor<1xi32> {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %bound = tensor.extract %count[%zero] : tensor<1xi32>
    %upper = arith.index_cast %bound : i32 to index
    %initial = tensor.extract %seed[%zero] : tensor<1xi32>
    %acc = scf.for %i = %zero to %upper step %one iter_args(%sum = %initial) -> (i32) {
      %parity = arith.remui %i, %two : index
      %even = arith.cmpi eq, %parity, %zero : index
      %next = scf.if %even -> (i32) {
        %empty = tensor.empty() : tensor<16x16xi32>
        %z = arith.constant 0 : i32
        %init = linalg.fill ins(%z : i32) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
        %dot = linalg.generic {
            indexing_maps = [affine_map<(m,n,k) -> (m,k)>, affine_map<(m,n,k) -> (k,n)>,
                             affine_map<(m,n,k) -> (m,n)>], iterator_types = ["parallel", "parallel", "reduction"]
          } ins(%left, %right : tensor<16x16xi8>, tensor<16x16xi8>) outs(%init : tensor<16x16xi32>) {
        ^bb0(%a: i8, %b: i8, %c: i32):
          %aa = arith.extsi %a : i8 to i32
          %bb = arith.extsi %b : i8 to i32
          %p = arith.muli %aa, %bb : i32
          %s = arith.addi %p, %c : i32
          linalg.yield %s : i32
        } -> tensor<16x16xi32>
        %x = tensor.extract %dot[%i, %zero] : tensor<16x16xi32>
        %added = arith.addi %sum, %x : i32
        scf.yield %added : i32
      } else {
        scf.yield %sum : i32
      }
      scf.yield %next : i32
    }
    %result = tensor.from_elements %acc : tensor<1xi32>
    return %result : tensor<1xi32>
  }
}"""


def test_loop_placement_binds_actual_recurrence_and_checks_each_call():
    source = FrontendProgram.from_prepared_ir("forward", LOOP)
    plan = {"schema": "merlin.plan", "placement": {"loops": True}}
    lowered = lower_prepared(source, [GEMMINI], plan)
    fallback = lower_prepared(source, [GEMMINI], supports_region=lambda row: False)
    assert lowered.placement["dispatches"] == 1 and fallback.placement["dispatches"] == 0
    placed = PlacedProgram(lowered.text, GEMMINI)
    schedule = placed.schedule.record()
    loop, = (step for step in schedule["steps"] if "loop" in step)
    step, = program.dispatch_steps(schedule)
    assert loop["initial_count"] == 1
    assert [entry["type"] for entry in loop["loop"]["values"][:2]] == ["index", "i32"]
    assert step["path"][1::2] == [0, 0]
    assert step["completion"] == "host"
    assert program.read(placed.schedule.text, ir.parse(lowered.text)).sha256 == schedule["sha256"]
    edited = placed.schedule.module.clone()
    loop_op = next(op for op in edited.walk() if isinstance(op, scf.ForOp))
    loop_op.set_operands((loop_op.ub, loop_op.lb, *loop_op.operands[2:]))
    with pytest.raises(ValueError, match="SSA ports"):
        program.read(ir.print_generic(edited), ir.parse(lowered.text))

    edited = placed.schedule.module.clone()
    conditional = next(op for op in edited.walk() if isinstance(op, scf.IfOp))
    captures = conditional.attributes[program.CAPTURES]
    conditional.attributes[program.CAPTURES] = builtin.DenseArrayBase.from_list(
        builtin.i64, list(reversed(tuple(captures.get_values()))))
    with pytest.raises(ValueError, match="SSA ports"):
        program.read(ir.print_generic(edited), ir.parse(lowered.text))

    assert '"scf.for"' in placed.schedule.text and '"scf.if"' in placed.schedule.text
    assert program.read(placed.schedule.text, ir.parse(lowered.text)).sha256 == schedule["sha256"]

    changed = ir.parse(lowered.text)
    ir.entry_function(changed).attributes["test.changed"] = builtin.UnitAttr()
    with pytest.raises(ValueError, match="placed source"):
        program.read(placed.schedule.text, changed)

    placed.bind(0, "native_dot")
    host, _ = placed.host_graph()
    assert verify_program(lowered.text, host, {"0": "native_dot"}, device_symbols={"native_dot"})[
        "program_schedule_sha256"] == schedule["sha256"]
    rng = np.random.default_rng(205)
    lhs, rhs = [rng.integers(-7, 8, (16, 16), dtype=np.int8) for _ in range(2)]
    ref = lhs.astype(np.int32) @ rhs.astype(np.int32)
    for count in (0, 1, 5):
        arguments = [lhs, rhs, np.array([count], dtype=np.int32), np.array([37], dtype=np.int32)]
        observed = []
        (actual,) = evaluate(ir.parse(lowered.text), arguments, observe_placed=observed.append)
        (uncut,) = evaluate(ir.parse(fallback.text), arguments)
        assert len(observed) == (count + 1) // 2
        np.testing.assert_array_equal(actual, [37 + ref[:count:2, 0].sum()])
        np.testing.assert_array_equal(actual, uncut)


@pytest.mark.parametrize(("old", "new"), [
    ("%x = tensor.extract %dot[%i, %zero] : tensor<16x16xi32>",
     "%view = tensor.cast %dot : tensor<16x16xi32> to tensor<?x16xi32>\n"
     "        %x = tensor.extract %view[%i, %zero] : tensor<?x16xi32>"),
    ("%added = arith.addi %sum, %x : i32",
     "%t = tensor.splat %x : tensor<2xi32>\n"
     "        %s = tensor.extract %t[%zero] : tensor<2xi32>\n"
     "        %added = arith.addi %sum, %s : i32"),
    ("iter_args(%sum = %initial) -> (i32)",
     "iter_args(%sum = %initial, %carried = %left) -> (i32, tensor<16x16xi8>)"),
])
def test_loop_placement_declines_tensor_paths(old, new):
    text = LOOP.replace(old, new)
    if "%carried" in new:
        text = text.replace("%acc = scf.for", "%acc:2 = scf.for").replace(
            "scf.yield %next : i32", "scf.yield %next, %carried : i32, tensor<16x16xi8>").replace(
            "tensor.from_elements %acc :", "tensor.from_elements %acc#0 :")
    source = FrontendProgram.from_prepared_ir("forward", text)
    plan = {"schema": "merlin.plan", "placement": {"loops": True}}
    lowered = lower_prepared(source, [GEMMINI], plan)
    assert lowered.placement["dispatches"] == 0


@pytest.mark.parametrize("reference", ["nested call", "duplicate conditional", "function value"])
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
    elif reference == "duplicate conditional":
        from xdsl.dialects.arith import ConstantOp

        flag = ConstantOp.from_int_and_width(1, builtin.i1)
        entry.insert_op_before(flag, ret)
        hidden_call = call.clone()
        op = scf.IfOp(flag, [], [hidden_call, scf.YieldOp()])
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


def test_group_connects_parallel_multi_result_producers_at_their_common_consumer():
    from merlin.compiler.dialects.schedule import DispatchOp, ProgramOp, ScheduleReturnOp

    def build(consume_both):
        codes = builtin.TensorType(builtin.i8, [4, 32])
        scales = builtin.TensorType(builtin.i8, [4, 1])
        result_type = builtin.TensorType(builtin.bf16, [4, 8])
        block = Block(arg_types=[codes, codes])

        def dispatch(site, operands, results):
            result = DispatchOp.create(
                operands=operands, result_types=results,
                properties={
                    "operation": builtin.IntegerAttr(site, builtin.i64),
                    "callee": builtin.StringAttr(f"stage{site}"),
                    "unit": builtin.StringAttr("accelerator"),
                    "mapping": builtin.StringAttr("device"),
                    "eligible_results": builtin.DenseArrayBase.from_list(builtin.i64, []),
                    "bound_tile": builtin.BoolAttr.from_bool(False),
                },
            )
            block.add_op(result)
            return result

        first = dispatch(0, [block.args[0]], [codes, scales])
        second = dispatch(1, [block.args[1]], [codes, scales])
        operands = [*first.results, *second.results] if consume_both else first.results
        contraction = dispatch(2, operands, [result_type])
        block.add_op(ScheduleReturnOp.create(operands=[contraction.results[0], first.results[1]]))
        op = ProgramOp.create(
            properties={"entry": builtin.StringAttr("forward"),
                        "source_sha256": builtin.StringAttr("source"),
                        "residency_requests": builtin.ArrayAttr([])},
            regions=[Region(block)],
        )
        return program.ProgramSchedule(builtin.ModuleOp([op]))

    schedule = build(True)
    schedule.module.verify()
    group = program.group(schedule, [0, 1, 2])
    assert group.inputs == (0, 1)
    assert group.outputs == (3, 6)  # Escaping first exponent, then contraction result.
    assert group.omitted == (2, 4, 5)
    ports = program.group_ports(schedule, group)
    assert [row["value"] for row in ports["host_outputs"]] == [3, 6]
    assert ports["host_outputs"][0]["consumers"] == [[2, 1]]
    assert ports["host_outputs"][0]["return_ports"] == [1]
    assert [row["value"] for row in ports["private_values"]] == [2, 4, 5]
    assert ports["completion"] == "host_outputs_visible_at_call_return"
    _check_group_lifetimes(schedule, group)
    candidates = program.group_candidates(schedule, limit=1)
    assert candidates["groups"] == [group]
    assert candidates["limit_reached"]  # The second producer can also group with the consumer alone.
    assert [row.indices for row in program.group_candidates(schedule, max_members=2)["groups"]] == [(1, 2)]
    with pytest.raises(ValueError, match="connected SSA"):
        program.group(build(False), [0, 1, 2])


def _check_group_lifetimes(schedule, group):
    from dataclasses import replace

    from merlin.compiler.schedule.residency import StorageEffect, verify_group_storage
    from merlin.compiler.semantic.allocation_types import StorageBank

    store = StorageBank("local", "local", 260, "byte")
    sizes = {2: 128, 4: 128, 5: 4}
    events = [
        StorageEffect(0, "write", 0, 128, 0, 2, 1, 0),
        StorageEffect(1, "write", 128, 128, 1, 4, 2, 0),
        StorageEffect(2, "write", 256, 4, 1, 5, 3, 1),
        StorageEffect(3, "read", 0, 128, 2, 2, 9, 0),
        StorageEffect(4, "read", 128, 128, 2, 4, 7, 2),
        StorageEffect(5, "read", 256, 4, 2, 5, 6, 3),
        StorageEffect(6, "write", 256, 4),
    ]

    def check(stream):
        return verify_group_storage(schedule, group, store, tuple(stream), extents=sizes)

    assert [row["release"] for row in check(events)["lifetimes"]] == [9, 7, 6]
    for index, change, reason in (
        (0, {"completed_before": 4}, "not ready"),
        (2, {"port": 0}, "result port"),
        (3, {"completed_before": None}, "reader's completion"),
        (4, {"port": 1}, "consumer operand"),
        (5, {"extent": 3}, "physical interval"),
        (6, {"start": 127}, "outstanding access"),
        (6, {"start": 257}, "physical window"),
    ):
        stream = events.copy()
        stream[index] = replace(stream[index], **change)
        with pytest.raises(ValueError, match=reason):
            check(stream)
