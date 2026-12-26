"""Exact elementwise placement keeps BF16 round boundaries visible to the graph."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin, func, scf, tensor
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.placement import outlined
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import Sum, pool_witness, recognize, sum_witness, witness
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import dispatch_commands, probe
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import dispatch_checks, forms
from merlin.oot.repository.manifest import Manifest
from merlin.verification.reference import evaluate, storage_dtype


MX = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini/spec"
ATLAS = MX.parent.parent / "atlas/spec"
GEMMINI = MX.parent.parent / "gemmini/spec"


@pytest.fixture
def spec():
    base = load_design(MX)
    semantics = {"scalar_bf16": {"format": "bf16", "rounding": "nearest_even", "operations": ["add", "multiply"]}}
    implementation = {"vpu_scalar": {
        "semantics": "scalar_bf16", "columns": 8, "max_rows": 64,
        "instruction": {"id": "VPU_EXEC", "payload": "vpu_exec", "register": "rs2", "selector": "op",
                        "immediate": "immediate", "rows": ["rs1", "rows"], "opcodes": {"add": 3, "multiply": 4}},
    }}
    return replace(base, numerics=base.numerics | {"elementwise": semantics},
                   software=base.software | {"elementwise_mappings": implementation})


def placed_chain(spec):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", 17))
    mix = ir.parse(witness(spec, "vpu_scalar", "add", 17))
    entry = ir.entry_function(module)
    first, return_ = tuple(entry.body.block.ops)
    second = next(op for op in mix.ops if isinstance(op, func.FuncOp) and outlined.PLACEMENT in op.attributes)
    second = second.clone()
    second.properties["sym_name"] = builtin.StringAttr("second")
    module.body.block.add_op(second)
    add = func.CallOp("second", first.results, first.result_types)
    entry.body.block.insert_op_before(add, return_)
    return_.operands = add.results
    return module


def test_unary_dispatch_checks_the_lane_equation_and_instruction_policy():
    design = load_design(ATLAS)
    source = witness(design, "relu", "clear_negative_bf16", design.software["configuration"]["tile"])
    module = ir.parse(source)
    body = outlined.dispatches(module)[0].block
    cmp = next(op for op in body.walk() if isinstance(op, arith.CmpiOp))
    cmp.properties["predicate"] = builtin.IntegerAttr(4, builtin.i64)  # one changed signed comparison
    with pytest.raises(ValueError, match="does not match"):
        outlined.verify(module, [design])

    isa = {**design.isa, "instructions": [
        {**instruction, "compiler_use": {"policy": "forbidden", "reason": "disabled test profile"}}
        if instruction["id"] == "VRELU" else instruction for instruction in design.isa["instructions"]
    ]}
    with pytest.raises(ValueError, match="VRELU.*forbidden"):
        replace(design, isa=isa)


def test_elementwise_schedule_preserves_rounding_and_host_boundary(spec):
    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    left, right = placed.schedule.record()["steps"]
    assert left["outputs"] == right["inputs"]
    assert (left["completion"], right["completion"]) == ("host", "host")
    assert not placed.schedule.record()["residency_requests"]
    implementations = placed.contracts()
    assert [r["elementwise"]["operation"] for r in implementations] == ["multiply", "add"]
    assert all(r["elementwise"]["immediate_bits"] == 0x3f90 for r in implementations)
    inputs = np.linspace(-1, 1, 136, dtype=np.float32).reshape(17, 8).astype(storage_dtype("bf16"))
    intermediate = (inputs.astype(np.float32) * 1.125).astype(inputs.dtype)
    expected = (intermediate.astype(np.float32) + 1.125).astype(inputs.dtype)
    actual, = evaluate(placed.module, [inputs])
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    placed.bind(0, "run_multiply")
    placed.bind(1, "run_add")
    graph, symbols = placed.host_graph()
    assert symbols == {"0": "run_multiply", "1": "run_add"}
    verified = dispatch_checks.verify_program(source, graph, symbols, device_symbols=set(symbols.values()))
    assert verified["program_schedule_sha256"] == placed.schedule.sha256
    contracts = {}
    assert list(dispatch_checks.requirements(source, contracts=contracts)) == [0, 1]
    with pytest.raises(ValueError, match="qualified storage and completion verifier"):
        dispatch_commands.verify(spec, None, contracts[0], (), ())
    assert [row["form"] for row in forms.forms_of(source)] == ["dispatch_elementwise"] * 2


def test_grouped_elementwise_call_has_exact_external_abi(spec, tmp_path, monkeypatch):
    from merlin.compiler.schedule import program

    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "vpu_chain")
    host, ordinary = placed.host_graph()
    assert ordinary == {} and group.inputs == (0,) and group.outputs == (2,) and group.omitted == (1,)
    assert group == program.group(placed.schedule, (0, 1))
    calls = [op.callee.root_reference.data for op in ir.entry_function(ir.parse(host)).body.block.ops
             if isinstance(op, func.CallOp)]
    assert calls == ["vpu_chain"]
    device = """
      module {
        llvm.func @vpu_chain(%input: !llvm.ptr, %output: !llvm.ptr) {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """
    groups = {(0, 1): "vpu_chain"}
    receipt = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert receipt["program_schedule_sha256"] == placed.schedule.sha256
    assert receipt["groups"][0]["omitted"] == (1,)
    with pytest.raises(ValueError, match="exact bare-pointer"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("%output: !llvm.ptr", "%output: i32"))
    with pytest.raises(ValueError, match="exact bare-pointer"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("llvm.func @", "llvm.func private @"))
    with pytest.raises(ValueError, match="contains no device command"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace(".insn", "addi"))
    ordinary = PlacedProgram(source, spec)
    ordinary.bind(0, "multiply")
    ordinary.bind(1, "add")
    unrelated, _ = ordinary.host_graph()
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(source, unrelated, groups, {}, design=spec, device_ir=device)

    import json
    from merlin.common.digest import sha256_file
    from merlin.runtime.elf import trace_grouped_elf

    monkeypatch.setattr("merlin.contracts.load_design", lambda _: spec)
    payload = tmp_path / "placed.mlir"
    payload.write_text(source)
    (tmp_path / "host.mlir").write_text(host)
    (tmp_path / "device.mlir").write_text(device)
    (tmp_path / "compile.json").write_text(json.dumps({
        "schema": "merlin.oot.compile", "abi": "merlin.c", "program_bindings": {},
        "dispatch_groups": [{"indices": [0, 1], "symbol": "vpu_chain"}],
        "host_graph": "host.mlir", "stages": [{"level": "llvm", "ir": "device.mlir"}],
    }))
    (tmp_path / "program-schedule-lowering.json").write_text(json.dumps(receipt | {"groups": []}))
    executable = tmp_path / "frozen.elf"
    executable.write_bytes(b"expected ELF")
    with pytest.raises(ValueError, match="receipt differs from the current source and compile stages"):
        trace_grouped_elf(executable, payload, tmp_path, sha256=sha256_file(executable), design=MX, tools=None)


def test_grouped_device_abi_accepts_upstream_llvm_properties(spec):
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound:
        pytest.skip("requires upstream mlir-opt")
    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    placed.bind_group((0, 1), "vpu_chain")
    host, _ = placed.host_graph()
    device = """
      module {
        llvm.func @vpu_chain(%input: !llvm.ptr, %output: !llvm.ptr) attributes {dso_local} {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """
    groups = {(0, 1): "vpu_chain"}
    assert dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    with pytest.raises(ValueError, match="mlir-opt could not read"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("llvm.return", "llvm.unreachable\n llvm.return"))


def test_grouped_schedule_checks_adjacent_singleton_device_abi(spec):
    module = placed_chain(spec)
    first, second = outlined.dispatches(module)
    extra = first.function.clone()
    extra.properties["sym_name"] = builtin.StringAttr("third")
    module.body.block.add_op(extra)
    entry = ir.entry_function(module)
    ret = entry.body.block.last_op
    third = func.CallOp("third", second.call.results, second.call.result_types)
    entry.body.block.insert_op_before(third, ret)
    ret.operands = third.results
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    placed.bind(0, "device_single")
    placed.bind_group((1, 2), "device_group")
    host, symbols = placed.host_graph()
    assert symbols == {"0": "device_single"}
    command = 'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()'
    device = f"""module {{
      llvm.func @device_single(%a: !llvm.ptr, %single_result: !llvm.ptr) {{
        {command}
        llvm.return
      }}
      llvm.func @device_group(%a: !llvm.ptr, %group_result: !llvm.ptr) {{
        {command}
        llvm.return
      }}
    }}"""
    groups = {(1, 2): "device_group"}
    singles = {0: "device_single"}
    result = dispatch_checks.verify_grouped_program(source, host, groups, singles, design=spec, device_ir=device)
    assert result["bindings"] == [{"index": 0, "symbol": "device_single"}]
    assert result["groups"][0]["inputs"] == (1,)
    with pytest.raises(ValueError, match="device_single: device routine requires the exact bare-pointer ABI"):
        dispatch_checks.verify_grouped_program(
            source, host, groups, singles, design=spec, device_ir=device.replace(", %single_result: !llvm.ptr", ""),
        )


def test_grouped_elementwise_cannot_cross_host_work(spec):
    from merlin.compiler.schedule import program

    module = placed_chain(spec)
    entry = ir.entry_function(module)
    _, second, _ = tuple(entry.body.block.ops)
    module.body.block.add_op(func.FuncOp.external("host_effect", [], []))
    entry.body.block.insert_op_before(func.CallOp("host_effect", [], []), second)
    with pytest.raises(ValueError, match="cannot cross a host operation"):
        program.group(program.build(module), (0, 1))


def _conditional_chain(spec, *, taken_pair=True):
    module = placed_chain(spec)
    entry = ir.entry_function(module)
    block = entry.body.block
    first, second, end = tuple(block.ops)
    source, = block.args
    flag = block.insert_arg(builtin.i1, 0)
    first.detach()
    second.detach()
    left = Block([first, second, scf.YieldOp(second.results[0], first.results[0])])
    right = Block([scf.YieldOp(source, source)])
    conditional = scf.IfOp(flag, [source.type, source.type], [left], [right])
    if not taken_pair:
        # Keep both dispatches lexical neighbors while splitting them across
        # the region boundary. Each arm returns well-formed independent SSA.
        second.detach()
        second.operands = [source]
        left.last_op.operands = [first.results[0], source]
        right.insert_op_before(second, right.last_op)
        right.last_op.operands = [second.results[0], source]
    block.insert_op_before(conditional, end)
    end.operands = conditional.results
    entry.update_function_type()
    module.verify()
    return module


def test_conditional_group_preserves_typed_yields_and_private_values(spec):
    from xdsl.dialects import bufferization, memref

    source = ir.print_generic(_conditional_chain(spec))
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "active_group")
    assert (group.path, group.inputs, group.outputs, group.omitted) == ((0, 0), (0,), (1, 2), ())
    host, _ = placed.host_graph()
    module = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    branch = next(op for op in ir.entry_function(module).body.block.ops if isinstance(op, scf.IfOp))
    call, = [op for op in branch.true_region.walk() if isinstance(op, func.CallOp)]
    assert not any(isinstance(op, func.CallOp) for op in branch.false_region.walk())
    early, final = call.operands[1:]
    assert all(isinstance(value.owner, memref.AllocOp) for value in (early, final))
    final_value, early_value = branch.true_region.block.last_op.operands
    assert (early_value.owner.memref, final_value.owner.memref) == (early, final)
    device = """module {
      llvm.func @active_group(%in: !llvm.ptr, %early: !llvm.ptr, %final: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }"""
    groups = {(0, 1): "active_group"}
    proof = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert proof["groups"][0]["path"] == (0, 0)
    branch.true_region.block.last_op.operands = [early_value, final_value]
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(
            source, ir.print_generic(module), groups, {}, design=spec, device_ir=device,
        )


def test_cli_and_broker_inspect_an_optional_program_group(spec, tmp_path, capsys):
    import json

    from merlin.agent.nodes.tools import TOOLS
    from merlin.cli import main

    source = tmp_path / "placed.mlir"
    source.write_text(ir.print_generic(_conditional_chain(spec)))
    out = tmp_path / "receipt"
    main(["schedule", "program", str(source)])
    original = json.loads(capsys.readouterr().out)
    action = next(action for action in TOOLS["schedule"].actions if action.name == "schedule_program")
    argv = action.argv({"source": str(source), "out": str(out), "group": ["0", "1"]})
    main(["schedule", *argv])
    reported = json.loads(capsys.readouterr().out)
    assert reported == json.loads((out / "program-schedule.json").read_text())
    assert reported.pop("group") == {"indices": [0, 1], "unit": "mx_gemmini", "inputs": [0],
                                      "outputs": [1, 2], "omitted": [], "path": [0, 0]}
    assert reported == original


def test_branch_outlining_removes_dead_setup_but_preserves_host_effects(spec):
    from merlin.compiler.schedule.program import group
    from xdsl.dialects.cf import AssertOp

    def lower(with_effect):
        module = _conditional_chain(spec)
        first, second = outlined.dispatches(module)
        branch = first.call.parent
        if with_effect:
            flag = ir.entry_function(module).body.block.args[0]
            branch.insert_op_before(AssertOp(flag, "observable host guard"), second.call)
        for row in (first, second):
            values = dict(zip(row.block.args, row.call.operands, strict=True))
            ops = [op.clone(value_mapper=values) for op in tuple(row.block.ops)[:-1]]
            Rewriter.replace_op(row.call, ops, [values[value] for value in row.block.last_op.operands])
            module.body.block.erase_op(row.function)
        module.attributes.pop(outlined.UNITS)
        source = FrontendProgram.from_prepared_ir("branch", ir.print_generic(module))
        return lower_prepared(source, [spec], {"schema": "merlin.plan", "placement": {"conditional": True}})

    adjacent = lower(False)
    assert group(adjacent.program_schedule, (0, 1)).outputs == (1, 2)
    effect = lower(True)
    assert any(op.name == "cf.assert" for op in ir.parse(effect.text).walk())
    with pytest.raises(ValueError, match="cannot cross a host operation"):
        group(effect.program_schedule, (0, 1))


def test_groups_refuse_cross_branch_and_support_entry_before_branch(spec):
    source = ir.print_generic(_conditional_chain(spec, taken_pair=False))
    with pytest.raises(ValueError, match="cross a lexical block"):
        PlacedProgram(source, spec).bind_group((0, 1), "refused")

    module = _conditional_chain(spec)
    entry = ir.entry_function(module).body.block
    first, second = outlined.dispatches(module)
    clone = first.function.clone()
    clone.sym_name = builtin.StringAttr("entry_first")
    module.body.block.add_op(clone)
    first_entry = func.CallOp("entry_first", [entry.args[1]], first.call.result_types)
    clone = second.function.clone()
    clone.sym_name = builtin.StringAttr("entry_second")
    module.body.block.add_op(clone)
    second_entry = func.CallOp("entry_second", first_entry.results, second.call.result_types)
    entry.insert_ops_before([first_entry, second_entry], entry.first_op)
    first.call.operands = second_entry.results
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    assert placed.bind_group((0, 1), "entry_group").path == ()
    assert placed.bind_group((2, 3), "true_group").path == (2, 0)
    host, _ = placed.host_graph()
    ir.parse(host).verify()
    command = 'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()'
    funcs = "\n".join(f"llvm.func @{name}({ports}) {{\n {command}\n llvm.return \n}}"
                      for name, ports in (("entry_group", "%a: !llvm.ptr, %out: !llvm.ptr"),
                                          ("true_group", "%a: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr")))
    # The verifier must order the digest-bound receipt by lexical scope even
    # when the backend lists its conditional group before the entry group.
    groups = {(2, 3): "true_group", (0, 1): "entry_group"}
    checked = dispatch_checks.verify_grouped_program(
        source, host, groups, {}, design=spec, device_ir=f"module {{\n{funcs}\n}}",
    )
    assert [row["symbol"] for row in checked["groups"]] == ["entry_group", "true_group"]


def test_dispatch_group_refuses_repeated_scope_even_with_adjacent_device_steps():
    from types import SimpleNamespace

    # Exercise the independent grouping gate. The current loop placer also
    # refuses multiple device dispatches inside one loop.
    members = [{"operation": i, "callee": name, "path": [2, 0, i]}
               for i, name in enumerate(("first", "second"))]
    schedule = SimpleNamespace(record=lambda: {"steps": [{"operation": 2, "loop": {"steps": members}}]})
    from merlin.compiler.schedule.program import group

    with pytest.raises(ValueError, match="cannot execute inside a loop"):
        group(schedule, (0, 1))


def test_grouped_elementwise_exports_live_intermediate_to_host_and_return(spec):
    from xdsl.dialects import bufferization, memref

    module = placed_chain(spec)
    entry = ir.entry_function(module)
    first, second, end = tuple(entry.body.block.ops)
    module.body.block.add_op(func.FuncOp.external("host_read", [first.results[0].type], []))
    entry.body.block.insert_op_before(func.CallOp("host_read", first.results, []), end)
    end.operands = [second.results[0], first.results[0], first.results[0]]
    entry.update_function_type()
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "device")
    assert (group.inputs, group.outputs, group.omitted) == ((0,), (1, 2), ())
    host, _ = placed.host_graph()
    actual = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    actual.verify()
    block = ir.entry_function(actual).body.block
    call, read = [op for op in block.ops if isinstance(op, func.CallOp)]
    last, first, repeated = block.last_op.operands
    assert first is repeated is read.operands[0]
    assert tuple(value.owner.memref for value in (first, last)) == tuple(call.operands[1:])

    device = """
    module {
      llvm.func @device(%arg: !llvm.ptr, %early: !llvm.ptr, %final: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }
    """
    groups = {(0, 1): "device"}
    receipt = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert receipt["groups"][0]["outputs"] == (1, 2)
    block.last_op.operands = [first, last, first]
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(
            source, ir.print_generic(actual), groups, {}, design=spec, device_ir=device
        )


def test_elementwise_declared_shapes_and_operations_drive_probes(spec, monkeypatch):
    manifest = Manifest(spec.name, "xdsl", "merlin.placed", (), (), "", (), outlined_dispatches=True)
    monkeypatch.setattr("merlin.contracts.load_design", lambda _: spec)
    arms = probe.draw(count=2, seed=14, kinds=("dispatch_elementwise",), max_dim=5,
                      unit=spec.name, manifest=manifest, design=MX)
    operators = [PlacedProgram(arm.text, spec).contracts()[0]["elementwise"]["operation"] for arm in arms]
    assert operators == ["add", "multiply"]
    assert all(arm.shape["columns"] == 8 and 1 <= arm.shape["rows"] <= 5 for arm in arms)


def _unplaced_chain(spec, rows):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", rows))
    add_module = ir.parse(witness(spec, "vpu_scalar", "add", rows))
    product = outlined.dispatches(module)[0].block
    append = outlined.dispatches(add_module)[0].block
    body = func.FuncOp("forward", ([product.args[0].type], [product.args[0].type]))
    mapper = {product.args[0]: body.args[0]}
    for op in tuple(product.ops)[:-1]:
        body.body.block.add_op(op.clone(mapper))
    mapper[append.args[0]] = mapper[product.last_op.arguments[0]]
    for op in append.ops:
        body.body.block.add_op(op.clone(mapper))
    return FrontendProgram.from_prepared_ir("chain", ir.print_generic(builtin.ModuleOp([body])))


def test_automatic_elementwise_placement_has_host_fallback(spec):
    from types import SimpleNamespace

    source = _unplaced_chain(spec, 17)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    supports = lambda region: forms.supports_region(capability, region)
    selected = lower_prepared(source, [spec], plan, outlined=True, supports_region=supports)
    steps = selected.program_schedule.record()["steps"]
    assert len(steps) == 2 and steps[0]["outputs"] == steps[1]["inputs"]
    assert all(step["completion"] == "host" and not step["eligible_results"] for step in steps)
    placement = selected.placement["sites"]
    assert all(row["kind"] == "elementwise" and row["alternatives"][0]["unit"] == "host" for row in placement)
    assert len(selected.dispatch_search["selected_edges"]) == 1

    capability.accepts = ("dispatch",)
    host = lower_prepared(source, [spec], plan, outlined=True, supports_region=supports)
    assert not host.program_schedule.dispatch_symbols
    oversized = lower_prepared(_unplaced_chain(spec, 64), [replace(spec, software=spec.software | {
        "elementwise_mappings": {"vpu_scalar": spec.software["elementwise_mappings"]["vpu_scalar"] | {"max_rows": 63}},
    })], plan, outlined=True)
    assert not oversized.program_schedule.dispatch_symbols
    pinned = {"schema": "merlin.plan", "placement": {"sites": {placement[0]["site"]: "host"}}}
    alternate = lower_prepared(source, [spec], pinned, outlined=True)
    assert len(alternate.program_schedule.dispatch_symbols) == 1
    inputs = np.linspace(-1, 1, 136, dtype=np.float32).reshape(17, 8).astype(storage_dtype("bf16"))
    expected, = evaluate(source.module, [inputs])
    for result in (selected, host, alternate):
        actual, = evaluate(ir.parse(result.text), [inputs])
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize(("operation", "immediate", "error"), [("multiply", 1.1015625, None),
    ("multiply", 0.75, "double round"), ("multiply", 1.10001, "exactly representable"),
    ("add", 1.1015625, "double round")])
def test_widened_scalar_recovers_only_proven_bf16_rounding(spec, operation, immediate, error):
    module = ir.parse(witness(spec, "vpu_scalar", operation, 17))
    region, = outlined.dispatches(module)
    block = region.block
    old_constant, old_splat, bf16_empty, pointwise, end = tuple(block.ops)
    output_type = bf16_empty.tensor.type
    wide_type = builtin.TensorType(builtin.f32, output_type.get_shape())
    immediate_op = arith.ConstantOp(builtin.FloatAttr(immediate, builtin.f32))
    wide_splat = tensor.SplatOp(immediate_op.result, [], wide_type)
    wide_empty = tensor.EmptyOp([], wide_type)
    block.insert_ops_before([immediate_op, wide_splat, wide_empty], pointwise)
    pointwise.operands = [block.args[0], wide_splat.result, wide_empty.tensor]
    inner = pointwise.body.block
    x, scalar, seed = inner.args
    x_op = arith.ExtFOp(x, builtin.f32)
    new_scalar = Rewriter.replace_value_with_new_type(scalar, builtin.f32)
    Rewriter.replace_value_with_new_type(seed, builtin.f32)
    alu, yield_ = tuple(inner.ops)
    operation_cls = arith.MulfOp if operation == "multiply" else arith.AddfOp
    new_alu = operation_cls(x_op.result, new_scalar)
    Rewriter.replace_op(alu, [x_op, new_alu])
    yield_.operands = [new_alu.result]
    wide_result = Rewriter.replace_value_with_new_type(pointwise.results[0], wide_type)
    truncation = ir.parse(f"""module {{
      func.func @round(%x : {wide_type}, %out : {output_type}) -> {output_type} {{
        %y = linalg.generic {{indexing_maps = [affine_map<(d0,d1) -> (d0,d1)>, affine_map<(d0,d1) -> (d0,d1)>],
                             iterator_types = ["parallel", "parallel"]}} ins(%x : {wide_type})
                             outs(%out : {output_type}) {{
          ^bb0(%value : f32, %unused : bf16):
            %narrow = arith.truncf %value : f32 to bf16
            linalg.yield %narrow : bf16
        }} -> {output_type}
        return %y : {output_type}
      }}
    }}""")
    fn = ir.entry_function(truncation)
    cast = fn.body.block.first_op.clone(value_mapper=dict(zip(fn.args, (wide_result, bf16_empty.tensor), strict=True)))
    block.insert_op_before(cast, end)
    end.operands = cast.results
    Rewriter.erase_op(old_splat)
    Rewriter.erase_op(old_constant)
    if error is None:
        outlined.verify(module, [spec])
        assert region.elementwise().immediate_bits == 0x3f8d
    else:
        with pytest.raises(ValueError, match=error):
            outlined.verify(module, [spec])


@pytest.mark.parametrize("wrong", ["fastmath", "indexing", "accumulator", "residency", "missing_mapping"])
def test_elementwise_rejects_unsupported_semantics_or_claims(spec, wrong):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", 17))
    region, = outlined.dispatches(module)
    arithmetic = next(op for op in region.block.walk() if isinstance(op, arith.MulfOp))
    pointwise = next(op for op in region.block.ops if isinstance(op, GenericOp))
    if wrong == "fastmath":
        arithmetic.properties["fastmath"] = arith.FastMathFlagsAttr("fast")
    elif wrong == "indexing":
        pointwise.properties["indexing_maps"] = builtin.ArrayAttr([
            builtin.AffineMapAttr(AffineMap.transpose_map()), *list(pointwise.indexing_maps)[1:],
        ])
    elif wrong == "accumulator":
        terminator = pointwise.body.block.last_op
        assert isinstance(terminator, YieldOp)
        terminator.operands = [pointwise.body.block.args[-1]]
    else:
        attrs = dict(region.attributes)
        if wrong == "residency":
            attrs["resident"] = builtin.DenseArrayBase.from_list(builtin.i64, [0])
        else:
            attrs["mapping"] = builtin.StringAttr("projection")
        region.function.attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(attrs)
    with pytest.raises(ValueError, match={"fastmath": "without fastmath", "indexing": "parallel identity",
                                         "accumulator": "cannot read an accumulator", "residency": "materialized host",
                                         "missing_mapping": "declared elementwise mapping"}[wrong]):
        outlined.verify(module, [spec])


@pytest.mark.parametrize(("field", "value"), [("selector", "unknown"), ("opcodes", {"add": 16, "multiply": 4})])
def test_elementwise_mapping_rejects_unknown_isa_meanings(spec, field, value):
    row = spec.software["elementwise_mappings"]["vpu_scalar"]
    edited = row | {"instruction": row["instruction"] | {field: value}}
    with pytest.raises(ValueError, match="selector or immediate disagrees"):
        replace(spec, software=spec.software | {"elementwise_mappings": {"vpu_scalar": edited}})


def test_compile_record_independently_checks_group_coverage(spec, tmp_path):
    from dataclasses import asdict
    import json

    from merlin.contracts.io import write_design
    from merlin.oot.repository import composition, driver, scaffold

    path = write_design(spec, tmp_path / "spec")
    repo = tmp_path / "compiler"
    scaffold.create(repo, design=path, target=spec.name, flavor="xdsl", levels=None, input="merlin.placed",
                    host_compilation="merlin", accepts=("dispatch_elementwise",))
    plan = composition.resolve(repo)
    source = ir.print_generic(placed_chain(spec))
    bound = PlacedProgram(source, spec)
    selected = bound.bind_group((0, 1), "scalar_region")
    host, _ = bound.host_graph()
    out = tmp_path / "out"
    out.mkdir()
    (out / "host.mlir").write_text(host)
    # The record checker reads final assembly and checks real ABI against placed source.
    (out / "device.mlir").write_text("""
      module {
        llvm.func @scalar_region(%input: !llvm.ptr, %output: !llvm.ptr) {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """)
    from merlin.oot.repository.hooks import load, staged_pass_names

    stages = [{"level": level, "ir": "device.mlir" if level == "llvm" else "stub.mlir"} for level in plan.levels]
    (out / "stub.mlir").write_text("module {}")
    record = {"schema": driver.COMPILE_SCHEMA, "stages": stages, "host_graph": "host.mlir",
              "abi": "merlin.c", "dispatch_lowerings": {}, "program_bindings": {},
              "passes": staged_pass_names(load(repo, plan.manifest)),
              "dispatch_groups": [{"indices": [0, 1], "symbol": "scalar_region"}]}
    file = out / "compile.json"

    def check(value):
        file.write_text(json.dumps(value))
        return driver.check_compile_record(plan, out, host_only=True, interface_text=source, design=path)

    assert check(record) == ""
    proof = json.loads((out / "program-schedule-lowering.json").read_text())
    expected = json.loads(json.dumps(asdict(selected) | {"symbol": "scalar_region"}))
    assert expected.pop("path") == []
    assert proof["groups"] == [expected]
    assert "overlapping" in check(record | {"dispatch_groups": record["dispatch_groups"] * 2})
    assert "requires consecutive" in check(record | {"dispatch_groups": [{"indices": [0, 0], "symbol": "scalar_region"}]})
    assert "invalid group members" in check(record | {"dispatch_groups": [{"indices": [False, 1], "symbol": "scalar_region"}]})
    assert "canonical singleton indices" in check(record | {"program_bindings": {"01": "scalar_region"}})
    assert "assemble the verified LLVM" in check(record | {"artifact": "forward.o"})
    assert not (out / "program-schedule-lowering.json").is_file()

    incomplete = ir.parse(source)
    entry = ir.entry_function(incomplete)
    second = outlined.dispatches(incomplete)[1].function
    extra = second.clone()
    extra.sym_name = builtin.StringAttr("third")
    incomplete.body.block.add_op(extra)
    end = entry.body.block.last_op
    tensor_type, = end.operand_types
    call = func.CallOp("third", list(end.operands), [tensor_type])
    entry.body.block.insert_op_before(call, end)
    end.operands = list(call.results)
    source = ir.print_generic(incomplete)
    assert "every placed dispatch needs a device call" in check(record)


def _byte_sum(lines):
    typ, same = "tensor<2x3xi8>", "affine_map<(d0, d1) -> (d0, d1)>"
    return ir.entry_function(ir.parse(f"""func.func @f(%a: {typ}, %b: {typ}) -> {typ} {{
      %e = tensor.empty() : {typ}
      %r = linalg.generic {{indexing_maps = [{same}, {same}, {same}], iterator_types = ["parallel", "parallel"]}}
          ins(%a, %b : {typ}, {typ}) outs(%e : {typ}) {{
        ^bb0(%x: i8, %y: i8, %o: i8):
          %lo = arith.constant -128 : i16
          %hi = arith.constant 127 : i16
          %c = arith.constant 9 : i16
          %p = arith.extsi %x : i8 to i16
          %q = arith.extsi %y : i8 to i16
          {lines}
          linalg.yield %v : i8
      }} -> {typ}
      return %r : {typ}
    }}""")).body.block


CLAMP = "%l = arith.maxsi %s, %lo : i16\n%m = arith.minsi %l, %hi : i16\n%v = arith.trunci %m : i16 to i8"


@pytest.mark.parametrize("lines, offset", [
    (f"%s = arith.addi %p, %q : i16\n{CLAMP}", 0),
    (f"%t = arith.subi %p, %c : i16\n%s = arith.addi %q, %t : i16\n{CLAMP}", -9),
    (f"%s = arith.subi %p, %q : i16\n{CLAMP}", None),
    ("%v = arith.addi %x, %y : i8", None),  # wraps
    (f"%s = arith.addi %p, %q : i16\n{CLAMP.replace('%hi :', '%c :')}", None),
    (f"%u = arith.extsi %o : i8 to i16\n%s = arith.addi %p, %u : i16\n{CLAMP}", None),
])
def test_a_saturating_sum_is_recognized_by_its_value_not_its_spelling(lines, offset):
    if offset is None:
        with pytest.raises(InterfaceError):
            recognize(_byte_sum(lines))
    else:
        assert recognize(_byte_sum(lines)) == Sum("saturating_sum", offset, (2, 3))


def test_a_sum_is_outlined_before_fusion_and_bound_in_the_layout_its_operands_share():
    """The sum's reader would absorb it, and both operands are transposed: neither may cost host work."""
    to_nchw = "linalg.transpose ins({} : tensor<1x4x5x3xi8>) outs(%e : tensor<1x3x4x5xi8>) permutation = [0, 3, 1, 2]"
    same = "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>"

    def point(inputs, out, body):
        types = ", ".join(typ for _, typ in inputs)
        return (f"linalg.generic {{indexing_maps = [{', '.join([same] * (len(inputs) + 1))}], "
                f'iterator_types = ["parallel", "parallel", "parallel", "parallel"]}} '
                f"ins({', '.join(name for name, _ in inputs)} : {types}) outs(%{out} : tensor<1x3x4x5x{out}>) "
                f"{{ {body} }} -> tensor<1x3x4x5x{out}>")

    i8, i32 = "tensor<1x3x4x5xi8>", "tensor<1x3x4x5xi32>"
    source = f"""module {{ func.func @forward(%a: tensor<1x4x5x3xi8>, %b: tensor<1x4x5x3xi8>) -> tensor<1x3x4x5xf32> {{
      %e = tensor.empty() : {i8}
      %i8 = tensor.empty() : {i8}
      %i32 = tensor.empty() : {i32}
      %f32 = tensor.empty() : tensor<1x3x4x5xf32>
      %x = {to_nchw.format("%a")}
      %y = {to_nchw.format("%b")}
      %wx = {point([("%x", i8)], "i32", "^bb0(%p: i8, %o: i32): %w = arith.extsi %p : i8 to i32 linalg.yield %w : i32")}
      %wy = {point([("%y", i8)], "i32", "^bb0(%p: i8, %o: i32): %w = arith.extsi %p : i8 to i32 linalg.yield %w : i32")}
      %s = {point([("%wx", i32), ("%wy", i32)], "i32",
                  "^bb0(%p: i32, %q: i32, %o: i32): %w = arith.addi %p, %q : i32 linalg.yield %w : i32")}
      %n = {point([("%s", i32)], "i8", "^bb0(%p: i32, %o: i8): %lo = arith.constant -128 : i32 "
                  "%hi = arith.constant 127 : i32 %l = arith.maxsi %p, %lo : i32 %m = arith.minsi %l, %hi : i32 "
                  "%w = arith.trunci %m : i32 to i8 linalg.yield %w : i8")}
      %f = {point([("%n", i8)], "f32", "^bb0(%p: i8, %o: f32): %w = arith.sitofp %p : i8 to f32 linalg.yield %w : f32")}
      return %f : tensor<1x3x4x5xf32>
    }} }}"""
    design = load_design(GEMMINI)
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design],
                             supports_region=lambda region: True, outlined=True)
    placed = PlacedProgram(lowered.text, design)
    contract, = placed.contracts()
    assert contract["elementwise"] == {"operation": "saturating_sum", "offset": 0, "shape": (1, 3, 4, 5)}
    inputs = [np.random.default_rng(seed).integers(-128, 128, (1, 4, 5, 3), dtype=np.int8) for seed in (0, 1)]
    want = np.clip(inputs[0].astype(int) + inputs[1], -128, 127).transpose(0, 3, 1, 2)
    np.testing.assert_array_equal(evaluate(placed.module, inputs)[0], want)

    placed.bind(0, "run")
    host = ir.entry_function(ir.parse(placed.host_graph()[0]))
    call = next(op for op in host.walk() if isinstance(op, func.CallOp))
    assert [tuple(value.type.get_shape()) for value in call.operands] == [(1, 4, 5, 3)] * 3


def test_a_saturating_sum_needs_room_for_the_exact_sum():
    design = load_design(GEMMINI)
    with pytest.raises(ValueError, match="holds exact signed sums"):
        replace(design, software=design.software | {
            "elementwise_mappings": {"byte_sum": {"semantics": "byte_sum", "storage": "scratchpad"}}})


@pytest.mark.parametrize("size, stride, error", [(3, 2, None), (4, 2, "cannot store"), (3, 4, "cannot store")])
def test_a_pool_is_bound_in_the_layout_the_unit_reads(size, stride, error):
    from merlin.compiler.semantic.convolution import Window2D

    design = load_design(GEMMINI)
    window = Window2D((2, 9, 8, 5), (size, size), (stride, stride), (1, 1), (1, 1, 0, 2))
    if error:
        with pytest.raises(InterfaceError, match=error):
            pool_witness(design, "byte_pool", window)
        return
    text = pool_witness(design, "byte_pool", window)
    x = np.random.default_rng(0).integers(-128, 0, window.input_shape, dtype=np.int8)
    padded = np.pad(x, ((0, 0), (1, 0), (1, 2), (0, 0)), constant_values=-128)
    want = [[padded[:, i * 2:i * 2 + 3, j * 2:j * 2 + 3].max((1, 2)) for j in range(window.output_spatial[1])]
            for i in range(window.output_spatial[0])]
    np.testing.assert_array_equal(evaluate(ir.parse(text), [x])[0], np.array(want).transpose(2, 0, 1, 3))
    placed = PlacedProgram(text, design)
    assert placed.contracts()[0]["elementwise"]["window"] == asdict(window)
    placed.bind(0, "run")
    call = next(op for op in ir.parse(placed.host_graph()[0]).walk() if isinstance(op, func.CallOp))
    assert [value.type.get_shape() for value in call.operands] == [(2, 9, 8, 5), (2, 4, 5, 5)]


def test_a_pool_captured_on_widened_integers_becomes_a_dispatch():
    design = load_design(GEMMINI)
    same = "affine_map<(n, c, y, x) -> (n, c, y, x)>"
    cast = """linalg.generic {{indexing_maps = [{0}, {0}], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
        ins({1} : tensor<{2}x{3}>) outs({4} : tensor<{2}x{5}>) {{ ^bb0(%i: {3}, %o: {5}):
          %n = arith.{6} %i : {3} to {5}
          linalg.yield %n : {5} }} -> tensor<{2}x{5}>""".format
    source = f"""module {{ func.func @forward(%x: tensor<1x2x6x6xi8>) -> tensor<1x2x3x3xi8> {{
      %e0 = tensor.empty() : tensor<1x2x6x6xi32>
      %k = tensor.empty() : tensor<3x3xi32>
      %e1 = tensor.empty() : tensor<1x2x3x3xi8>
      %low = arith.constant -2147483648 : i32
      %around = tensor.splat %low : tensor<1x2x8x8xi32>
      %start = tensor.splat %low : tensor<1x2x3x3xi32>
      %w = {cast(same, "%x", "1x2x6x6", "i8", "%e0", "i32", "extsi")}
      %pad = tensor.insert_slice %w into %around[0, 0, 1, 1] [1, 2, 6, 6] [1, 1, 1, 1]
          : tensor<1x2x6x6xi32> into tensor<1x2x8x8xi32>
      %m = linalg.generic {{indexing_maps = [affine_map<(n, c, y, x, i, j) -> (n, c, y * 2 + i, x * 2 + j)>,
          affine_map<(n, c, y, x, i, j) -> (i, j)>, affine_map<(n, c, y, x, i, j) -> (n, c, y, x)>],
          iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}}
          ins(%pad, %k : tensor<1x2x8x8xi32>, tensor<3x3xi32>) outs(%start : tensor<1x2x3x3xi32>) {{
        ^bb0(%i: i32, %u: i32, %o: i32):
          %n = arith.maxsi %i, %o : i32
          linalg.yield %n : i32 }} -> tensor<1x2x3x3xi32>
      %r = {cast(same, "%m", "1x2x3x3", "i32", "%e1", "i8", "trunci")}
      return %r : tensor<1x2x3x3xi8>
    }} }}"""
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design],
                             supports_region=lambda region: True, outlined=True)
    placed = PlacedProgram(lowered.text, design)
    assert [row["elementwise"]["operation"] for row in placed.contracts()] == ["max_pool"]
    x = np.random.default_rng(0).integers(-128, 128, (1, 2, 6, 6), dtype=np.int8)
    np.testing.assert_array_equal(evaluate(placed.module, [x])[0], evaluate(ir.parse(source), [x])[0])
