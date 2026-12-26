"""Several placed dispatches in a row become one call of a device routine, also inside of a branch."""

from pathlib import Path

import pytest
from xdsl.dialects import builtin, func, scf
from xdsl.ir import Block
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import dispatch_checks


MX = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini/spec"


@pytest.fixture(scope="module")
def spec():
    return load_design(MX)


def placed_chain(spec):
    """``x * 1.125 + 1.125``, which the ISA has an operation for each step of."""
    steps = "".join(f"""
      %{result} = linalg.generic {{indexing_maps = [affine_map<(r, c) -> (r, c)>, affine_map<(r, c) -> (r, c)>],
          iterator_types = ["parallel", "parallel"]}} ins(%{value} : tensor<17x8xbf16>) outs(%empty : tensor<17x8xbf16>) {{
        ^bb0(%lane: bf16, %unused: bf16):
          %r = arith.{step} %lane, %number : bf16
          linalg.yield %r : bf16
      }} -> tensor<17x8xbf16>""" for result, value, step in (("product", "x", "mulf"), ("sum", "product", "addf")))
    source = FrontendProgram.from_prepared_ir("chain", f"""
    func.func @forward(%x: tensor<17x8xbf16>) -> tensor<17x8xbf16> {{
      %number = arith.constant 1.125 : bf16
      %empty = tensor.empty() : tensor<17x8xbf16>{steps}
      return %sum : tensor<17x8xbf16>
    }}""")
    module = ir.parse(lower_prepared(source, [spec]).text)
    assert [row.mapping for row in outlined.dispatches(module)] == ["vpu_muls", "vpu_adds"]
    return module


def test_a_group_has_exactly_the_abi_of_its_routine(spec, tmp_path, monkeypatch):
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
    assert symbols == {}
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


def test_a_group_cannot_cross_host_work(spec):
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


def test_a_group_exports_an_intermediate_that_the_host_reads(spec):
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


def test_compile_record_independently_checks_group_coverage(spec, tmp_path):
    from dataclasses import asdict
    import json

    from merlin.contracts.io import write_design
    from merlin.oot.repository import composition, driver, scaffold

    path = write_design(spec, tmp_path / "spec")
    repo = tmp_path / "compiler"
    scaffold.create(repo, design=path, target=spec.name, flavor="xdsl", levels=None, input="merlin.placed",
                    host_compilation="merlin")
    listed = json.loads((repo / "merlin-oot.json").read_text())
    listed |= {"accepts": [*listed["accepts"], "dispatch_operation"], "isa_operations": ["vpu_muls", "vpu_adds"]}
    (repo / "merlin-oot.json").write_text(json.dumps(listed))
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
