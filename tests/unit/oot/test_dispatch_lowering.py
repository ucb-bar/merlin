import random
from pathlib import Path

import numpy as np
import pytest
from tests.assertions import raises

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify as verify_interface
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import families
from merlin.oot.grading.input import compile_case
from merlin.oot.grading.probe import Program
from merlin.oot.grading.run import inputs_for, signature
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks, manifest, scaffold
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.dispatch_checks import requirements, verify
from merlin.oot.repository.forms import forms_of, placed_program, program
from merlin.runtime.device_calls import connect
from merlin.verification import reference


def test_convolution_outline_removes_host_window_materialization():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    _, source = families.draw("conv", random.Random(5), 16)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan",
            "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(prepared, [design], plan, outlined=False)
    module = ir.parse(lowered.text)
    compute, = [op for op in module.walk() if ir.op_name(op) == "merlin_iface.conv2d"]
    assert "tensor.concat" not in lowered.text and "tensor.insert_slice" not in lowered.text
    assert all(len(value.type.get_shape()) == 4 for value in compute.operands)
    inputs = inputs_for(signature(source), 17, 0)
    for actual, expected in zip(reference.evaluate(module, inputs),
                                reference.evaluate(prepared.module, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)
    del compute.attributes["stride"]
    with raises(InterfaceError, contains="stride"):
        verify_interface(module)


def test_basic_placement_admits_direct_convolution_without_enabling_optional_passes(tmp_path, monkeypatch):
    design = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    repo = tmp_path / "oot"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=None, design=design, input=manifest.PLACED,
                    dispatch_schedules=("direct_convolution",))
    chain = resolve(repo)
    _, source = families.draw("conv", random.Random(5), 16)
    program = Program("forward", source, {}, "conv", design=design)
    config = repo / hooks.PLAN
    config.write_text('{"schema":"merlin.plan"}')
    inputs = tmp_path / "input.mlir"
    out = tmp_path / "out"
    monkeypatch.setenv("MERLIN_COMPILER_PROFILE", "framework")

    def invoke(*_args):
        assert 'schedule = "direct_convolution"' in inputs.read_text()
        return "stop after examining compiler input"

    assert compile_case(invoke, (), repo, chain, program, inputs, out, 1, None) == "stop after examining compiler input"
    config.write_text('{"schema":"merlin.plan","transforms":[{"pass":"layout.propagate"}]}')
    for profile in ("framework", "dispatch"):
        monkeypatch.setenv("MERLIN_COMPILER_PROFILE", profile)
        problem = compile_case(invoke, (), repo, chain, program, inputs, out, 1, None)
        assert "excludes optional shared library passes" in problem


@pytest.mark.parametrize("boundary", ["structured", "outlined"])
def test_structured_window_preserves_values_and_required_commands(boundary):
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = families.conv_program({"c": 16, "f": 19, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan",
            "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    legacy = lower_prepared(prepared, [design], plan, outlined=False)
    structured = lower_prepared(prepared, [design], plan, **{boundary: True})
    old_contracts, new_contracts = {}, {}
    assert requirements(legacy.text, contracts=old_contracts) == requirements(structured.text, contracts=new_contracts)
    assert old_contracts == new_contracts
    module = ir.parse(structured.text)
    if boundary == "outlined":
        from merlin.compiler.placement import outlined

        assert "merlin_iface" not in structured.text
        dispatch, = outlined.dispatches(module)
        compute, = [op for op in dispatch.block.ops if op.name == "linalg.generic"]
        verify_boundary = outlined.verify
        _check_host_bindings(structured.text, design)
    else:
        raw = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"], input=manifest.IFACE)
        raw["dispatch_schedules"] = ["direct_convolution"]
        refused, = hooks.refused_dispatches(manifest.parse(raw), structured.text)
        assert refused["body"] == "structured"
        raw["structured_dispatches"] = True
        assert not hooks.refused_dispatches(manifest.parse(raw), structured.text)
        dispatch, = [op for op in module.walk() if ir.op_name(op) == "merlin_iface.dispatch"]
        compute, = [op for op in dispatch.walk() if op.name == "linalg.generic"]
        verify_boundary = verify_interface
    assert "merlin_iface.conv2d" not in structured.text and "tensor.concat" not in structured.text
    inputs = inputs_for(signature(source), 17, 0)
    for actual, expected in zip(reference.evaluate(module, inputs),
                                reference.evaluate(prepared.module, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)

    from xdsl.dialects.builtin import ArrayAttr

    image_map, weight_map, output_map = compute.indexing_maps
    compute.properties["indexing_maps"] = ArrayAttr([weight_map, image_map, output_map])
    with raises(InterfaceError, contains="window body disagrees"):
        verify_boundary(module)


@pytest.mark.parametrize("form", ["dispatch", "dispatch_batched", "dispatch_shared_scale", "dispatch_bias_relu_scale"])
def test_placed_probe_preserves_dispatch_form_and_reference(form):
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    original = program(form, 3, 4, 5, unit=design.name, batch=3, scale=0.5)
    placed = placed_program(form, 3, 4, 5, design=design, batch=3, scale=0.5)
    assert "merlin_iface" not in placed
    assert forms_of(placed)[0]["form"] == form
    _check_host_bindings(placed, design)
    inputs = inputs_for(signature(placed), 17, 0)
    for actual, golden in zip(reference.evaluate(ir.parse(placed), inputs),
                              reference.evaluate(ir.parse(original), inputs), strict=True):
        np.testing.assert_array_equal(actual, golden)


def _check_host_bindings(source, design):
    from xdsl.dialects import bufferization, memref

    checked = PlacedProgram(source, design)
    module = ir.parse(source)
    rows = checked.contracts()
    binding = connect(module, rows, {0: "device"})
    expected = {str(index): "device" for index in requirements(source)}
    assert binding == expected
    checked.bind(0, "device")
    host, bindings = checked.host_graph()
    assert bindings == expected
    assert host == ir.print_generic(module)
    ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef)).verify()


def test_grading_binds_executed_dispatch_to_saved_program_schedule(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json

    from merlin.compiler.schedule import program as schedule
    from merlin.oot.grading import dispatch_commands, dispatch_trace, panel, rtlchecks

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = placed_program("dispatch_shared_scale", 3, 4, 5, design=design)
    lowered = schedule.build(ir.parse(source))
    (tmp_path / "input.interface.mlir").write_text(source)
    (tmp_path / f"input.{schedule.FILENAME}").write_text(lowered.text)
    rows = [{"index": 0, "symbol": "device"}]
    (tmp_path / "dispatch-lowering.json").write_text(json.dumps(rows))
    monkeypatch.setattr(rtlchecks, "protocol_for", lambda *args: object())
    monkeypatch.setattr(dispatch_trace, "replay", lambda *args, **kwargs: (("device", (), ()),))
    monkeypatch.setattr(dispatch_commands, "verify", lambda *args: {"commands": 5})
    outcome = SimpleNamespace(sha256="a" * 64)
    evidence = panel._require_dispatch(outcome, tmp_path, rows, tools=None, spec=design, design=None,
                                       timeout=1, scope={})
    step, = (step for step in lowered.record()["steps"] if "callee" in step)
    assert evidence["program_schedule_sha256"] == lowered.sha256
    assert evidence["observed_steps"] == [step["operation"]]


def test_checked_dispatch_abi_refuses_packed_input_dead_output_and_missing_command():
    needed = requirements(program("dispatch_scale", 3, 5, 7, unit="gemmini"))
    host = """module {
      func.func private @run(memref<3x5xi8>, memref<5x7xi8>, memref<3x7xi8>)
      func.func @forward(%lhs: tensor<3x5xi8>, %rhs: tensor<5x7xi8>) -> tensor<3x7xi8> {
        %a = bufferization.to_buffer %lhs read_only : tensor<3x5xi8> to memref<3x5xi8>
        %b = bufferization.to_buffer %rhs read_only : tensor<5x7xi8> to memref<5x7xi8>
        %c = memref.alloc() : memref<3x7xi8>
        %unused = memref.alloc() : memref<3x7xi8>
        %wrong_input = memref.alloc() : memref<3x5xi8>
        func.call @run(%a, %b, %c) : (memref<3x5xi8>, memref<5x7xi8>, memref<3x7xi8>) -> ()
        %out = bufferization.to_tensor %c restrict writable : memref<3x7xi8> to tensor<3x7xi8>
        return %out : tensor<3x7xi8>
      }
    }"""
    device = """module {
      llvm.func @run(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 3, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }"""
    receipt = {"dispatch_lowerings": {"0": "run"}}
    assert verify(needed, host, receipt, device)[0]["scaled"]
    with raises(ValueError, contains="dispatch_lowerings"):
        verify(needed, host, {}, device)
    with raises(ValueError, contains="does not use interface argument"):
        verify(needed, host.replace("@run(%a, %b", "@run(%wrong_input, %b"), receipt, device)
    with raises(ValueError, contains="live device output"):
        verify(needed, host.replace("to_tensor %c", "to_tensor %unused"), receipt, device)
    with raises(ValueError, contains="no device command"):
        verify(needed, host, receipt, device.replace(".insn r 0x7b, 3, 3, x0, x0, x0", "nop"))


def test_command_replay_attributes_tail_calls_to_the_dispatch_that_owns_them():
    from merlin.oot.grading.dispatch_trace import _calls

    def retired(pc, word, effect=""):
        return f"core 0: 3 0x{pc:x} (0x{word:x}) {effect}"

    trace = [
        retired(0xf0, 0x13, "x2 0x1000"),
        retired(0xf4, 0x13, "x 10 0x2000"),
        retired(0xf8, 0x23, "mem 0x1000 0x3000"),
        retired(0x100, 0x13),
        retired(0x104, 0x6f, "x1 0x108"),
        retired(0x200, 0x6f),
        retired(0x300, 0x5007b),
        retired(0x304, 0x0330000f),
        retired(0x308, 0x8067),
        retired(0x108, 0x13),
        retired(0x10c, 0x5007b),
        retired(0x110, 0x13),
    ]
    calls = _calls(trace, 0x100, 0x110, {0x200: "wrapper", 0x300: "worker"}, {"wrapper": 9, "worker": 2})
    (symbol, arguments, events), = calls
    assert symbol == "wrapper"
    assert arguments == [0x2000, 0, 0, 0, 0, 0, 0, 0, 0x3000]
    assert events == [(0x300, 0x5007b, 0x2000, 0), (0x304, None, 0, 0)]
    assert _calls(trace, 0x104, 0x108, {0x200: "wrapper"}, {"wrapper": 9}) == calls


def test_runtime_command_evidence_refuses_reordered_and_repeated_symbols():
    from merlin.oot.grading.dispatch_trace import _bind_invocations

    a, b = ("a", [], []), ("b", [], [])
    assert list(_bind_invocations([a, b], ["a", "b"])) == ["a", "b"]
    for calls in ([b, a], [a, b, a], [a], [a, a]):
        with raises(ValueError, contains="order or multiplicity"):
            _bind_invocations(calls, ["a", "b"])


def test_runtime_command_evidence_monitors_untaken_calls():
    from merlin.oot.grading.dispatch_trace import _bind_invocations

    taken, other = ("a", [], []), ("b", [], [])
    assert list(_bind_invocations([taken], ["a", "b"], expected=["a"])) == ["a"]
    assert _bind_invocations([], ["a", "b"], expected=[]) == {}
    for calls, expected in (([taken, other], ["a"]), ([other], []), ([], ["a"])):
        with raises(ValueError, contains="order or multiplicity"):
            _bind_invocations(calls, ["a", "b"], expected=expected)


def test_raw_projection_command_proof_checks_the_source_of_each_stored_row():
    from merlin.contracts.isa.encoding import encode, encode_payload
    from merlin.oot.grading import dispatch_commands, rtlchecks

    path = Path(__file__).resolve().parents[3] / "examples/designs/gemmini"
    design = load_design(path / "spec")
    protocol = rtlchecks.protocol_for(design.name, path)
    instructions = {row["id"]: row for row in design.isa["instructions"]}
    contracts = {}
    source = placed_program("dispatch_shared", 1, 4, 3, design=design)
    inputs, outputs, *_ = requirements(source, contracts=contracts)[0]

    def describe(values):
        return [{"element": str(typ.element_type), "shape": list(typ.get_shape())} for typ, *_ in values]

    def event(command, kind, **values):
        instruction = instructions[command]
        payload = next(row for row in instruction["payloads"] if row["name"] == kind)
        fields = {r["register"]: {f["name"]: values.get(f["name"], f.get("minimum", 0)) for f in r["fields"]}
                  for r in payload["registers"]}
        selector = payload.get("selector")
        if selector:
            fields[selector["register"]][selector["field"]] = selector["value"]
        data = encode_payload(instruction, kind, fields)
        word = encode(instructions.values(), command, {
            f["name"]: int(f["name"] in ("xs1", "xs2")) for f in instruction["operands"]
        })
        return 0, word, data["rs1"], data["rs2"]

    first, second, weight, output0, output1 = arguments = [0x100, 0x200, 0x300, 0x400, 0x500]
    events = [
        event("CONFIG", "execute", dataflow=1, a_stride=1, c_stride=1),
        event("CONFIG", "load", state=0, host_stride_bytes=4),
        event("CONFIG", "load", state=1, host_stride_bytes=3),
        event("CONFIG", "store", host_stride_bytes=12),
        event("MVIN", "move_in", host_address=first, destination_row=0, destination_rows=1, destination_columns=4),
        event("MVIN", "move_in", host_address=second, destination_row=1, destination_rows=1, destination_columns=4),
        event("MVIN2", "move_in", host_address=weight, destination_row=16, destination_rows=4, destination_columns=3),
        event("PRELOAD", "preload", preload_row=16, preload_rows=4, preload_columns=3,
              destination_is_accumulator=1, destination_rows=2, destination_columns=3),
        event("COMPUTE_PRELOADED", "compute", a_rows=2, a_columns=4, b_garbage=1),
        event("MVOUT", "mvout", host_address=output0, source_row=0, source_rows=1, source_columns=3,
              source_read_full=1, source_is_accumulator=1),
        event("MVOUT", "mvout", host_address=output1, source_row=1, source_rows=1, source_columns=3,
              source_read_full=1, source_is_accumulator=1),
        (0, None, 0, 0),
    ]
    row = {"inputs": describe(inputs), "outputs": describe(outputs)}
    assert dispatch_commands.verify(design, protocol, row, contracts[0], arguments, events)["reused_weight_loads"] == 1
    for alias in (weight + 1, output0 + 4):
        with raises(ValueError, contains="output overlaps another ABI buffer"):
            dispatch_commands.verify(design, protocol, row, contracts[0], [*arguments[:-1], alias], events)
    events[-2] = event("MVOUT", "mvout", host_address=output1, source_row=0, source_rows=1, source_columns=3,
                       source_read_full=1, source_is_accumulator=1)
    with raises(ValueError, contains="wrong accumulator row"):
        dispatch_commands.verify(design, protocol, row, contracts[0], arguments, events)


def test_runtime_command_evidence_preserves_loop_occurrences():
    from merlin.oot.grading.dispatch_trace import _bind_invocations

    first, other, last = ("a", [1], []), ("b", [2], []), ("a", [3], [])
    actual = _bind_invocations([first, other, last], ["a", "b"], expected=["a", "b", "a"], ordered=True)
    assert actual == (first, other, last)
    with raises(ValueError, contains="order or multiplicity"):
        _bind_invocations([first, last, other], ["a", "b"], expected=["a", "b", "a"], ordered=True)


def test_functional_precheck_ignores_compute_outside_the_measured_call():
    from merlin.oot.grading.dispatch_trace import _executed_compute

    def retired(pc, word):
        return f"core 0: 3 0x{pc:x} (0x{word:x})"

    scope = {"begin_pc": 0x100, "end_pc": 0x108}
    compute = [(0xFE00007F, 0x0800007B)]
    trace = [retired(0xf0, 0x0800007b), retired(0x100, 0x13), retired(0x104, 0x13), retired(0x108, 0x13)]
    assert not _executed_compute(trace, scope, compute)
    trace[2] = retired(0x104, 0x0800007b)
    assert _executed_compute(trace, scope, compute)
