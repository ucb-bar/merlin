import json
import random
from pathlib import Path

import numpy as np
import pytest
from tests.assertions import raises
from xdsl.dialects.builtin import DictionaryAttr

from merlin.common.digest import canonical_sha256
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.grading import families
from merlin.oot.grading.input import compile_case
from merlin.oot.grading.probe import Program
from merlin.oot.grading.run import inputs_for, signature
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks, manifest, scaffold
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.dispatch_checks import requirements, verify
from merlin.oot.repository.forms import forms_of, placed_program
from merlin.runtime.device_calls import connect
from merlin.verification import reference


def test_shared_dispatch_proof_keeps_readout_and_retention_separate(tmp_path):
    from merlin.oot.grading.panel import _dispatch_rows

    raw = {"scaled": False, "retained": True}
    scaled = {"scaled": True, "retained": False}
    path = tmp_path / "dispatch-lowering.json"
    path.write_text(json.dumps([raw, scaled]))
    assert _dispatch_rows(tmp_path, "shared", 1) == [raw, scaled]
    with raises(ValueError, contains="2 checked shared"):
        _dispatch_rows(tmp_path, "shared", 2)
    with raises(ValueError, contains="checked shared_scaled"):
        _dispatch_rows(tmp_path, "shared_scaled", 1)


def test_convolution_outline_removes_host_window_materialization():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    _, source = families.draw("conv", random.Random(5), 16)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan",
            "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(prepared, [design], plan)
    module = ir.parse(lowered.text)
    dispatch, = outlined.dispatches(module)
    host = {op.name for op in ir.entry_function(module).walk()}
    assert not host & {"tensor.concat", "tensor.insert_slice"}
    assert all(len(value.type.get_shape()) == 4 for value in dispatch.call.operands)
    inputs = inputs_for(signature(source), 17, 0)
    for actual, expected in zip(reference.evaluate(module, inputs),
                                reference.evaluate(prepared.module, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)
    window = {key: value for key, value in dispatch.attributes["window"].data.items() if key != "stride"}
    dispatch.function.attributes[outlined.PLACEMENT] = DictionaryAttr(
        {**dispatch.attributes, "window": DictionaryAttr(window)})
    with raises(InterfaceError, contains="stride"):
        outlined.verify(module)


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


def test_placed_window_preserves_values_and_required_commands():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = families.conv_program({"c": 16, "f": 19, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan",
            "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    text = lower_prepared(prepared, [design], plan).text
    contracts = {}
    (inputs, outputs, schedule, scaled, retained), = requirements(text, contracts=contracts).values()
    assert [(str(typ), *row) for typ, *row in inputs] == [
        ("tensor<1x16x7x9xi8>", (0, 2, 3, 1), 0), ("tensor<19x16x3x3xi8>", (2, 3, 1, 0), 1)]
    assert [(str(typ), *row) for typ, *row in outputs] == [("tensor<20x19xi32>", None, None)]
    assert (schedule, scaled, retained) == ("direct_convolution", False, False)
    assert contracts == {0: {
        "mapping": "matmul", "retained_port": None, "readouts": [{"scale": None, "relu": False}],
        "window": {"input_shape": (1, 7, 9, 16), "kernel": (3, 3), "stride": (2, 2), "dilation": (1, 1),
                   "padding": (1, 1, 1, 1)}}}
    raw = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"], input=manifest.PLACED)
    refused, = hooks.refused_dispatches(manifest.parse(raw), text)
    assert refused["schedule"] == "direct_convolution"
    raw["dispatch_schedules"] = ["direct_convolution"]
    assert not hooks.refused_dispatches(manifest.parse(raw), text)
    module = ir.parse(text)
    dispatch, = outlined.dispatches(module)
    compute, = [op for op in dispatch.block.ops if op.name == "linalg.generic"]
    _check_host_bindings(text, design)
    assert "tensor.concat" not in text
    inputs = inputs_for(signature(source), 17, 0)
    for actual, expected in zip(reference.evaluate(module, inputs),
                                reference.evaluate(prepared.module, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)

    from xdsl.dialects.builtin import ArrayAttr

    image_map, weight_map, output_map = compute.indexing_maps
    compute.properties["indexing_maps"] = ArrayAttr([weight_map, image_map, output_map])
    with raises(InterfaceError, contains="window body disagrees"):
        outlined.verify(module)


@pytest.mark.parametrize("form", ["dispatch", "dispatch_batched", "dispatch_shared_scale", "dispatch_bias_relu_scale"])
def test_placed_probe_preserves_dispatch_form_and_reference(form):
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    placed = placed_program(form, 3, 4, 5, design=design, batch=3, scale=0.5)
    assert forms_of(placed)[0]["form"] == form
    _check_host_bindings(placed, design)
    inputs = inputs_for(signature(placed), 17, 0)
    *lefts, right = [value.astype(np.int32) for value in (inputs[:-1] if "bias" in form else inputs)]
    bias = inputs[-1] if "bias" in form else 0
    for actual, left in zip(reference.evaluate(ir.parse(placed), inputs), lefts, strict=True):
        golden = left @ right + bias
        if "relu" in form:
            golden = np.maximum(golden, 0)
        if "scale" in form:
            golden = np.clip(np.round(golden.astype(np.float32) * np.float32(0.5)), -128, 127).astype(np.int8)
        assert actual.dtype == golden.dtype
        np.testing.assert_array_equal(actual, golden)


def test_factors_per_output_group_are_their_own_form():
    from merlin.oot.repository.forms import accepts_form, region_form

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    placed = placed_program("dispatch_bias_relu_scales", 3, 4, 40, design=design, scale=0.5)
    assert forms_of(placed)[0]["form"] == "dispatch_bias_relu_scales"
    assert forms_of(placed_program("dispatch_scales", 3, 4, 16, design=design, scale=0.5))[0]["form"] == "dispatch_scale"
    _check_host_bindings(placed, design)
    inputs = inputs_for(signature(placed), 17, 0)
    lhs, rhs, bias = (value.astype(np.int32) for value in inputs)
    factors = np.repeat(np.float32([0.5, 0.5625, 0.625]), 16)[:40]
    expected = np.clip(np.round(np.maximum(lhs @ rhs + bias, 0).astype(np.float32) * factors), -128, 127)
    np.testing.assert_array_equal(reference.evaluate(ir.parse(placed), inputs)[0], expected.astype(np.int8))
    assert accepts_form(("dispatch_bias_scales",), "dispatch_bias_scale")
    assert not accepts_form(("dispatch_bias_scale",), "dispatch_bias_scales")
    window = {"direct_convolution": {}, "bias_argument": 2}
    assert region_form({"parameters": {**window, "scale": 1.0}}) == "dispatch_bias_scale"
    assert region_form({"parameters": {**window, "scale": 0.5}}) == "dispatch_bias_scales"
    assert region_form({"parameters": {**window, "scale": 1.0, "relu": True}}) == "dispatch_bias_relu_scales"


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

    from merlin.compiler.schedule import program as schedule
    from merlin.oot.grading import dispatch_commands, dispatch_trace, panel

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = placed_program("dispatch_shared_scale", 3, 4, 5, design=design)
    lowered = schedule.build(ir.parse(source))
    (tmp_path / "input.interface.mlir").write_text(source)
    (tmp_path / f"input.{schedule.FILENAME}").write_text(lowered.text)
    rows = [{"index": 0, "symbol": "device"}]
    (tmp_path / "dispatch-lowering.json").write_text(json.dumps(rows))
    monkeypatch.setattr(dispatch_trace, "replay", lambda *args, **kwargs: (("device", (), ()),))
    monkeypatch.setattr(dispatch_commands, "verify", lambda *args, **kwargs: {"commands": 5})
    outcome = SimpleNamespace(sha256="a" * 64)
    evidence = panel._require_dispatch(outcome, tmp_path, rows, tools=None, spec=design, design=None,
                                       timeout=1, scope={})
    step, = (step for step in lowered.record()["steps"] if "callee" in step)
    assert evidence["streams"] == [{"symbol": "device", "arguments": [],
                                    "ordered_pc_word_operands_sha256": canonical_sha256([])}]
    assert evidence["program_schedule_sha256"] == lowered.sha256
    assert evidence["observed_steps"] == [step["operation"]]


def test_checked_dispatch_abi_refuses_packed_input_dead_output_and_missing_command():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    needed = requirements(placed_program("dispatch_scale", 3, 5, 7, design=design))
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
    with pytest.raises(ValueError, match="padding constant"):
        _calls(trace, 0x100, 0x110, {0x200: "wrapper"}, {"wrapper": 9}, protected=((0x1000, 0x1010),))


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


def _event(design):
    """Encode one accelerator command as the trace records it."""
    from merlin.contracts.isa.encoding import encode, encode_payload

    instructions = {row["id"]: row for row in design.isa["instructions"]}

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

    return event


#: The address that names no tile sets every one of these bits.
NO_B = dict(b_row=(1 << 14) - 1, b_garbage=1, b_read_full=1, b_accumulate=1, b_is_accumulator=1)


def test_command_proof_checks_the_gain_of_each_stored_column_group():
    import struct

    from merlin.oot.grading import dispatch_commands

    path = Path(__file__).resolve().parents[3] / "examples/designs/gemmini"
    design = load_design(path / "spec")
    event = _event(design)
    image, weight, output = arguments = [0x100, 0x200, 0x300]
    row = {"inputs": [{"element": "i8", "shape": [1, 1]}, {"element": "i8", "shape": [1, 32]}],
           "outputs": [{"element": "i8", "shape": [1, 32]}]}

    def verify(gains, columns=16):
        contract = {"mapping": "matmul", "window": None, "retained_port": None,
                    "readouts": [{"scale": {"columns": columns, "values": [0.5, 0.25]}, "relu": True}]}
        events = [event("CONFIG", "execute", dataflow=1, a_stride=1, c_stride=1),
                  event("CONFIG", "load", state=0, block_stride=16, host_stride_bytes=32),
                  event("MVIN", "move_in", host_address=image, destination_row=0, destination_rows=1,
                        destination_columns=1)]
        for tile, gain in enumerate(gains):
            events += [
                event("MVIN", "move_in", host_address=weight + 16 * tile, destination_row=16, destination_rows=1,
                      destination_columns=16),
                event("PRELOAD", "preload", preload_row=16, preload_rows=1, preload_columns=16,
                      destination_is_accumulator=1, destination_row=tile, destination_rows=1, destination_columns=16),
                event("COMPUTE_PRELOADED", "compute", a_rows=1, a_columns=1, **NO_B),
                event("CONFIG", "store", host_stride_bytes=32, activation=1,
                      accumulator_scale_bits=struct.unpack("<I", struct.pack("<f", gain))[0]),
                event("MVOUT", "mvout", host_address=output + 16 * tile, source_row=tile, source_rows=1,
                      source_columns=16, source_is_accumulator=1),
            ]
        return dispatch_commands.verify(design, row, contract, arguments, [*events, (0, None, 0, 0)])

    assert verify([0.5, 0.25])["stores"] == 2
    with raises(ValueError, contains="wrong readout gain"):
        verify([0.5, 0.5])
    with raises(ValueError, contains="columns with different gains"):
        verify([0.5, 0.25], columns=8)


def test_sum_command_proof_checks_every_byte_and_refuses_racing_loads():
    from merlin.compiler.interface.elementwise import sum_witness
    from merlin.oot.grading import dispatch_commands

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    event, fence, one = _event(design), (0, None, 0, 0), 0x3F800000
    row = {"inputs": [{"element": "i8", "shape": [2, 16]}] * 2, "outputs": [{"element": "i8", "shape": [2, 16]}]}
    a, b, output = arguments = [0x100, 0x200, 0x300]

    def verify(offset=0, waits=True, second=b, adds=1, relu=0, columns=16, requested=False):
        contracts = {}
        requirements(sum_witness(design, "byte_sum", (2, 16), offset, relu=requested), contracts=contracts)

        def load(address, accumulate, **setting):
            return [event("CONFIG", "load", **{"host_stride_bytes": 16, "block_stride": 16, "shrink": 1, "scale_bits": one, **setting}),
                    event("MVIN", "move_in", host_address=address, destination_row=0, destination_rows=2,
                          destination_columns=16, destination_is_accumulator=1, destination_accumulate=accumulate)]

        events = load(0x900, 0, host_stride_bytes=0, shrink=0) if offset else load(a, 0)
        events += [fence] * waits + (load(a, 1) if offset else []) + load(second, adds)
        events += [event("CONFIG", "store", host_stride_bytes=16, activation=relu, accumulator_scale_bits=one),
                   event("MVOUT", "mvout", host_address=output, source_row=0, source_rows=2, source_columns=columns,
                         source_is_accumulator=1)]
        return dispatch_commands.verify(design, row, contracts[0], arguments, [*events, fence])

    summary = verify()
    ports = summary.pop("transfers")
    assert summary.pop("synchronization")["minimum_in_scope"] == 2
    assert ports["input_0"] == ports["input_1"]
    assert ports["input_0"]["unique_bytes"] == ports["output"]["bytes"] == 32
    assert summary == {"loads": 2, "stores": 1, "fences": 2}
    assert verify(offset=-128)["loads"] == 3
    assert verify(requested=True, relu=1)["stores"] == 1
    for change, message in ((dict(waits=False), "may still be running"),
                            (dict(requested=True), "readout activation"),
                            (dict(offset=5, waits=False), "may still be running"),
                            (dict(second=a), "does not hold its operands"), (dict(second=0x900), "outside the admitted"),
                            (dict(adds=0), "without a computed result"), (dict(relu=1), "readout activation"),
                            (dict(columns=8), "do not cover")):
        with raises(ValueError, contains=message):
            verify(**change)


def test_pool_command_proof_checks_every_window_and_keeps_a_store_in_one_bank():
    from merlin.compiler.interface.elementwise import pool_witness
    from merlin.compiler.semantic.convolution import Window2D
    from merlin.oot.grading import dispatch_commands

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    event, one = _event(design), 0x3F800000
    contracts = {}
    # A 2x2 image under a 2x2 window with one row of padding on top: outputs read the border and both image rows.
    requirements(pool_witness(design, "byte_pool", Window2D((1, 2, 2, 16), (2, 2), (1, 1), (1, 1), (1, 0, 0, 0))),
                 contracts=contracts)
    row = {"inputs": [{"element": "i8", "shape": [1, 2, 2, 16]}], "outputs": [{"element": "i8", "shape": [1, 2, 1, 16]}]}
    arguments = [0x100, 0x200]

    def verify(base=0, border=0, image=0x100, window=(2, 1), upper=0, out_rows=2):
        def load(at, address, rows, **setting):
            return [event("CONFIG", "load", **{"host_stride_bytes": 16, "block_stride": 16, "shrink": 1, "scale_bits": one, **setting}),
                    event("MVIN", "move_in", host_address=address, destination_row=base + at, destination_rows=rows,
                          destination_columns=16, destination_is_accumulator=1)]

        size, stride = window
        events = [*load(border, 0x900, 2, host_stride_bytes=0, shrink=0), *load(2, image, 4),
                  event("CONFIG", "store", host_stride_bytes=16, accumulator_scale_bits=one, pool_size=size,
                        pool_stride=stride, upper_padding=upper, pool_out_dim=1, pool_out_rows=out_rows,
                        pool_out_columns=1, out_rows=3, out_columns=2),
                  event("MVOUT", "mvout", host_address=0x200, source_row=base, source_rows=1, source_columns=16,
                        source_is_accumulator=1), (0, None, 0, 0)]
        return dispatch_commands.verify(design, row, contracts[0], arguments, events)

    summary = verify()
    assert summary == verify(base=512)
    ports = summary.pop("transfers")
    assert summary.pop("synchronization")["minimum_in_scope"] == 1
    assert ports["auxiliary"]["repeated_bytes"] == 64
    assert ports["auxiliary"]["source_bytes_before_broadcast"] == 64
    assert ports["input_0"]["unique_bytes"] == 64
    assert ports["output"]["commands_by_bytes"] == {"32": 1}
    assert summary == {"loads": 2, "stores": 1, "fences": 1}
    for change, message in ((dict(base=508), "past the 512 it waits for"), (dict(border=10), "does not hold its operands"),
                            (dict(image=0x110), "outside the admitted"), (dict(window=(1, 1)), "does not hold its operands"),
                            (dict(upper=1), "zero padding differs"), (dict(out_rows=1), "do not cover")):
        with raises(ValueError, contains=message):
            verify(**change)


def test_raw_projection_command_proof_checks_the_source_of_each_stored_row():
    from merlin.oot.grading import dispatch_commands

    path = Path(__file__).resolve().parents[3] / "examples/designs/gemmini"
    design = load_design(path / "spec")
    contracts = {}
    source = placed_program("dispatch_shared", 1, 4, 3, design=design)
    inputs, outputs, *_ = requirements(source, contracts=contracts)[0]

    def describe(values):
        return [{"element": str(typ.element_type), "shape": list(typ.get_shape())} for typ, *_ in values]

    event = _event(design)
    first, second, weight, output0, output1 = arguments = [0x100, 0x200, 0x300, 0x400, 0x500]
    events = [
        event("CONFIG", "execute", dataflow=1, a_stride=1, c_stride=1),
        event("CONFIG", "load", state=0, block_stride=16, host_stride_bytes=4),
        event("CONFIG", "load", state=1, block_stride=16, host_stride_bytes=3),
        event("CONFIG", "store", host_stride_bytes=12),
        event("MVIN", "move_in", host_address=first, destination_row=0, destination_rows=1, destination_columns=4),
        event("MVIN", "move_in", host_address=second, destination_row=1, destination_rows=1, destination_columns=4),
        event("MVIN2", "move_in", host_address=weight, destination_row=16, destination_rows=4, destination_columns=3),
        event("PRELOAD", "preload", preload_row=16, preload_rows=4, preload_columns=3,
              destination_is_accumulator=1, destination_rows=2, destination_columns=3),
        event("COMPUTE_PRELOADED", "compute", a_rows=2, a_columns=4, **NO_B),
        event("MVOUT", "mvout", host_address=output0, source_row=0, source_rows=1, source_columns=3,
              source_read_full=1, source_is_accumulator=1),
        event("MVOUT", "mvout", host_address=output1, source_row=1, source_rows=1, source_columns=3,
              source_read_full=1, source_is_accumulator=1),
        (0, None, 0, 0),
    ]
    row = {"inputs": describe(inputs), "outputs": describe(outputs)}
    assert dispatch_commands.verify(design, row, contracts[0], arguments, events)["reused_weight_loads"] == 1
    for alias in (weight + 1, output0 + 4):
        with raises(ValueError, contains="output overlaps another ABI buffer"):
            dispatch_commands.verify(design, row, contracts[0], [*arguments[:-1], alias], events)
    events[-2] = event("MVOUT", "mvout", host_address=output1, source_row=0, source_rows=1, source_columns=3,
                       source_read_full=1, source_is_accumulator=1)
    with raises(ValueError, contains="wrong input row"):
        dispatch_commands.verify(design, row, contracts[0], arguments, events)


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


def test_transfer_probes_use_operand_width_and_geometry():
    from copy import deepcopy

    from merlin.oot.grading.panel import transfer_probes

    spec = deepcopy(load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"))
    shapes = {"tiny": [1, 17, 16], "short": [1, 64, 16], "long": [1, 2048, 17], "tail": [1, 65, 16],
              "right": [1, 16, 65], "larger": [32, 65, 16]}
    panel = {"target": spec.name, "selected_cases": list(shapes),
             "cases": {k: {"mapping": "matmul", "shape_mkn": shape} for k, shape in shapes.items()}}
    assert transfer_probes(panel, spec) == ["long", "right", "tail"]
    spec.software["transfers"]["dma"]["load"]["max_row_bytes"] = 32
    assert transfer_probes(panel, spec) == ["long", "right", "short", "tail"]
    spec.numerics["formats"]["operand"]["bits"] = 16
    assert transfer_probes(panel, spec) == ["long", "right", "short", "tiny"]
    spec.software["transfers"]["dma"]["load"]["max_row_bytes"] = 1
    with raises(ValueError, contains="cannot hold"):
        transfer_probes(panel, spec)
    spec.software["transfers"]["dma"]["load"]["max_row_bytes"] = 8192
    with raises(ValueError, contains="no selected dense shape"):
        transfer_probes(panel, spec)


def test_executed_transfer_width_uses_live_registers_and_configuration():
    from merlin.oot.grading.dispatch_trace import _executed_compute, transfer_checker

    spec = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    event = _event(spec)

    def issue(pc, command):
        _, word, a, b = command
        word |= (5 << 15) | (6 << 20)
        return [f"core 0: 3 0x{pc:x} (0x13) x5 0x{a:x}",
                f"core 0: 3 0x{pc + 4:x} (0x13) x6 0x{b:x}",
                f"core 0: 3 0x{pc + 8:x} (0x{word:x})"]

    def load(count):
        return issue(0x110, event("MVIN", "move_in", host_address=0x400, destination_row=0,
                                  destination_rows=1, destination_columns=count))

    scope = {"begin_pc": 0x100, "end_pc": 0x120}
    config = issue(0x100, event("CONFIG", "load", state=0, block_stride=16, host_stride_bytes=112))
    end = ["core 0: 3 0x120 (0x13)"]
    evidence = {}
    _executed_compute(config + load(64) + end + load(112), scope, [], check=transfer_checker(spec, evidence))
    assert evidence == {"load": {"commands": 1, "max_row_bytes": 64}}
    with raises(ValueError, contains="moves 112 bytes in one row"):
        _executed_compute(config + load(112) + end, scope, [], check=transfer_checker(spec, {}))

    evidence = {}  # a scaled store is a transfer as well, of numbers with fewer bits
    config = issue(0x100, event("CONFIG", "store", host_stride_bytes=16, accumulator_scale_bits=0x3F800000))
    for full in (0, 1):
        store = issue(0x110, event("MVOUT", "mvout", host_address=0x400, source_is_accumulator=1, source_read_full=full,
                                   source_rows=1, source_columns=16))
        _executed_compute(config + store + end, scope, [], check=transfer_checker(spec, evidence))
        assert evidence == {"store": {"commands": 1 + full, "max_row_bytes": 64 if full else 16}}

def test_window_exports_the_same_product_abi_as_dense():
    from xdsl.dialects import func
    from xdsl.dialects.builtin import TensorType, i8, i32
    from xdsl.ir import Block, Region
    from merlin.compiler.interface import structured
    from merlin.contracts.numerics.readout import GroupedScale

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = families.conv_program({"c": 16, "f": 32, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    program = PlacedProgram(lower_prepared(prepared, [design], plan).text, design)
    dispatch, = program.dispatches
    assert program.contracts()[0]["projections"][0]["bias"] is None
    types = [*dispatch.block.arg_types, TensorType(i32, [32])]
    body = Block(arg_types=types)
    scale = GroupedScale(16, (0.5, 0.25))
    structured.window_body(body, dispatch.window(), lambda values: func.ReturnOp(*values),
                           rectified=True, scale=scale)
    result = body.last_op.operands[0].type
    assert result.element_type == i8
    inputs = Block(arg_types=types)
    call = outlined.insert(program.module, inputs.args, [result], Region(body), dispatch.attributes)
    window = outlined.Dispatch(call, program.module.body.block.last_op)
    contract = PlacedProgram._contract(0, window)
    assert contract["projections"] == [{"operands": (0, 1), "bias": 2, "relu": True,
                                         "scale": {"columns": 16, "values": (0.5, 0.25)}}]

    from merlin.oot.placement import _check_products

    with pytest.raises(ValueError, match="complete projection"):
        _check_products(window, {})
    for field, value in (("scale", 0.5), ("bias", None), ("relu", False), ("operands", (1, 0))):
        changed = contract["projections"][0] | {field: value}
        with pytest.raises(ValueError, match="placed arithmetic"):
            _check_products(window, {"projections": [changed]})


def test_padding_objects_require_initialized_zero_bytes_and_read_only_symbols(tmp_path):
    import struct

    from merlin.oot.grading.dispatch_trace import _zero_objects

    # Minimal static RV64 image. The last 16 bytes are a zero-fill segment tail.
    header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 243, 1,
                         0x1000, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    segment = struct.pack("<IIQQQQQQ", 1, 7, 120, 0x1000, 0x1000, 48, 64, 8)
    elf = tmp_path / "test.elf"
    elf.write_bytes(header + segment + bytes(16) + bytes([1]) + bytes(31))
    listing = ("1000 10 r anonymous\n1010 10 r zero\n1020 10 D other\n1030 10 r uninitialized\n"
               "1020 20 r overrun\n")
    assert list(_zero_objects(elf, listing)) == [(0x1000, 0x1010)]
