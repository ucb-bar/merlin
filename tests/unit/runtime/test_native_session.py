from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from tests.assertions import raises

from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.frontend.bundle import Argument, Bundle, Program, Result, TensorRef
from merlin.oot.engines.base import ToolsMissing
from merlin.runtime.abi import signature
from merlin.runtime.native import _artifact, _phase_input, _session_timing
from merlin.runtime import native_session
from merlin.runtime.native_session import CompiledPhase, link_compiled_session, read_outputs, write_harness
from merlin.runtime.toolchain import Tools, host_link_inputs

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "session-int8"


def _phases(bundle):
    return [(signature(phase.prepared_text), {}) for phase in prepare(bundle)]


@pytest.mark.parametrize("command", ["run-host", "run-oot"])
def test_session_cli_passes_authored_element_types(command, monkeypatch, tmp_path):
    from merlin.cli import main
    from merlin.runtime import cli

    seen = []

    def run(*paths, authored_elements, **options):
        seen.append(authored_elements)

    monkeypatch.setattr(cli, "run_host_session" if command == "run-host" else "run_oot_session", run)
    paths = [str(FIXTURE)]
    if command == "run-oot":
        paths.insert(0, str(tmp_path / "compiler"))
    args = ["runtime", command, *paths, "--design", str(tmp_path / "design"), "--out", str(tmp_path / "results")]
    assert main(args) == 0
    assert main([*args, "--element", "bf16", "--element", "f8E4M3FN"]) == 0
    assert seen == [frozenset(), frozenset({"bf16", "f8E4M3FN"})]


def test_session_cli_cannot_extend_a_quantized_bundle(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from merlin.cli import main
    from merlin.runtime import native

    tools = SimpleNamespace(profile=None, native=None, compile_env=dict)
    monkeypatch.setattr(native.Tools, "find", lambda **options: tools)
    monkeypatch.setattr(native, "select", lambda *args, **options: SimpleNamespace(engine=None))
    source = FIXTURE.parents[3] / "examples/designs/gemmini/spec"
    with raises(ValueError, contains="frontend extensions require an as-authored program"):
        main(["runtime", "run-host", str(FIXTURE), "--design", str(source), "--out", str(tmp_path / "results"),
              "--element", "bf16"])


def test_binding_ordinal_and_feedback(tmp_path):
    bundle = open_bundle(FIXTURE)
    state = np.full((2, 8), 3, dtype=np.float32)
    harness = write_harness(tmp_path, bundle, {"step": 2}, {("step", 1): state}, _phases(bundle))
    text = harness.source.read_text()
    assert "merlin_phase_1(in_1_0, in_1_1, in_1_2, out_0_0, (t ? state_1_4 : in_1_4), out_1_0)" in text
    assert "memcpy(state_1_4, out_1_0, 64)" in text
    assert "merlin_phase_2(out_1_0, out_2_0)" in text
    assert "in_1_3:" not in harness.arguments.read_text()
    assert text.index("void forward(void)") < text.index("int main(void)")
    main = text[text.index("int main(void)"):]
    assert main.index("start = cycle()") < main.index("forward();") < main.index('"fence rw, rw"')
    assert main.index('"fence rw, rw"') < main.index("elapsed = cycle() - start") < main.index("emit(")
    assert (tmp_path / "arguments.bin").read_bytes().endswith(state.tobytes())


def test_rotation_keeps_initial_producers_live_and_uses_the_final_buffer(tmp_path):
    bundle = open_bundle(FIXTURE)
    original, recurrent, observer = bundle.programs
    # Both step inputs start from encode. Only input 1 follows the state
    # produced by step. Head also reads the original and the final state.
    initial, final = [edge for edge in bundle.bindings if edge["from"]["program"] != edge["to"]["program"]]
    state = next(edge for edge in bundle.bindings if edge["from"]["program"] == edge["to"]["program"])
    earlier = {"from": initial["from"], "to": {"program": recurrent.name, "input": 1}}
    observer = replace(observer, arguments=(observer.arguments[0], replace(observer.arguments[0], index=1)))
    co_consumer = {"from": initial["from"], "to": {"program": observer.name, "input": 1}}
    changed = replace(bundle, programs=(original, recurrent, observer),
                      manifest=bundle.manifest | {"bindings": [initial, final, earlier, co_consumer],
                                                  "feedback_bindings": [state]})
    phases = _phases(bundle)
    param, result = phases[-1][0]
    phases[-1] = [param, param, result], {}
    harness = write_harness(tmp_path, changed, {recurrent.name: 2}, {}, phases, rotate_feedback=True)
    source = harness.source.read_text()
    assert "merlin_phase_1(in_1_0, in_1_1, in_1_2, out_0_0, (t ? out_1_0[(t - 1) & 1] : out_0_0), out_1_0[t & 1])" in source
    assert "merlin_phase_2(out_1_0[1], out_0_0, out_2_0)" in source
    assert "memcpy(" not in source
    assert harness.feedback_rotations == ({"phase": "step", "input": 1, "result": 0,
                                           "storage": "two_disjoint_buffers",
                                           "bytes_per_copy": 64, "eliminated_copies": 2},)

    # Returning the recurrent result itself uses the final parity as well.
    tail = replace(changed, programs=(original, recurrent),
                   manifest=changed.manifest | {"bindings": [initial, earlier]})
    harness = write_harness(tmp_path, tail, {recurrent.name: 3}, {}, phases[:2], rotate_feedback=True)
    assert "emit(0, out_1_0[0], 64);" in harness.source.read_text()
    harness = write_harness(tmp_path, tail, {recurrent.name: 2}, {}, phases[:2], rotate_feedback=True,
                            goldens=[np.zeros((2, 8), dtype=np.float32)])
    main = harness.source.read_text().split("int main(void)")[1]
    assert "returned_0 = out_1_0[1];" in main and "emit(" not in main
    assert main.index("word = ~word") < main.index("start = cycle()") < main.index("elapsed = cycle()")
    assert main.index("elapsed = cycle()") < main.index("cosine_ok=") < main.index("return bad != 0;")


@pytest.mark.parametrize("goldens", [[], [np.zeros((2, 4), dtype=np.int32)], [np.zeros(8, dtype=np.float32)]])
def test_session_rejects_incompatible_final_reference(tmp_path, goldens):
    bundle = open_bundle(FIXTURE)
    with raises(ValueError, contains="expected"):
        write_harness(tmp_path, bundle, {}, {}, _phases(bundle), goldens=goldens)


def test_rotation_preserves_distinct_copy_buffers_for_feedback_fanout(tmp_path):
    bundle = open_bundle(FIXTURE)
    state = next(edge for edge in bundle.bindings if edge["from"]["program"] == edge["to"]["program"])
    fanout = {"from": state["from"], "to": {"program": "step", "input": 0}}
    bundle = replace(bundle, manifest=bundle.manifest | {"feedback_bindings": [fanout]})
    harness = write_harness(tmp_path, bundle, {"step": 2}, {}, _phases(bundle), rotate_feedback=True)
    assert not harness.feedback_rotations
    text = harness.source.read_text()
    assert "memcpy(state_1_3, out_1_0, 64)" in text
    assert "memcpy(state_1_4, out_1_0, 64)" in text


def test_compiled_session_refuses_reordered_phases_and_wrong_abi(tmp_path):
    from types import SimpleNamespace
    from merlin.runtime.host_phase import HostProfile

    bundle = open_bundle(FIXTURE)
    obj = tmp_path / "phase.o"
    obj.write_bytes(b"placeholder object never sent to the linker")
    phases = [CompiledPhase(program.name, obj, params) for program, (params, _) in zip(
        bundle.programs, _phases(bundle), strict=True,
    )]
    with raises(ValueError, contains="bundle in order"):
        link_compiled_session(bundle, phases[::-1], tmp_path / "out", tools=None)
    invalid = (replace(phases[0].parameters[0], output=True), *phases[0].parameters[1:])
    phases[0] = replace(phases[0], parameters=invalid)
    tools = SimpleNamespace(native=None, profile=HostProfile())
    with raises(ValueError, contains="compiled signature differs from binding"):
        link_compiled_session(bundle, phases, tmp_path / "out", tools=tools)
    assert not (tmp_path / "out/session.elf").exists()


def test_assembly_evidence_refuses_changed_phase_input(tmp_path):
    from merlin.common.digest import sha256_text

    source = tmp_path / "source.mlir"
    source.write_text("changed")
    with raises(ValueError, contains="changed after phase preparation"):
        _artifact(tmp_path, source, sha256=sha256_text("prepared"))


def test_only_external_inputs_can_be_overridden(tmp_path):
    bundle = open_bundle(FIXTURE)
    with raises(ValueError, contains="producer-bound"):
        write_harness(tmp_path, bundle, {}, {("step", 0): np.zeros((2, 8), np.float32)}, _phases(bundle))
    with raises(ValueError, contains="expected f32"):
        write_harness(tmp_path, bundle, {}, {("step", 1): np.array([1.5])}, _phases(bundle))
    with raises(ValueError, contains="positive int32"):
        write_harness(tmp_path, bundle, {"step": False}, {}, _phases(bundle))


def test_external_input_sequence_consumes_one_aligned_tensor_per_invocation(tmp_path):
    bundle = open_bundle(FIXTURE)
    name = bundle.programs[0].name
    key = (name, 0)
    values = np.arange(32, dtype=np.float32).reshape(2, 2, 8)
    harness = write_harness(tmp_path, bundle, {name: 2}, {}, _phases(bundle), input_sequences={key: values})
    assert " + (size_t)t * 64" in harness.source.read_text()
    assert values.tobytes() in (tmp_path / "arguments.bin").read_bytes()
    assert harness.input_sequences[0]["invocations"] == 2
    with raises(ValueError, contains="expected 2 invocations"):
        write_harness(tmp_path, bundle, {name: 2}, {}, _phases(bundle), input_sequences={key: values[:1]})
    with raises(ValueError, contains="producer-bound session input sequences"):
        write_harness(tmp_path, bundle, {"step": 2}, {}, _phases(bundle), input_sequences={("step", 1): values})


@pytest.mark.parametrize("dtype,values", [("ui8", np.array([255, 128], np.uint8)), ("i1", np.array([True, False]))])
def test_harness_uses_authored_storage_mapping(tmp_path, dtype, values):
    np.savez(tmp_path / "inputs.npz", x=values)
    argument = Argument(0, "x", "input", TensorRef(dtype, (2,), "inputs.npz", "x"))
    result = Result(0, TensorRef(dtype, (2,), "outputs.npz", "out0"))
    program = Program("forward", tmp_path, "forward", (argument,), (result,), {"files": {"inputs.npz": {}}})
    bundle = Bundle(tmp_path, {}, (program,))
    phases = [(signature("""
    func.func @forward(%x: tensor<2xi8>) -> tensor<2xi8> {
      func.return %x : tensor<2xi8>
    }"""), {})]
    args = tmp_path, bundle, {}, {}, phases
    if dtype == "ui8":  # MLIR states no sign, so uint8 needs no mapping
        harness = write_harness(*args)
    else:
        with raises(ValueError, contains="compiled signature differs from binding"):
            write_harness(*args)
        harness = write_harness(*args, storage_type=lambda binding: "i8")
    assert (tmp_path / "arguments.bin").read_bytes() == values.tobytes()
    assert "emit(0, out_0_0, 2);" in harness.source.read_text()


@pytest.mark.parametrize("kind", ["parameter", "constant", "buffer"])
def test_session_embeds_read_only_parameters_once_after_layout_conversion(tmp_path, kind):
    weight = np.arange(6, dtype=np.int8).reshape(2, 3)
    np.savez(tmp_path / "tensors.npz", logical=weight, physical=weight.T, other=weight.T + 1)
    result = Result(0, TensorRef("i8", (3, 2), "outputs.npz", "out0"))

    def phase(name, key, shape):
        parameter = Argument(0, "weight", kind, TensorRef("i8", shape, "tensors.npz", key))
        activation = Argument(1, "activation", "input", TensorRef("i8", (3, 2), "tensors.npz", "physical"))
        return Program(name, tmp_path, name, (parameter, activation), (result,), {"files": {"tensors.npz": {}}})

    bundle = Bundle(tmp_path, {}, (phase("a", "logical", (2, 3)), phase("b", "physical", (3, 2)),
                                  phase("c", "other", (3, 2))))
    physical = signature("""
       func.func @forward(%w: tensor<3x2xi8>, %x: tensor<3x2xi8>) -> tensor<3x2xi8> {
         func.return %w : tensor<3x2xi8>
       }
    """)
    transpose = {0: {"bound_shape": (3, 2), "permutation": (1, 0)}}
    phases = [(physical, transpose), (physical, {}), (physical, {})]
    harness = write_harness(tmp_path, bundle, {}, {}, phases)
    assert not harness.far_arguments
    assert "merlin_phase_1(in_0_0, in_1_1, out_1_0)" in harness.source.read_text()
    assert "in_1_0:" not in harness.arguments.read_text()
    assert "in_2_0:" in harness.arguments.read_text()
    assert (tmp_path / "arguments.bin").stat().st_size == 5 * weight.nbytes


def test_auto_layout_preserves_small_images_and_can_enable_pointer_table(tmp_path, monkeypatch):
    bundle = open_bundle(FIXTURE)
    phases = _phases(bundle)
    assert not write_harness(tmp_path, bundle, {}, {}, phases, argument_layout="auto").far_arguments
    monkeypatch.setattr(native_session, "RV64_NEAR_IMAGE_BUDGET", 1)
    harness = write_harness(tmp_path, bundle, {}, {}, phases, argument_layout="auto")
    assert harness.far_arguments
    assert "extern const unsigned char *const in_0_0;" in harness.source.read_text()
    assert "in_0_0: .quad .Lbytes_in_0_0" in harness.arguments.read_text()


def test_far_arguments_link_into_separate_read_only_load_segment(tmp_path):
    try:
        tools = Tools.find()
    except ToolsMissing as error:
        pytest.skip(f"needs the RISC-V toolchain and riscv-tests of a chipyard checkout (set MERLIN_EXT_CHIPYARD): {error}")
    spike, readelf, nm = (tools.bin / name for name in ("spike", "riscv64-unknown-elf-readelf", "riscv64-unknown-elf-nm"))
    if not all(tool.is_file() for tool in (spike, readelf, nm)):
        pytest.skip("Spike and GNU binutils are required for the RV64 executable check")

    values = np.array([177, 123], dtype=np.uint8)
    np.savez(tmp_path / "inputs.npz", x=values)
    argument = Argument(0, "x", "input", TensorRef("ui8", (2,), "inputs.npz", "x"))
    result = Result(0, TensorRef("ui8", (2,), "outputs.npz", "out0"))
    entry = Program("forward", tmp_path, "forward", (argument,), (result,), {"files": {"inputs.npz": {}}})
    bundle = Bundle(tmp_path, {}, (entry,))
    abi = signature("""
        func.func @forward(%x: tensor<2xi8>) -> tensor<2xi8> { func.return %x : tensor<2xi8> }
    """)
    harness = write_harness(tmp_path, bundle, {}, {}, [(abi, {})], storage_type=lambda _: "i8",
                            argument_layout="far")
    phase = tmp_path / "phase.c"
    phase.write_text("""
        void merlin_phase_0(const void *input, void *output) {
            volatile unsigned char stack[] = {10, 17};
            const unsigned char *x = input;
            unsigned char *y = output;
            y[0] = x[1] + stack[0]; y[1] = x[0] + stack[1];
        }
    """)
    elf = tmp_path / "session.elf"
    assert not tools.link([harness.source, harness.arguments, phase], elf, far_session=harness.far_arguments,
                          link_inputs=host_link_inputs(tools.profile))

    def inspect(binary, *flags):
        return subprocess.run([binary, *flags, elf], check=True, capture_output=True, text=True).stdout

    symbols = {name: int(address, 16) for address, _, name in map(str.split, inspect(nm, "-n").splitlines())}
    segments = [line.split() for line in inspect(readelf, "-lW").splitlines() if line.strip().startswith("LOAD ")]
    payload, = [row for row in segments if row[6:-1] == ["R"]]
    address, size = int(payload[2], 16), int(payload[4], 16)
    assert symbols["_start"] < symbols["in_0_0"] < symbols["_end"]
    assert symbols["_end"] + (128 << 10) <= address
    assert size == values.nbytes
    pointer = symbols["in_0_0"]
    table, = [row for row in segments if int(row[2], 16) <= pointer < int(row[2], 16) + int(row[4], 16)]
    offset = int(table[1], 16) + pointer - int(table[2], 16)
    with elf.open("rb") as stream:
        stream.seek(offset)
        assert int.from_bytes(stream.read(8), "little") == address
    log = tmp_path / "spike.log"
    log.write_text(inspect(spike))
    np.testing.assert_array_equal(read_outputs(log, entry)[0], np.array([133, 194], dtype=np.uint8))


def test_readback_validates_complete_live_bytes(tmp_path):
    result = open_bundle(FIXTURE).program("head")
    value = np.arange(8, dtype=np.float32).reshape(2, 4)
    log = tmp_path / "engine.log"
    log.write_text(f"merlin-output 0 0 {value.tobytes().hex()}\n")
    np.testing.assert_array_equal(read_outputs(log, result)[0], value)
    log.write_text("merlin-output 0 0 1234\n")
    with raises(ValueError, contains="incomplete"):
        read_outputs(log, result)
    log.write_text("merlin-output 0 3 1234\n")
    with raises(ValueError, contains="offset"):
        read_outputs(log, result)



def test_phase_input_rebinds_schedule_when_renaming_an_outlined_entry(tmp_path):
    from types import SimpleNamespace
    from xdsl.dialects import builtin, func
    from merlin.common.digest import sha256_text
    from merlin.compiler.schedule import program
    from merlin.contracts import load_design
    from merlin.oot.placement import PlacedProgram
    from merlin.oot.repository.forms import placed_program
    from merlin.oot.repository.hooks import pass_provenance
    from merlin.runtime.device_calls import connect
    from merlin.runtime.native import _phase_provenance

    spec = FIXTURE.parents[3] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    module = ir.parse(placed_program("dispatch_shared_scale", 4, 5, 4, design=design))
    ir.entry_function(module).properties["sym_name"] = builtin.StringAttr("decode")
    original = PlacedProgram(ir.print_generic(module), design)
    original_context = {"dispatches": original.contracts(), "program_schedule": original.schedule.record(),
                        "knobs": {"selection": 2}}
    source = tmp_path / "source.mlir"
    text, context_path = _phase_input(module, source, placed_context=original_context, designs=[design])
    native = ir.parse(text)
    assert ir.entry_function(native).sym_name.data == "forward"
    assert ir.entry_function(module).sym_name.data == "decode"
    context = json.loads(context_path.read_text())
    assert context["knobs"] == original_context["knobs"]
    assert context["dispatches"][0]["function"] == original_context["dispatches"][0]["function"]
    assert context["program_schedule"]["source_sha256"] != original_context["program_schedule"]["source_sha256"]
    checked = program.read((tmp_path / program.FILENAME).read_text(), native)
    assert checked.sha256 == context["program_schedule"]["sha256"]
    placed_source = ir.print_generic(module)
    adapter = _phase_provenance(placed_source, text, source="lowered/decode/interface.mlir")
    lowering = {"schema": "merlin.lowering", "interface": {"sha256": sha256_text(placed_source)},
                "plan_sha256": "1" * 64, "transforms": []}
    hooks = SimpleNamespace(manifest=SimpleNamespace(target=design.name), passes=[])
    receipt = pass_provenance(hooks, {}, object(), sha256_text(text), lowering=lowering,
                              lowering_source="lowered/decode/lowering.json", input_adapter=adapter)
    assert receipt["global"]["status"] == "matched"
    assert receipt["global"]["input_adapter"]["placed_sha256"] == sha256_text(placed_source)
    failed = pass_provenance(hooks, {}, object(), sha256_text(text + "\n"), lowering=lowering,
                             input_adapter=adapter)
    assert failed["global"]["status"] == "input_mismatch"
    assert connect(native, context["dispatches"], {0: "accelerator"}, program_schedule=context["program_schedule"])
    assert any(isinstance(op, func.CallOp) and op.callee.root_reference.data == "accelerator" for op in native.walk())
    with raises(ValueError, contains="different host payload"):
        connect(ir.parse(text), original_context["dispatches"], {0: "accelerator"},
                program_schedule=original_context["program_schedule"])


def test_phase_input_keeps_host_only_rename_and_rejects_existing_forward(tmp_path):
    from xdsl.dialects import func

    source = tmp_path / "source.mlir"
    mod = ir.parse("""
      module {
        func.func @step(%value: i32) -> i32 { return %value : i32 }
      }
    """)
    text, context = _phase_input(mod, source)
    assert context is None and ir.entry_function(ir.parse(text)).sym_name.data == "forward"
    assert ir.entry_function(mod).sym_name.data == "step"
    mod.body.block.add_op(func.FuncOp.external("forward", [], []))
    with raises(ValueError, contains="already owns"):
        _phase_input(mod, source)



def test_feedback_reuses_live_earlier_output_then_updates_from_last_invocation(tmp_path):
    from dataclasses import replace

    bundle = open_bundle(FIXTURE)
    feedback = {"from": {"program": "step", "result": 0}, "to": {"program": "step", "input": 0}}
    bundle = replace(bundle, manifest={**bundle.manifest, "feedback_bindings": [feedback]})
    harness = write_harness(tmp_path, bundle, {"step": 2}, {}, _phases(bundle))
    text = harness.source.read_text()
    assert "merlin_phase_1(in_1_0, in_1_1, in_1_2, (t ? state_1_3 : out_0_0)," in text
    assert "memcpy(state_1_3, out_1_0, 64)" in text



def test_session_timing_binds_estimate_and_compute_to_completed_elf(tmp_path):
    from types import SimpleNamespace

    elf = "a" * 64
    scope = {"elf_sha256": elf, "begin_pc": 100, "end_pc": 120}
    report = tmp_path / "spike-timing.json"
    outcome = SimpleNamespace(cycles=10, profile={"report": str(report), "target_commands": {"compute_ws": 2}})
    data = {"elf_sha256": elf, "scope_binding": scope, "counter_windows": [scope], "execution_completed": True,
            "functional_status": "PASS", "timing_complete": True, "estimated_cycles": 10}
    report.write_text(json.dumps(data))
    timing = _session_timing(tmp_path, outcome, elf)
    assert timing["status"] == "complete" and timing["scope"] == "whole session"
    assert timing["estimated_cycles"] == 10 and timing["target_commands"] == {"compute_ws": 2}
    assert timing["report"] == report.name and timing["counter_window"] == scope
    with raises(ValueError, contains="does not attest"):
        _session_timing(tmp_path, outcome, "b" * 64)
    outcome.cycles = 11
    with raises(ValueError, contains="differ from"):
        _session_timing(tmp_path, outcome, elf)


SIZED = """
module {
  func.func @forward(%x: tensor<4xi32>) -> (tensor<?xi32>, tensor<4xi32>) {
    %zero = arith.constant 0 : index
    %first = tensor.extract %x[%zero] : tensor<4xi32>
    %size = arith.index_cast %first : i32 to index
    %y = tensor.extract_slice %x[0] [%size] [1] : tensor<4xi32> to tensor<?xi32>
    return %y, %x : tensor<?xi32>, tensor<4xi32>
  }
}
"""


def _sized(tmp_path, *names):
    """A bundle whose programs return as many leading elements as the first one says, declared as two."""
    np.savez(tmp_path / "inputs.npz", x=np.array([2, 5, 7, 9], dtype=np.int32))
    argument = Argument(0, "x", "input", TensorRef("i32", (4,), "inputs.npz", "x"))
    results = (Result(0, TensorRef("i32", (2,), "outputs.npz", "out0")), Result(1, TensorRef("i32", (4,), "outputs.npz", "out1")))
    programs = tuple(Program(name, tmp_path, "forward", (argument,), results, {"files": {"inputs.npz": {}}}) for name in names)
    return Bundle(tmp_path, {}, programs)


@pytest.mark.parametrize("size", [0, 2, 4])
def test_a_result_that_the_program_sizes_returns_at_its_real_size(tmp_path, tools, spike, size):
    from merlin.runtime.host_phase import compile_host

    bundle, abi = _sized(tmp_path, "forward"), signature(SIZED)
    source = tmp_path / "source.mlir"
    source.write_text(SIZED)
    obj = compile_host(source, tmp_path, len(abi), 30)
    assert json.loads((tmp_path / "compile.json").read_text())["abi"] == "mlir.ciface"
    given = np.array([size, 5, 7, 9], dtype=np.int32)
    linked = link_compiled_session(bundle, [CompiledPhase("forward", obj, abi)], tmp_path / "out", tools=tools,
                                   inputs={("forward", 0): given})
    log = tmp_path / "spike.log"
    log.write_text(subprocess.run([spike, linked.elf], check=True, capture_output=True, text=True).stdout)
    leading, whole = read_outputs(log, bundle.programs[0])
    assert leading.shape == (size,) and leading.tolist() == given[:size].tolist() and whole.tolist() == given.tolist()


def test_only_the_last_phase_run_once_may_size_its_result(tmp_path):
    abi = signature(SIZED)
    for names, repeats, goldens in ((("first", "last"), {}, None), (("last",), {"last": 2}, None), (("last",), {}, [])):
        with raises(ValueError, contains="only the last phase, run once"):
            write_harness(tmp_path, _sized(tmp_path, *names), repeats, {}, [(abi, {})] * len(names), goldens=goldens)


def test_readback_refuses_a_result_shape_of_another_rank(tmp_path):
    program = _sized(tmp_path, "forward").programs[0]
    log = tmp_path / "engine.log"
    for line in ("merlin-shape 0 1 1", "merlin-shape 0 -1", "merlin-shape 2 1"):
        log.write_text(line + "\n")
        with raises(ValueError, contains="invalid session result shape"):
            read_outputs(log, program)


def test_linker_packs_in_operand_order_after_layout_and_preserves_live_inputs(tmp_path):
    from merlin.runtime.packing import WeightPack, fold_weight_concats

    x = np.arange(6, dtype=np.int8).reshape(3, 2)
    np.savez(tmp_path / "weights.npz", a=x.T, b=x+10, x=x+20)
    args = tuple(Argument(i, key, "input" if key == "x" else "parameter",
                          TensorRef("i8", (2, 3) if key == "a" else (3, 2), "weights.npz", key))
                 for i, key in enumerate(("a", "x", "b")))
    output = Result(0, TensorRef("i8", (3, 4), "outputs.npz", "out0"))
    program = Program("forward", tmp_path, "forward", args, (output,), {"files": {"weights.npz": {}}})
    bundle = Bundle(tmp_path, {}, (program,))
    source = """
      func.func @forward(%a: tensor<3x2xi8>, %x: tensor<3x2xi8>, %b: tensor<3x2xi8>) -> tensor<3x4xi8> {
        %p = "tensor.concat"(%b, %a) <{dim = 1 : i64}> : (tensor<3x2xi8>, tensor<3x2xi8>) -> tensor<3x4xi8>
        func.return %p : tensor<3x4xi8>
      }
    """
    assert not fold_weight_concats(ir.parse(source.replace("(%b, %a)", "(%b, %x)")), program)
    assert not fold_weight_concats(ir.parse(source.replace("(%b, %a)", "(%b, %b)")), program)
    module = ir.parse(source)
    packs = fold_weight_concats(module, program)
    assert packs == (WeightPack((2, 0), 1, (3, 4)),)
    assert all(op.name != "tensor.concat" for op in module.walk())
    layout = {0: {"permutation": (1, 0), "bound_shape": (3, 2)}}
    phases = [(signature(ir.print_generic(module)), layout)]
    write_harness(tmp_path, bundle, {}, {}, phases, packs={"forward": packs})
    assert (tmp_path / "arguments.bin").read_bytes() == (x+20).tobytes() + np.hstack((x+10, x)).tobytes()
    layout[0]["bound_shape"] = (2, 3)
    with raises(ValueError, contains="invalid packed weight layout"):
        write_harness(tmp_path, bundle, {}, {}, phases, packs={"forward": packs})
    with raises(ValueError, contains="disjoint stored"):
        write_harness(tmp_path, bundle, {}, {}, phases, packs={"forward": packs * 2})
    with raises(ValueError, contains="valid axis"):
        replace(packs[0], axis=-1)
