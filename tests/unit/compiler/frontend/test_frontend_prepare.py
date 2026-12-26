"""Preparing captured programs: rules, quant_ext lowering and refusals."""

import pytest

from tests.assertions import raises
from tests.unit.compiler.frontend.conftest import FIXTURES

from merlin.compiler.frontend import FrontendRefusal, ir, open_bundle, prepare
from merlin.compiler.frontend.quant import DEQUANTIZE_CHANNELS, QUANTIZE, is_lowered_quantize


def _errors(refusal):
    return {(f.rule, f.stage) for f in refusal.findings if f.severity == "E"}


@pytest.mark.parametrize("axis", (0, 1))
def test_channel_dequantize_indexes_scales_and_subtracts_before_rounding(axis):
    import numpy as np

    from merlin.compiler.frontend.quant import admission_problems, lower_channel_dequantize
    from merlin.verification.reference import evaluate

    text = """builtin.module {
      func.func @forward(%arg: tensor<2x2xi32>, %scale: tensor<2xf32>, %zp: tensor<2xi32>) -> tensor<2x2xf32> {
        %out = "quant_ext.dequantize_per_channel"(%arg, %scale, %zp) <{axis = 0 : i64}>
          : (tensor<2x2xi32>, tensor<2xf32>, tensor<2xi32>) -> tensor<2x2xf32>
        func.return %out : tensor<2x2xf32>
      }
    }"""
    source = ir.parse(text.replace("axis = 0", f"axis = {axis}"))
    args = (np.array([[2**24 + 1, 23], [2**24 + 4, -5]], np.int32),
            np.array([0.5, 2.0], np.float32), np.array([2**24, 3], np.int32))
    expected = np.array([[0.5, 40.0], [2.0, -16.0]], np.float32)
    if axis == 0:
        args = (args[0].T.copy(), *args[1:])
        expected = expected.T
    np.testing.assert_array_equal(evaluate(source, args)[0], expected, strict=True)
    assert lower_channel_dequantize(source) == 1
    source.verify()
    np.testing.assert_array_equal(evaluate(source, args)[0], expected, strict=True)
    bad_axis = ir.parse(text.replace("axis = 0", "axis = 2"))
    bad = next(op for op in bad_axis.walk() if ir.op_name(op) == DEQUANTIZE_CHANNELS)
    assert "outside shape" in admission_problems(bad)[0]


def test_fp32_program_is_prepared_unchanged():
    (program,) = prepare(open_bundle(FIXTURES / "fp32"))
    assert program.rewrites == {"quantize_per_tensor": 0}
    assert program.prepared_text == program.received_text
    assert not [f for f in program.findings if f.severity == "E"]
    assert program.census["prepared"]["integer_contractions"] == 0


def _as_authored(root, text, inputs, output, contractions=0):
    """A bundle with one program. A tensor is its element type and an array with its bytes."""
    import json
    import struct

    from merlin.infra.artifacts import file_sha256

    directory = root / "forward"
    directory.mkdir()
    (directory / "model.mlir").write_text(text)
    named = {f"x{i}": tensor for i, tensor in enumerate(inputs)}
    for file, tensors in (("inputs.safetensors", named), ("outputs.safetensors", {"out0": output})):
        header, data = {}, b""
        for name, (dtype, array) in tensors.items():
            header[name] = {"dtype": dtype.upper(), "shape": list(array.shape), "data_offsets": [len(data), len(data) + array.nbytes]}
            data += array.tobytes()
        words = json.dumps(header).encode()
        (directory / file).write_bytes(struct.pack("<Q", len(words)) + words + data)
    files = ("model.mlir", "inputs.safetensors", "outputs.safetensors")
    (root / "bundle.json").write_text(json.dumps({"schema": "m2m.bundle", "format": "as_authored", "workload": {"name": "one"}, "programs": [{
        "name": "forward", "dir": "forward", "entry": "forward", "census": {"integer_contractions": contractions},
        "arguments": [{"index": i, "dtype": dtype, "shape": list(array.shape), "key": name, "name": name, "kind": "input",
                       "source": "inputs.safetensors"} for i, (name, (dtype, array)) in enumerate(named.items())],
        "results": [{"index": 0, "dtype": output[0], "shape": list(output[1].shape), "key": "out0", "golden": "outputs.safetensors"}],
        "files": {name: {"sha256": file_sha256(directory / name)} for name in files},
    }]}))
    return open_bundle(root)


def test_as_authored_bf16_bundle_can_be_prepared_and_replayed(tmp_path):
    import numpy as np

    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.verification.numerical import load_arguments
    from merlin.verification.reference import evaluate

    words = np.array([0x8000, 0x3F81], dtype="<u2")
    bundle = _as_authored(tmp_path, """
    builtin.module {
      func.func @forward(%x: tensor<2xbf16>) -> tensor<2xbf16> {
        func.return %x : tensor<2xbf16>
      }
    }""", [("bf16", words)], ("bf16", words))
    with pytest.raises(FrontendRefusal) as error:
        prepare(bundle)
    assert ("C06", "received") in _errors(error.value)
    with raises(ValueError, contains="require an as-authored program"):
        prepare_program(bundle.program("forward"), "fp32", elements=frozenset({"bf16"}))
    (program,) = prepare(bundle, elements=frozenset({"bf16"}))
    (actual,) = evaluate(program.module, load_arguments(program.program))
    np.testing.assert_array_equal(actual.view(np.uint16), words)


def test_a_captured_int8_convolution_becomes_one_matrix_product(tmp_path):
    import numpy as np

    from merlin.verification.numerical import load_program, rewrite_equivalence

    image, weight = np.arange(18, dtype=np.int8).reshape(1, 2, 3, 3), np.arange(-12, 12, dtype=np.int8).reshape(3, 2, 2, 2)
    windows = np.lib.stride_tricks.sliding_window_view(image[0].astype(np.int32), (2, 2), axis=(1, 2))
    result = np.einsum("chwyx,fcyx->fhw", windows, weight.astype(np.int32))[None].astype(np.int32)
    bundle = _as_authored(tmp_path, """
    builtin.module {
      func.func @forward(%x: tensor<1x2x3x3xi8>, %w: tensor<3x2x2x2xi8>) -> tensor<1x3x2x2xi32> {
        %zero = arith.constant 0 : i32
        %start = tensor.splat %zero : tensor<1x3x2x2xi32>
        %sum = linalg.generic {indexing_maps = [affine_map<(n, f, h, w, c, y, x) -> (n, c, h + y, w + x)>,
                                                affine_map<(n, f, h, w, c, y, x) -> (f, c, y, x)>,
                                                affine_map<(n, f, h, w, c, y, x) -> (n, f, h, w)>],
                               iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
          ins(%x, %w : tensor<1x2x3x3xi8>, tensor<3x2x2x2xi8>) outs(%start : tensor<1x3x2x2xi32>) {
        ^bb0(%a: i8, %b: i8, %sofar: i32):
          %wide_a = arith.extsi %a : i8 to i32
          %wide_b = arith.extsi %b : i8 to i32
          %product = arith.muli %wide_a, %wide_b : i32
          %next = arith.addi %sofar, %product : i32
          linalg.yield %next : i32
        } -> tensor<1x3x2x2xi32>
        func.return %sum : tensor<1x3x2x2xi32>
      }
    }""", [("i8", image), ("i8", weight)], ("i32", result), contractions=1)
    (program,) = prepare(bundle)
    assert program.census["prepared"]["integer_contractions"] == 1
    data = load_program(tmp_path, "forward")
    rewrite, (found,) = rewrite_equivalence(program.received_text, program.prepared_text, data.arguments)
    assert rewrite["ok"]
    np.testing.assert_array_equal(found, result)


def test_int8_program_lowers_every_quantize_and_keeps_contractions():
    bundle = open_bundle(FIXTURES / "int8")
    (program,) = prepare(bundle)
    received, prepared = program.census["received"], program.census["prepared"]
    record = bundle.programs[0].record["quantization"]
    assert program.rewrites["quantize_per_tensor"] == received["quantize_ops"] > 0
    assert prepared["quantize_ops"] == 0 and "builtin.unregistered" not in prepared["op_counts"]
    assert received["integer_contractions"] == prepared["integer_contractions"] == record["integerized"]
    assert not [f for f in program.findings if f.rule in ("C17", "C19")]  # provenance kept, no dead arguments
    lowered = [op for op in program.module.walk() if is_lowered_quantize(op)]
    assert len(lowered) == received["quantize_ops"]
    assert all("prov.region_id" in op.attributes for op in lowered)
    # printing is a fixed point and preparation is deterministic
    assert ir.print_generic(ir.parse(program.prepared_text)) == program.prepared_text
    (again,) = prepare(bundle)
    assert again.prepared_text == program.prepared_text


def test_unrecorded_edit_is_refused(bundle_copy):
    root, rewrite = bundle_copy("fp32")
    rewrite("model.mlir", lambda text: text + "\n", rehash=False)
    with raises(Exception, contains="model.mlir differs"):
        prepare(open_bundle(root))


def _insert_call(module):
    from xdsl.dialects.func import CallOp, FuncOp

    function = ir.entry_function(module)
    module.body.block.insert_op_before(FuncOp.external("helper", [], []), function)
    block = function.body.block
    block.insert_op_before(CallOp("helper", [], []), block.last_op)


def _insert_bool_sitofp(module):
    from xdsl.dialects.arith import ConstantOp, SIToFPOp
    from xdsl.dialects.builtin import BoolAttr, f32

    block = ir.entry_function(module).body.block
    flag = ConstantOp(BoolAttr.from_bool(True))
    block.insert_op_before(flag, block.first_op)
    block.insert_op_after(SIToFPOp(flag.result, f32), flag)


def _insert_bf16_tensor(module):
    from xdsl.dialects.builtin import TensorType, bf16
    from xdsl.dialects.tensor import EmptyOp

    block = ir.entry_function(module).body.block
    block.insert_op_before(EmptyOp([], TensorType(bf16, [2])), block.first_op)


@pytest.mark.parametrize("rule,mutate", [("C02", _insert_call), ("C15", _insert_bool_sitofp),
                                         ("C06", _insert_bf16_tensor)])
def test_rule_violations_are_refused(bundle_copy, rule, mutate):
    root, rewrite = bundle_copy("fp32")

    def change(text):
        module = ir.parse(text)
        mutate(module)
        return ir.print_generic(module)

    rewrite("model.mlir", change)
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert (rule, "received") in _errors(error.value)


def test_quantize_outside_admitted_bounds_is_refused(bundle_copy):
    root, rewrite = bundle_copy("int8")
    rewrite("model.mlir", lambda t: t.replace("quant_min = -128 : i64", "quant_min = -129 : i64", 1))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert ("C12", "received") in _errors(error.value)


def test_integer_contraction_count_must_match_capture(bundle_copy):
    import json

    root, _ = bundle_copy("int8")
    manifest = json.loads((root / "bundle.json").read_text())
    manifest["programs"][0]["quantization"]["integer_contractions"] += 1
    (root / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert ("C10", "received") in _errors(error.value)


def test_noncanonical_integer_contraction_is_refused(bundle_copy):
    root, rewrite = bundle_copy("int8")
    # swap the accumulate for a subtraction in the first integer contraction body
    rewrite("model.mlir", lambda t: t.replace('"arith.addi"(%', '"arith.subi"(%', 1))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert {("C09", "received"), ("C10", "received")} & _errors(error.value)


def test_quantize_admission_reads_the_received_op():
    module = ir.parse((FIXTURES / "int8" / "programs" / "forward" / "model.mlir").read_text())
    quantizes = [op for op in module.walk() if ir.op_name(op) == QUANTIZE]
    from merlin.compiler.frontend.quant import admission_problems

    assert quantizes and all(admission_problems(op) == [] for op in quantizes)


@pytest.mark.parametrize("from_path", [False, True])
def test_lower_preserves_authored_dialect_and_storage(bundle_copy, from_path):
    import json

    from xdsl.dialects.memref import MemRef

    from merlin.api import lower

    root, rewrite = bundle_copy("fp32")
    manifest_path = root / "bundle.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "format": "as_authored"}))
    rewrite("model.mlir", lambda text: text.replace('    "func.return"', """    %scratch = memref.alloc() : memref<1xi32>
    memref.dealloc %scratch : memref<1xi32>
    "func.return" """.rstrip()))
    admitted = open_bundle(root, dialects=(MemRef,))
    seen = []

    def storage_type(binding):
        seen.append(binding)
        return binding.tensor.dtype

    (lowered,) = lower(root if from_path else admitted, [], check="none",
                       dialects=(MemRef,) if from_path else (), storage_type=storage_type)
    assert '"memref.dealloc"' in lowered.text
    program = admitted.program("forward")
    assert seen == [*program.arguments, *program.results] * 2
