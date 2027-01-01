"""Preparing captured programs: rules, quant_ext lowering and refusals."""

import numpy as np
import pytest

from tests.assertions import raises
from tests.unit.compiler.frontend.conftest import FIXTURES

from merlin.compiler.frontend import FrontendRefusal, ir, open_bundle, prepare
from merlin.compiler.frontend.quant import DEQUANTIZE_CHANNELS, QUANTIZE, is_lowered_quantize
from merlin.infra.toolchains import ToolNotFound, resolve


def _errors(refusal):
    return {(f.rule, f.stage) for f in refusal.findings if f.severity == "E"}


def _require_host_tools():
    try:
        for tool in ("mlir-opt", "mlir-translate", "clang"):
            resolve(tool)
    except ToolNotFound as missing:
        pytest.skip(str(missing))


@pytest.mark.parametrize("axis", (0, 1))
def test_channel_dequantize_indexes_scales_and_subtracts_before_rounding(axis):
    import numpy as np

    from merlin.compiler.frontend.quant import admission_problems, lower_dequantize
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
    assert lower_dequantize(source) == 1
    source.verify()
    np.testing.assert_array_equal(evaluate(source, args)[0], expected, strict=True)
    bad_axis = ir.parse(text.replace("axis = 0", "axis = 2"))
    bad = next(op for op in bad_axis.walk() if ir.op_name(op) == DEQUANTIZE_CHANNELS)
    assert "outside shape" in admission_problems(bad)[0]


def test_tensor_dequantize_casts_before_subtracting():
    import numpy as np

    from merlin.compiler.frontend.quant import lower_dequantize
    from merlin.verification.reference import evaluate

    source = ir.parse("""builtin.module {
      func.func @forward(%arg: tensor<3xi32>, %scale: tensor<f32>, %zp: tensor<i64>) -> tensor<3xf32> {
        %out = "quant_ext.dequantize_per_tensor"(%arg, %scale, %zp) <{quant_min = -128 : i64, quant_max = 127 : i64}>
          : (tensor<3xi32>, tensor<f32>, tensor<i64>) -> tensor<3xf32>
        func.return %out : tensor<3xf32>
      }
    }""")
    args = (np.array([2**24 + 1, 2**24 + 4, 0], np.int32), np.array(0.5, np.float32), np.array(2**24, np.int64))
    expected = np.array([0.0, 2.0, -(2.0**23)], np.float32)
    np.testing.assert_array_equal(evaluate(source, args)[0], expected, strict=True)
    assert lower_dequantize(source) == 1
    source.verify()
    np.testing.assert_array_equal(evaluate(source, args)[0], expected, strict=True)


def test_fp32_program_is_prepared_unchanged():
    (program,) = prepare(open_bundle(FIXTURES / "fp32"))
    assert program.rewrites == {"quantize_per_tensor": 0}
    assert program.prepared_text == program.received_text
    assert not [f for f in program.findings if f.severity == "E"]
    assert program.census["prepared"]["integer_contractions"] == 0


def test_as_authored_bf16_bundle_can_be_prepared_and_replayed(authored_bundle):
    import numpy as np

    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.verification.numerical import load_arguments
    from merlin.verification.reference import evaluate

    words = np.array([0x8000, 0x3F81], dtype="<u2")
    bundle = open_bundle(authored_bundle("""
    builtin.module {
      func.func @forward(%x: tensor<2xbf16>) -> tensor<2xbf16> {
        func.return %x : tensor<2xbf16>
      }
    }""", {"x": (words, "bf16")}, [(words, "bf16")]))
    with pytest.raises(FrontendRefusal) as error:
        prepare(bundle)
    assert ("C06", "received") in _errors(error.value)
    with raises(ValueError, contains="require an as-authored program"):
        prepare_program(bundle.program("forward"), "fp32", elements=frozenset({"bf16"}))
    (program,) = prepare(bundle, elements=frozenset({"bf16"}))
    (actual,) = evaluate(program.module, load_arguments(program.program))
    np.testing.assert_array_equal(actual.view(np.uint16), words)


@pytest.mark.parametrize("element, target, admitted", [
    ("bf16", "mx_gemmini", True), ("f16", "mx_gemmini", False), ("bf16", "gemmini", False),
])
def test_a_program_may_have_the_short_floats_that_its_design_declares(authored_bundle, element, target, admitted):
    from merlin import api
    from merlin.compiler.pipeline import lower
    from merlin.contracts import load_design
    from merlin.oot import designs

    design = load_design(designs.root() / target / "spec")
    kind = f"tensor<1x{element}>"
    bundle = authored_bundle(f"builtin.module {{ func.func @forward(%x: {kind}) -> {kind} {{ func.return %x : {kind} }} }}",
                             {"x": (np.array([0x3F80], "<u2"), element)}, [(np.array([0x3F80], "<u2"), element)])
    if admitted:
        assert api.prepare(bundle, design=design)
        assert lower(bundle, [design])
        assert api.prepare(FIXTURES / "fp32", design=design)
    else:
        with pytest.raises(FrontendRefusal, match="element types outside"):
            api.prepare(bundle, design=design)


@pytest.mark.parametrize("element,admitted", [("f32", True), ("i32", False)])
def test_a_float_remainder_is_admitted_as_an_arith_operation(authored_bundle, element, admitted):
    values = np.array([5.5, -5.5], np.float32 if element == "f32" else np.int32)
    bundle = open_bundle(authored_bundle(f"""
    builtin.module {{
      func.func @forward(%x: tensor<2x{element}>) -> tensor<2x{element}> {{
        %y = "arith.remf"(%x, %x) : (tensor<2x{element}>, tensor<2x{element}>) -> tensor<2x{element}>
        func.return %y : tensor<2x{element}>
      }}
    }}""", {"x": values}, [values]))
    if not admitted:
        with raises(FrontendRefusal, contains="module does not verify"):
            prepare(bundle)
        return
    (program,) = prepare(bundle)
    assert '"arith.remf"' in program.prepared_text and "builtin.unregistered" not in program.census["prepared"]["op_counts"]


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


def test_a_size_known_only_at_run_time_is_refused_unless_the_caller_admits_it(bundle_copy):
    root, rewrite = bundle_copy("fp32")

    def change(text):
        """Return a tensor of the declared rank whose first size the program decides."""
        from xdsl.dialects.arith import ConstantOp
        from xdsl.dialects.builtin import DYNAMIC_INDEX, FunctionType, IndexType, IntegerAttr, TensorType
        from xdsl.dialects.tensor import EmptyOp

        module = ir.parse(text)
        function = ir.entry_function(module)
        block = function.body.block
        kinds = [TensorType(kind.element_type, [DYNAMIC_INDEX, *kind.get_shape()[1:]])
                 for kind in function.function_type.outputs]
        size = ConstantOp(IntegerAttr(1, IndexType()))
        empty = [EmptyOp([size.result], kind) for kind in kinds]
        block.insert_ops_before([size, *empty], block.last_op)
        block.last_op.operands = [op.tensor for op in empty]
        function.function_type = FunctionType.from_lists(list(function.function_type.inputs), kinds)
        return ir.print_generic(module)

    rewrite("model.mlir", change)
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert _errors(error.value) == {("C05", "received")}
    (program,) = prepare(open_bundle(root), dynamic_sizes=True)
    assert "tensor<?x" in program.prepared_text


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
    assert ("C10", "received") in _errors(error.value)


@pytest.mark.parametrize("element,widen", [("i8", None), ("i32", None), ("i64", None), ("i8", "extui")])
def test_other_integer_products_stay_on_the_host_when_no_region_mapping_is_declared(authored_bundle, element, widen):
    from merlin.api import lower
    from merlin.compiler.placement.outlined import dispatches
    from merlin.contracts import load_design
    from merlin.verification.reference import evaluate

    maps = ", ".join(f"affine_map<(m, n, k) -> {axes}>" for axes in ("(m, k)", "(k, n)", "(m, n)"))
    # Each product wraps in its own type, or widens unsigned codes. The i32 and i64 values do not fit in fewer bits.
    out = "i32" if widen else element
    factors = (f"%ue = arith.{widen} %u : i8 to i32\n          %ve = arith.{widen} %v : i8 to i32\n"
               "          %q = arith.muli %ue, %ve : i32" if widen else f"%q = arith.muli %u, %v : {element}")
    text = f"""
    builtin.module {{
      func.func @forward(%x: tensor<4x4xi8>, %w: tensor<4x4xi8>, %a: tensor<4x4x{element}>)
          -> (tensor<4x4xi32>, tensor<4x4x{out}>) {{
        %zero = arith.constant 0 : i32
        %start = tensor.splat %zero : tensor<4x4xi32>
        %placed = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel", "reduction"]}}
            ins(%x, %w : tensor<4x4xi8>, tensor<4x4xi8>) outs(%start : tensor<4x4xi32>) {{
        ^bb0(%l: i8, %r: i8, %acc: i32):
          %le = arith.extsi %l : i8 to i32
          %re = arith.extsi %r : i8 to i32
          %p = arith.muli %le, %re : i32
          %s = arith.addi %acc, %p : i32
          linalg.yield %s : i32
        }} -> tensor<4x4xi32>
        %none = arith.constant 0 : {out}
        %begin = tensor.splat %none : tensor<4x4x{out}>
        %other = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel", "reduction"]}}
            ins(%a, %a : tensor<4x4x{element}>, tensor<4x4x{element}>) outs(%begin : tensor<4x4x{out}>) {{
        ^bb1(%u: {element}, %v: {element}, %sum: {out}):
          {factors}
          %t = arith.addi %sum, %q : {out}
          linalg.yield %t : {out}
        }} -> tensor<4x4x{out}>
        func.return %placed, %other : tensor<4x4xi32>, tensor<4x4x{out}>
      }}
    }}"""
    draw = np.random.default_rng(3)
    x, w = (draw.integers(-128, 128, (4, 4), dtype=np.int8) for _ in range(2))
    dtype = np.dtype(element.replace("i", "int"))
    a = draw.integers(np.iinfo(dtype).min, np.iinfo(dtype).max, (4, 4), dtype=dtype)
    expected = [x.astype(np.int32) @ w.astype(np.int32), a @ a]
    if widen:
        wide = a.view(np.uint8).astype(np.int32)
        expected[1] = wide @ wide
    root = authored_bundle(text, {"x": x, "w": w, "a": a}, expected, integer_contractions=2 if widen else 1)

    (program,) = prepare(open_bundle(root))
    assert [f.count for f in program.warnings if f.rule == "C09" and f.stage == "prepared"] == [1]
    (lowered,) = lower(root, [load_design(FIXTURES.parents[2] / "examples/designs/gemmini/spec")])
    module = ir.parse(lowered.text)
    (dispatch,) = dispatches(module)
    assert ir.element_type(dispatch.call.operands[0].type) == "i8"
    assert any(ir.integer_reduction(op) and not ir.integer_contraction(op)
               for op in ir.entry_function(module).walk())
    for actual, golden in zip(evaluate(module, [x, w, a]), expected, strict=True):
        np.testing.assert_array_equal(actual, golden, strict=True)


def _quantize(result, bounds, output, zero_point="%z"):
    return f"""%{result} = "quant_ext.quantize_per_tensor"(%x, %s, {zero_point})
        <{{quant_min = {bounds[0]} : i64, quant_max = {bounds[1]} : i64, output_dtype = "{output}"}}>
        : (tensor<2x3xf32>, tensor<f32>, tensor<i64>) -> tensor<2x3xi8>"""


def _dequantize(result, codes, bounds, shape="2x3", channels=None):
    stated = f"quant_min = {bounds[0]} : i64, quant_max = {bounds[1]} : i64" if bounds else ""
    if channels is None:
        return f"""%{result} = "quant_ext.dequantize_per_tensor"(%{codes}, %s, %z) <{{{stated}}}>
        : (tensor<{shape}xi8>, tensor<f32>, tensor<i64>) -> tensor<{shape}xf32>"""
    return f"""%{result} = "quant_ext.dequantize_per_channel"(%{codes}, %cs, %cz) <{{axis = {channels} : i64{", " + stated if stated else ""}}}>
        : (tensor<{shape}xi8>, tensor<3xf32>, tensor<3xi64>) -> tensor<{shape}xf32>"""


_TURN = """%e = tensor.empty() : tensor<3x2xi8>
        %t = linalg.transpose ins(%q : tensor<2x3xi8>) outs(%e : tensor<3x2xi8>) permutation = [1, 0]"""
_ROUNDED = """%e = tensor.empty() : tensor<2x3xi8>
        %q = linalg.generic {indexing_maps = [affine_map<(a, b) -> (a, b)>, affine_map<(a, b) -> (a, b)>],
                             iterator_types = ["parallel", "parallel"]}
            ins(%x : tensor<2x3xf32>) outs(%e : tensor<2x3xi8>) {
        ^bb0(%v: f32, %o: i8):
          %i = arith.fptosi %v : f32 to i32
          %n = arith.trunci %i : i32 to i8
          linalg.yield %n : i8
        } -> tensor<2x3xi8>"""


def _quantized_bundle(authored_bundle, body, result, expected, zero_point):
    arguments = {"x": np.array([[-40, -0.3, 0.5], [3, 31.9, 90]], np.float32), "s": np.array(0.25, np.float32),
                 "z": np.array(zero_point), "cs": np.array([0.5, 0.25, 3], np.float32), "cz": np.array([3, -5, 128])}
    return authored_bundle(f"""
    builtin.module {{
      func.func @forward(%x: tensor<2x3xf32>, %s: tensor<f32>, %z: tensor<i64>, %cs: tensor<3xf32>, %cz: tensor<3xi64>)
          -> {result} {{
        {body}
        func.return %y : {result}
      }}
    }}""", arguments, [expected]), list(arguments.values())


@pytest.mark.parametrize("zero_point,output,bounds,channels", [
    (-3, "int8", (-128, 127), None), (128, "uint8", (0, 255), None), (0, "uint8", (0, 100), None),
    (-3, "int8", (-128, 127), 0), (128, "uint8", (0, 255), 0)])
def test_a_kept_dequantize_runs_on_the_host(authored_bundle, tmp_path, zero_point, output, bounds, channels):
    from merlin.verification.native import compile_program, execute
    from merlin.verification.reference import evaluate

    x = np.array([[-40, -0.3, 0.5], [3, 31.9, 90]], np.float32)
    codes = np.clip(np.rint(x / 0.25) + zero_point, *bounds).T
    if channels is None:
        expected = (codes - zero_point) * 0.25
    else:
        expected = (codes - np.array([[3], [-5], [128]])) * np.array([[0.5], [0.25], [3]])
    body = "\n        ".join((_quantize("q", bounds, output), _TURN, _dequantize("y", "t", bounds, "3x2", channels)))
    root, arguments = _quantized_bundle(authored_bundle, body, "tensor<3x2xf32>", expected.astype(np.float32), zero_point)

    (program,) = prepare(open_bundle(root))
    for module in (ir.parse(program.received_text), program.module):
        np.testing.assert_array_equal(evaluate(module, arguments)[0], expected.astype(np.float32), strict=True)
    _require_host_tools()
    compiled = compile_program(program.prepared_text, tmp_path / "native")
    np.testing.assert_array_equal(execute(compiled, arguments, repeats=1)[0][0], expected.astype(np.float32))


@pytest.mark.parametrize("channels", [None, 1])
@pytest.mark.parametrize("codes,bounds", [
    (_quantize("q", (0, 255), "uint8"), (0, 127)),  # codes above 127 would read as negative
    (_quantize("q", (0, 255), "uint8"), (-128, 127)),
    (_quantize("q", (0, 255), "uint8"), None),
    (_quantize("q", (-128, 127), "int8"), (0, 255)),
    (_ROUNDED, (0, 127)),  # nothing states the sign
])
def test_a_dequantize_whose_range_hides_the_sign_is_refused(authored_bundle, codes, bounds, channels):
    body = codes + "\n        " + _dequantize("y", "q", bounds, channels=channels)
    root, _ = _quantized_bundle(authored_bundle, body, "tensor<2x3xf32>", np.zeros((2, 3), np.float32), 0)
    with pytest.raises(FrontendRefusal, match="dequantize_per_.*(sign of the codes|codes are unsigned)") as error:
        prepare(open_bundle(root))
    assert _errors(error.value) == {("C12", "received")}


_UNSIGNED = """
    builtin.module {{
      func.func @forward(%w: tensor<2x3xi8>, %s: tensor<3xf32>, %z: tensor<3xi64>) -> (tensor<2x3xf32>, tensor<2x3xi8>) {{
        %y = "quant_ext.dequantize_per_channel"(%w, %s, %z)
            <{{axis = 1 : i64, quant_min = 0 : i64, quant_max = {high} : i64}}>
            : (tensor<2x3xi8>, tensor<3xf32>, tensor<3xi64>) -> tensor<2x3xf32>
        func.return %y, %w : tensor<2x3xf32>, tensor<2x3xi8>
      }}
    }}"""


def test_uint8_arguments_and_results_use_byte_storage(authored_bundle, tmp_path):
    from merlin.verification.native import native_check
    from merlin.verification.numerical import verify_program

    codes = np.array([[0, 127, 128], [200, 255, 3]], np.uint8)
    scales, zeros = np.array([0.5, 0.25, 3], np.float32), np.array([128, 0, 255])
    golden = ((codes.astype(np.int64) - zeros) * scales).astype(np.float32)
    root = authored_bundle(_UNSIGNED.format(high=255), {"w": codes, "s": scales, "z": zeros}, [golden, codes])
    (program,) = prepare(open_bundle(root))
    report = verify_program(root, "forward", program.received_text, program.prepared_text)
    assert report["ok"] and [row["exact"] for row in report["capture"]] == [True, True]
    _require_host_tools()
    report = native_check(root, "forward", program.prepared_text, tmp_path / "native", repeats=1)
    assert [row["exact"] for row in report["outputs"]] == [True, True]


def test_uint8_codes_read_with_a_signed_range_are_refused(authored_bundle):
    arguments = {"w": np.full((2, 3), 200, np.uint8), "s": np.ones(3, np.float32), "z": np.zeros(3, np.int64)}
    root = authored_bundle(_UNSIGNED.format(high=127), arguments, [np.full((2, 3), 200, np.float32), arguments["w"]])
    with pytest.raises(FrontendRefusal, match="sign of the codes"):
        prepare(open_bundle(root))


def test_an_unregistered_op_is_refused_by_name(authored_bundle):
    body = """%y = "quant_ext.quantize_per_channel"(%x, %cs, %cz) <{axis = 1 : i64}>
        : (tensor<2x3xf32>, tensor<3xf32>, tensor<3xi64>) -> tensor<2x3xi8>"""
    root, _ = _quantized_bundle(authored_bundle, body, "tensor<2x3xi8>", np.zeros((2, 3), np.int8), 0)
    with pytest.raises(FrontendRefusal, match="C03 .*: quant_ext.quantize_per_channel"):
        prepare(open_bundle(root))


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


def test_format_policy_checks_recipe_sites_and_integer_census(bundle_copy):
    import json

    from merlin.compiler.frontend.bundle import BundleError
    from merlin.infra.artifacts import file_sha256

    root, _ = bundle_copy("int8")
    path = root / "bundle.json"
    manifest = json.loads(path.read_bytes())
    formats = {"a": "byte", "b": "byte", "c": "sum"}
    policy = {"schema": "format_policy", "choices": {"product": formats}, "default": "product",
              "formats": {"byte": {"kind": "signed_integer", "bits": 8},
                          "sum": {"kind": "signed_integer", "bits": 32}}}
    recipe = root / "recipe.json"
    recipe.write_text(json.dumps(policy))
    manifest["format"] = "policy"
    manifest["quantization"] = {"recipe": {"schema": "format_policy", "path": recipe.name,
                                          "sha256": file_sha256(recipe)}}
    program = manifest["programs"][0]
    program["quantization"]["sites"] = [{"choice": "product", "formats": formats}]
    path.write_text(json.dumps(manifest))
    prepared, = prepare(open_bundle(root))
    assert prepared.census["prepared"]["integer_contractions"] == 3

    program["census"]["integer_contractions"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(FrontendRefusal, match="C10"):
        prepare(open_bundle(root))
    formats["a"] = "sum"
    path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="site formats"):
        open_bundle(root)
    recipe.write_text("{}")
    with pytest.raises(BundleError, match="recorded sha256"):
        open_bundle(root)
