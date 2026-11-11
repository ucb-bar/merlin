"""Typed scalar SSA, exact binary64 checks and explicit source limitations."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.reference import TensorValue, evaluate_graph


def program(inputs, result, body, size=8):
    shape = size if isinstance(size, tuple) else (size,)
    dimensions = "x".join(map(str, shape))
    tensors = [f"tensor<{dimensions}x{dtype}>" for dtype in inputs]
    output = f"tensor<{dimensions}x{result}>"
    args = ", ".join(f"%arg{i}: {t}" for i, t in enumerate(tensors))
    values = ", ".join(f"%arg{i}" for i in range(len(inputs)))
    types = ", ".join(tensors)
    indices = ",".join(f"d{i}" for i in range(len(shape)))
    maps = ", ".join([f"affine_map<({indices}) -> ({indices})>"] * (len(inputs) + 1))
    iterators = ", ".join(['"parallel"'] * len(shape))
    scalar_args = ", ".join([*(f"%x{i}: {t}" for i, t in enumerate(inputs)), f"%unused: {result}"])
    return f"""module {{
      func.func @forward({args}) -> {output} {{
        %empty = tensor.empty() : {output}
        %result = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{iterators}]}}
          ins({values} : {types}) outs(%empty : {output}) {{
        ^bb0({scalar_args}):
          {body}
          linalg.yield %value : {result}
        }} -> {output}
        return %result : {output}
      }}
    }}"""


def translate(source):
    return translate_linalg_text(source, entry="forward", target_identity="synthetic")


@pytest.mark.parametrize("operation,constant", (("xori", "true"), ("andi", "false"), ("andi", "true")))
def test_boolean_literal_logic_preserves_exact_mask_bits(operation, constant):
    body = f"""%constant = arith.constant {constant}
      %value = arith.{operation} %x0, %constant : i1"""
    translated = translate(program(("i1",), "i1", body))
    bits = (0, 1, 1, 0, 1, 0, 0, 1)
    literal = int(constant == "true")
    expected = tuple((x ^ literal) if operation == "xori" else (x & literal) for x in bits)
    assert execute(translated, bits) == expected
    assert translated.request.nodes[-1].op == "mask"


def test_boolean_multiplication_is_exactly_conjunction():
    translated = translate(program(("i1", "i1"), "i1", "%value = arith.muli %x0, %x1 : i1"))
    assert execute(translated, (0, 0, 1, 1) * 2, (0, 1, 0, 1) * 2) == (0, 0, 0, 1) * 2


@pytest.mark.parametrize("operation", ("add", "sub", "mul", "div"))
def test_source_bf16_arithmetic_matches_independent_cpu_bf16(operation):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(129)
    left = rng.integers(0, 1 << 16, size=512, dtype=np.uint16)
    right = rng.integers(0, 1 << 16, size=512, dtype=np.uint16)
    left[:12] = [0, 0x8000, 0x3F80, 1, 0x80, 0x7F80, 0, 0x7F7F, 0x3F81, 0xBF80, 0x7F80, 0x8001]
    right[:12] = [0x8000, 0x8000, 0xBF80, 2, 0x3F00, 0x3F80, 0, 0x4000, 0x3F80, 0, 0xFF80, 0x3F00]
    function = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}[operation]
    output = function(torch.from_numpy(left).view(torch.bfloat16), torch.from_numpy(right).view(torch.bfloat16))
    expected = output.view(torch.uint16).numpy()
    valid = ((expected & 0x7F80) != 0x7F80) | ((expected & 0x7F) == 0)
    translated = translate(
        program(("bf16", "bf16"), "bf16", f"%value = arith.{operation}f %x0, %x1 : bf16", int(valid.sum()))
    )
    assert execute(translated, left[valid], right[valid]) == tuple(map(int, expected[valid]))
    assert translated.request.nodes[-1].op == f"bf16_{operation}"
    assert dict(translated.request.nodes[-1].attrs) == {"numeric_semantics": f"ieee754-bf16-{operation}-rne-v1"}
    if not valid.all():
        one = translate(program(("bf16", "bf16"), "bf16", f"%value = arith.{operation}f %x0, %x1 : bf16", 1))
        at = int(np.flatnonzero(~valid)[0])
        with pytest.raises(ValueError, match="NaN"):
            execute(one, left[at : at + 1], right[at : at + 1])


def test_large_projected_select_stays_symbolic_and_broadcasts_a_scalar_tensor():
    source = """module {
      func.func @forward(%condition: tensor<2x1xi1>, %scalar: tensor<f32>,
                         %input: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %empty = tensor.empty() : tensor<2x3xf32>
        %result = linalg.generic {indexing_maps = [affine_map<(a,b)->(a,0)>,
          affine_map<(a,b)->()>, affine_map<(a,b)->(a,b)>, affine_map<(a,b)->(a,b)>],
          iterator_types = ["parallel", "parallel"]}
          ins(%condition, %scalar, %input : tensor<2x1xi1>, tensor<f32>, tensor<2x3xf32>)
          outs(%empty : tensor<2x3xf32>) {
        ^bb0(%c: i1, %s: f32, %x: f32, %unused: f32):
          %selected = arith.select %c, %s, %x : f32
          linalg.yield %selected : f32
        } -> tensor<2x3xf32>
        return %result : tensor<2x3xf32>
      }
    }"""
    translated = translate(source)
    bits = (0, 0x80000000, 1, 0x7FC00033, 0x7F800000, 0xFF800000)
    assert execute(translated, (1, 0), (0x7FC01234,), bits) == (0x7FC01234,) * 3 + bits[3:]
    large = translate(source.replace("2x3", "2x2000000"))
    assert len(large.request.nodes) == 6
    assert not large.constants  # No expanded mask or scalar tensor is materialized.
    assert large.request.nodes[-1].type.shape == (2, 2000000)


def test_large_literal_broadcast_stores_one_element_without_expanding_values():
    from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation

    source = program(("i1",), "i1", "%one = arith.constant true\n%value = arith.xori %x0, %one : i1", (3, 700001))
    result = translate(source)
    literal = result.request.nodes[1]
    broadcast = result.request.nodes[2]
    assert literal.type.shape == ()
    assert result.request.constants[0].data_hex == "01"
    assert result.constants[literal.id].elements == (1,)
    assert broadcast.op == "gather" and broadcast.inputs == (literal.id,)
    assert broadcast.type.shape == (3, 700001)
    assert broadcast.index_maps[0].coefficients == broadcast.index_maps[0].offsets == ()
    assert broadcast.index_maps[0].loop_rank == 2
    assert type(result.request).from_record(result.request.record()).digest() == result.request.digest()
    prepared, receipt = prepare_source(result.request)
    assert prepared.constants == result.request.constants
    assert prepared.node(broadcast.id).op == "gather"
    assert receipt["deferred"] == [{"node": broadcast.id, "reason": "element_budget"}]
    assert verify_source_preparation(prepared, receipt).digest() == result.request.digest()


def test_exact_preparation_absorbs_scalar_f32_broadcast_without_dense_payloads():
    from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation

    shape = (3, 700001)
    source = program(
        ("f32", "f32", "f32"),
        "f32",
        """%literal = arith.constant -0.0 : f32
      %value = arith.addf %x0, %literal : f32""",
        shape,
    )
    result = translate(source)
    prepared, receipt = prepare_source(result.request)
    (binding,) = prepared.constants
    assert binding.data_hex == "00000080"
    assert prepared.node(binding.node_id).type.shape == ()
    assert not any(node.op == "gather" for node in prepared.nodes)
    addition = prepared.nodes[-1]
    assert addition.inputs == ("arg0", binding.node_id)
    assert addition.index_maps[1].coefficients == addition.index_maps[1].offsets == ()
    assert verify_source_preparation(prepared, receipt).digest() == result.request.digest()


def test_absorbed_scalar_f32_broadcast_preserves_signed_zero_and_infinities():
    from merlin.semantic_compiler.affine_views import fuse_affine_views, verify_affine_views

    source = program(
        ("f32", "f32", "f32"),
        "f32",
        """%literal = arith.constant -0.0 : f32
      %value = arith.addf %x0, %literal : f32""",
        (3, 7),
    )
    result = translate(source)
    fused, receipt = fuse_affine_views(result.request)
    assert verify_affine_views(fused, receipt).digest() == result.request.digest()
    bits = (0, 0x80000000, 1, 0x80000001, 0x3F800000, 0x7F800000, 0xFF800000) * 3
    inputs = {key: TensorValue(fused.node(key).type, bits) for key in ("arg0", "arg1", "arg2")}
    assert evaluate_graph(fused, inputs, constants=result.constants) == evaluate_graph(
        result.request,
        inputs,
        constants=result.constants,
    )


def test_scalar_literal_storage_retains_a_resource_limit():
    from merlin.frontends.linalg_mlir import parse_mlir_text
    from merlin.semantic_compiler.scalar_region import translate_scalar_region
    from merlin.semantic_compiler.target_binding import NativeCompilationError

    source = program(
        ("i1",),
        "i1",
        """%one = arith.constant true
      %zero = arith.constant false
      %value = arith.select %x0, %one, %zero : i1""",
        (3, 5),
    )
    op = next(op for op in parse_mlir_text(source).walk() if op.name == "linalg.generic")
    assert len(translate_scalar_region(op, ("arg0",), prefix="test", max_elements=2).constants) == 2
    with pytest.raises(NativeCompilationError, match="materialized element budget"):
        translate_scalar_region(op, ("arg0",), prefix="test", max_elements=1)
    with pytest.raises(NativeCompilationError, match="materialized element budget"):
        translate_scalar_region(op, ("arg0",), prefix="test", max_elements=0)


@pytest.mark.parametrize("shape", [(7,), (2, 3, 5), (1, 7, 3)])
@pytest.mark.parametrize(
    "dtype,literal,encoding,payload,bits",
    [
        ("f32", "-0.0 : f32", "f32-le-raw", "00000080", 0x80000000),
        ("f64", "-0.0 : f64", "f64-le-raw", "0000000000000080", 1 << 63),
        ("bf16", "-0.0 : bf16", "bf16-le-raw", "0080", 0x8000),
        ("i64", "-7 : i64", "i64-le", "f9ffffffffffffff", -7),
        ("i1", "true", "i1-raw", "01", 1),
    ],
)
def test_literal_broadcast_preserves_exact_encoding_and_tail_coordinates(
    shape, dtype, literal, encoding, payload, bits
):
    from math import prod

    result = translate(program(("i1", dtype, dtype), dtype, f"%value = arith.constant {literal}", shape))
    (binding,) = result.request.constants
    assert binding.encoding == encoding and binding.data_hex == payload
    assert result.constants[binding.node_id].elements == (bits,)
    assert execute(result, (1,) * prod(shape), (0,) * prod(shape), (0,) * prod(shape)) == (bits,) * prod(shape)


@pytest.mark.parametrize("dtype,literal", [("f32", "0x7FC00001"), ("f64", "0x7FF8000000000001"), ("bf16", "0x7FC0")])
def test_scalar_literal_nan_payload_remains_unqualified(dtype, literal):
    with pytest.raises(ValueError, match="NaN payload"):
        translate(program(("i1", dtype, dtype), dtype, f"%value = arith.constant {literal} : {dtype}", (3, 5)))


def execute(translated, *arrays):
    request = translated.request
    return evaluate_graph(
        request,
        {
            f"arg{i}": TensorValue(request.node(f"arg{i}").type, tuple(map(int, array)))
            for i, array in enumerate(arrays)
        },
        constants=translated.constants,
    )[0].elements


def test_ordered_clamp_preserves_nan_payloads_and_equal_signed_zero():
    body = """%limit = arith.constant -0.0 : f32
      %above = arith.cmpf ogt, %x0, %limit : f32
      %value = arith.select %above, %limit, %x0 : f32"""
    translated = translate(program(("f32",), "f32", body))
    bits = (0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC01234, 1)
    assert execute(translated, bits) == (
        0,
        0x80000000,
        0x80000000,
        0xBF800000,
        0x80000000,
        0xFF800000,
        0x7FC01234,
        0x80000000,
    )
    assert [n.op for n in translated.request.nodes[1:]] == ["constant", "gather", "mask", "select"]
    assert type(translated.request).from_record(translated.request.record()).digest() == translated.request.digest()


def test_torchao_two_sided_clamp_keeps_both_ordered_comparisons():
    body = """%lower = arith.constant -448.0 : f32
      %below = arith.cmpf olt, %x0, %lower : f32
      %at_least_lower = arith.select %below, %lower, %x0 : f32
      %upper = arith.constant 448.0 : f32
      %above = arith.cmpf ogt, %at_least_lower, %upper : f32
      %value = arith.select %above, %upper, %at_least_lower : f32"""
    source = f"""module {{
      func.func @forward(%arg0: tensor<8xf32>) -> tensor<8xf32> {{
        %empty = tensor.empty() : tensor<8xf32>
        %result = "linalg.generic"(%arg0, %empty) <{{indexing_maps = [
          affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = [#linalg.iterator_type<parallel>],
          operandSegmentSizes = array<i32: 1, 1>}}> ({{
          ^bb0(%x0: f32, %unused: f32):
            {body}
            "linalg.yield"(%value) : (f32) -> ()
        }}) {{prov.aten = "aten.clamp.default"}} :
          (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
        func.return %result : tensor<8xf32>
      }}
    }}"""
    translated = translate(source)
    values = np.array([-1000, -448, -1, -0.0, 0, 1, 448, 1000], dtype=np.float32)
    expected = np.clip(values, -448, 448).view(np.uint32)
    assert execute(translated, values.view(np.uint32)) == tuple(map(int, expected))
    assert [node.op for node in translated.request.nodes if node.op in {"mask", "select"}] == [
        "mask",
        "select",
        "mask",
        "select",
    ]
    with pytest.raises(ValueError, match="admitted semantic decomposition"):
        translate(source.replace('{prov.aten = "aten.clamp.default"}', "{}"))


@pytest.mark.parametrize("operation", ("add", "sub", "mul", "div"))
def test_binary64_matches_native_rounding_on_seeded_bits_and_boundaries(operation):
    rng = np.random.default_rng(837)
    left = rng.integers(0, 1 << 64, size=256, dtype=np.uint64)
    right = rng.integers(0, 1 << 64, size=256, dtype=np.uint64)
    # Add cancellation, both zeros, infinities and the normal/subnormal boundary.
    left[:8] = [0, 1 << 63, 0x3FF0000000000000, 1, 0x0010000000000000, 0x7FF0000000000000, 0, 0x7FEFFFFFFFFFFFFF]
    right[:8] = [1 << 63, 1 << 63, 0xBFF0000000000000, 2, 0x3FE0000000000000, 0x3FF0000000000000, 0, 0x4000000000000000]
    with np.errstate(all="ignore"):
        expected = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[operation](
            left.view(np.float64), right.view(np.float64)
        )
    valid = ~np.isnan(expected)
    source = program(("f64", "f64"), "f64", f"%value = arith.{operation}f %x0, %x1 : f64", int(valid.sum()))
    translated = translate(source)
    assert execute(translated, left[valid], right[valid]) == tuple(map(int, expected[valid].view(np.uint64)))
    if not valid.all():
        one = translate(program(("f64", "f64"), "f64", f"%value = arith.{operation}f %x0, %x1 : f64", 1))
        at = int(np.flatnonzero(~valid)[0])
        with pytest.raises(ValueError, match="NaN"):
            execute(one, left[at : at + 1], right[at : at + 1])


def test_float_casts_preserve_width_rounding_and_signed_zero():
    values = np.array([0, 1, -1, (1 << 53) + 1, (1 << 53) + 3, -(1 << 63), (1 << 63) - 1, 7], dtype=np.int64)
    cast = translate(program(("i64",), "f64", "%value = arith.sitofp %x0 : i64 to f64"))
    assert execute(cast, values) == tuple(map(int, values.astype(np.float64).view(np.uint64)))
    doubles = np.array(
        [0.0, -0.0, 1.0 + 2.0**-24, 1.0 + 3 * 2.0**-24, 2.0**-149, 2.0**-150, float("inf"), -1.0e300], dtype=np.float64
    )
    narrow = translate(program(("f64",), "f32", "%value = arith.truncf %x0 : f64 to f32"))
    with np.errstate(over="ignore"):
        expected = doubles.astype(np.float32).view(np.uint32)
    assert execute(narrow, doubles.view(np.uint64)) == tuple(map(int, expected))
    nodes = tuple(
        replace(n, attrs=(("numeric_semantics", "wrong-rounding"),)) if n.op == "f64_to_f32" else n
        for n in narrow.request.nodes
    )
    with pytest.raises(ValueError, match="policy"):
        execute(replace(narrow, request=replace(narrow.request, nodes=nodes)), doubles.view(np.uint64))


def test_mixed_bf16_f32_region_retains_widening_before_multiplication():
    translated = translate(
        program(
            ("bf16", "f32"),
            "f32",
            """%wide = arith.extf %x0 : bf16 to f32
      %value = arith.mulf %wide, %x1 : f32""",
        )
    )
    source = np.array([0x3F80, 0xBF80, 0, 0x8000, 0x3F81, 0x3F7F, 1, 0x7F7F], dtype=np.uint16)
    factors = np.array([1, -2, 3, -4, 1.5, -2.5, 1, 0.5], dtype=np.float32)
    expected = (source.astype(np.uint32) << 16).view(np.float32) * factors
    assert execute(translated, source, factors.view(np.uint32)) == tuple(map(int, expected.view(np.uint32)))
    assert [node.op for node in translated.request.nodes[-2:]] == ["bf16_to_f32", "f32_mul"]


def test_signed_i64_pointwise_cast_keeps_its_own_f32_rounding():
    source = np.array([0, -1, (1 << 24) + 1, (1 << 24) + 3, -(1 << 63), (1 << 63) - 1, 1, -7], dtype=np.int64)
    translated = translate(program(("i64",), "f32", "%value = arith.sitofp %x0 : i64 to f32"))
    assert execute(translated, source) == tuple(map(int, source.astype(np.float32).view(np.uint32)))


@pytest.mark.parametrize("operation,inputs", (("sin", ("f32",)), ("cos", ("f32",)), ("powf", ("f32", "f32"))))
def test_positional_math_preserves_source_type_without_granting_an_implementation(operation, inputs):
    operands = "%x0, %x1" if len(inputs) == 2 else "%x0"
    translated = translate(program(inputs, "f32", f"%value = math.{operation} {operands} : f32"))
    graph = translated.request
    node = graph.nodes[-1]
    assert node.op == f"source_f32_{operation}_unqualified"
    assert dict(node.attrs) == {"numeric_semantics": f"source-f32-{operation}-unqualified-v1"}
    assert node.inputs == tuple(f"arg{i}" for i in range(len(inputs)))
    assert type(graph).from_record(graph.record()).digest() == graph.digest()
    with pytest.raises(ValueError):
        execute(translated, *((0,) * 8 for _ in inputs))


def test_bf16_cast_and_float_to_integer_keep_their_own_rounding():
    values = (0, 0x80000000, 0x3F808000, 0x3F818000, 0x00008000, 0x00008001, 0xBF818000, 0x7F800000)
    cast = translate(program(("f32",), "bf16", "%value = arith.truncf %x0 : f32 to bf16"))
    assert execute(cast, values) == (0, 0x8000, 0x3F80, 0x3F82, 0, 1, 0xBF82, 0x7F80)
    integers = translate(program(("f64",), "i64", "%value = arith.fptosi %x0 : f64 to i64", 3))
    assert execute(integers, np.array([-2.9, 0.0, 3.1], dtype=np.float64).view(np.uint64)) == (-2, 0, 3)
    with pytest.raises(ValueError, match="defined domain"):
        execute(integers, np.array([0.0, float("inf"), 0.0], dtype=np.float64).view(np.uint64))


def test_binary64_constants_and_unqualified_intrinsics_are_explicit():
    source = """module {
      func.func @forward() -> tensor<2xf64> {
        %negative_zero = arith.constant -0.0 : f64
        %values = tensor.splat %negative_zero : tensor<2xf64>
        return %values : tensor<2xf64>
      }
    }"""
    translated = translate(source)
    assert translated.request.constants[0].encoding == "f64-le-raw"
    assert execute(translated) == (1 << 63, 1 << 63)
    pow_ = translate(program(("f64", "f64"), "f64", "%value = math.powf %x0, %x1 : f64", 1))
    assert pow_.request.nodes[-1].op == "source_f64_powf_unqualified"
    with pytest.raises(ValueError, match="source"):
        execute(pow_, (0x4000000000000000,), (0x4008000000000000,))


def test_projected_operands_and_integer_wrap_preserve_source_geometry():
    source = """module {
      func.func @forward(%rows: tensor<2x1xf64>, %columns: tensor<1x3xf64>) -> tensor<2x3xf64> {
        %empty = tensor.empty() : tensor<2x3xf64>
        %sum = linalg.generic {indexing_maps = [affine_map<(i,j)->(i,0)>,
          affine_map<(i,j)->(0,j)>, affine_map<(i,j)->(i,j)>], iterator_types = ["parallel", "parallel"]}
          ins(%rows, %columns : tensor<2x1xf64>, tensor<1x3xf64>) outs(%empty : tensor<2x3xf64>) {
        ^bb0(%a: f64, %b: f64, %unused: f64):
          %next = arith.addf %a, %b : f64
          linalg.yield %next : f64
        } -> tensor<2x3xf64>
        return %sum : tensor<2x3xf64>
      }
    }"""
    translated = translate(source)
    a, b = np.array([2.0, -4.0]), np.array([1.0, 2.0, 8.0])
    assert execute(translated, a.view(np.uint64), b.view(np.uint64)) == tuple(
        map(int, (a[:, None] + b[None, :]).ravel().view(np.uint64))
    )
    assert sum(n.op == "gather" for n in translated.request.nodes) == 2
    subtract = translate(program(("i64", "i64"), "i64", "%value = arith.subi %x0, %x1 : i64", 2))
    assert execute(subtract, (-(1 << 63), 7), (1, 8)) == ((1 << 63) - 1, -1)


@pytest.mark.parametrize("literal,expected", [("true", (1, 1, 1)), ("false", (0, 0, 0))])
def test_boolean_constants_use_canonical_logical_bytes(literal, expected):
    source = f"""module {{func.func @forward() -> tensor<3xi1> {{
      %value = arith.constant {literal}
      %tensor = tensor.splat %value : tensor<3xi1>
      return %tensor : tensor<3xi1>
    }}}}"""
    result = translate(source)
    assert execute(result) == expected
    assert result.request.constants[0].data_hex == bytes(expected).hex()
    assert type(result.request).from_record(result.request.record()).digest() == result.request.digest()
    dense = translate("""module {func.func @forward() -> tensor<3xi1> {
      %values = arith.constant dense<[true, false, true]> : tensor<3xi1>
      return %values : tensor<3xi1>
    }}""")
    assert execute(dense) == (1, 0, 1)


def test_boolean_projection_preserves_each_runtime_mask_bit():
    source = """module {func.func @forward(%mask: tensor<1x1x3xi1>) -> tensor<1x2x3xi1> {
      %empty = tensor.empty() : tensor<1x2x3xi1>
      %expanded = linalg.generic {indexing_maps = [affine_map<(a,b,c)->(a,0,c)>,
        affine_map<(a,b,c)->(a,b,c)>], iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%mask : tensor<1x1x3xi1>) outs(%empty : tensor<1x2x3xi1>) {
      ^bb0(%value: i1, %unused: i1):
        linalg.yield %value : i1
      } -> tensor<1x2x3xi1>
      return %expanded : tensor<1x2x3xi1>
    }}"""
    translated = translate(source)
    assert execute(translated, (1, 0, 1)) == (1, 0, 1, 1, 0, 1)


def test_single_operand_concat_is_a_checked_identity():
    source = """module {func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
      %result = tensor.concat dim(1) %x : (tensor<2x3xf32>) -> tensor<2x3xf32>
      return %result : tensor<2x3xf32>
    }}"""
    result = translate(source)
    bits = (0, 0x80000000, 0x7FC01234, 1, 0x7F800000, 0xBF800000)
    assert execute(result, bits) == bits
    assert result.request.nodes[-1].op == "identity"
    with pytest.raises(ValueError):
        translate(source.replace("dim(1)", "dim(2)"))


def test_rank_zero_integer_reduction_preserves_the_scalar_accumulator_map():
    source = """module {func.func @forward(%x: tensor<4xi64>) -> tensor<i64> {
      %zero = arith.constant 0 : i64
      %init = tensor.splat %zero : tensor<i64>
      %sum = linalg.reduce ins(%x : tensor<4xi64>) outs(%init : tensor<i64>)
        dimensions = [0] (%value: i64, %acc: i64) {
          %next = arith.addi %value, %acc : i64
          linalg.yield %next : i64
        }
      return %sum : tensor<i64>
    }}"""
    translated = translate(source)
    assert execute(translated, ((1 << 63) - 1, 1, -3, 4)) == (-(1 << 63) + 1,)
    assert translated.request.nodes[-1].index_maps[-1].coefficients == ()
    assert type(translated.request).from_record(translated.request.record()).digest() == translated.request.digest()


@pytest.mark.parametrize("right,predicate", [(False, "ult"), (True, "ule")])
def test_literal_bucketize_count_handles_duplicate_limits_nan_and_infinities(right, predicate):
    source = f"""module {{func.func @forward(%input: tensor<8xf32>) -> tensor<8xi64> {{
      %limits = arith.constant dense<[0.0, 0.25, 0.25, 1.0]> : tensor<4xf32>
      %zero = arith.constant 0 : i64
      %one = arith.constant 1 : i64
      %init = tensor.splat %zero : tensor<8xi64>
      %result = linalg.generic {{indexing_maps = [affine_map<(i,k)->(i)>,
        affine_map<(i,k)->(k)>, affine_map<(i,k)->(i)>], iterator_types = ["parallel", "reduction"]}}
        ins(%input, %limits : tensor<8xf32>, tensor<4xf32>) outs(%init : tensor<8xi64>) {{
      ^bb0(%value: f32, %boundary: f32, %acc: i64):
        %less = arith.cmpf {predicate}, %boundary, %value : f32
        %increment = arith.select %less, %one, %zero : i64
        %next = arith.addi %acc, %increment : i64
        linalg.yield %next : i64
      }} -> tensor<8xi64>
      return %result : tensor<8xi64>
    }}}}"""
    values = np.array([-np.inf, -0.0, 0.0, 0.25, 0.5, 1.0, np.inf, np.nan], dtype=np.float32)
    result = translate(source)
    expected = np.searchsorted(
        np.array([0.0, 0.25, 0.25, 1.0], dtype=np.float32), values, side="right" if right else "left"
    )
    assert execute(result, values.view(np.uint32)) == tuple(map(int, expected))
    assert dict(result.request.nodes[-1].attrs)["right"] is right
    for old, new in (
        ("0.0, 0.25, 0.25, 1.0", "0.0, 1.0, 0.25, 0.25"),
        ("arith.constant 0 : i64", "arith.constant 1 : i64"),
        (f"cmpf {predicate}", "cmpf olt"),
    ):
        with pytest.raises(ValueError):
            translate(source.replace(old, new))


@pytest.mark.parametrize(
    "body",
    (
        "%value = arith.addf %x0, %unused : f64",
        "%value = arith.addf %x0, %x0 fastmath<reassoc> : f64",
        "%value = arith.maximumf %x0, %x0 : f64",
    ),
)
def test_unknown_or_uninitialized_scalar_computation_is_refused(body):
    with pytest.raises(ValueError):
        translate(program(("f64",), "f64", body))
