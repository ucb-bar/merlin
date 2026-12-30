"""Signless integers of the reference interpreter: MLIR reads them as signed or unsigned by the operation."""

import numpy as np
import pytest

from merlin.verification import reference


def scalar(expression, *values):
    """The result of one scalar operation over constants, ``%a`` and ``%b`` in ``expression``."""
    constants = "\n".join(f"%{name} = arith.constant {value}" for name, value in zip("ab", values))
    result = expression.split(" to ")[-1].split(" : ")[-1] if "cmpi" not in expression else "i1"
    return reference.evaluate(reference.parse(f"""
    builtin.module {{
      func.func @forward() -> {result} {{
        {constants}
        %r = {expression}
        func.return %r : {result}
      }}
    }}"""), [])[0].item()


@pytest.mark.parametrize("width", ["i4", "i8", "i32", "i64", "index"])
@pytest.mark.parametrize("predicate, expected", [("ult", False), ("ule", False), ("ugt", True), ("uge", True)])
def test_an_unsigned_comparison_takes_a_negative_value_as_a_large_one(width, predicate, expected):
    assert scalar(f"arith.cmpi {predicate}, %a, %b : {width}", f"-5 : {width}", f"1 : {width}") is expected


def test_a_relu_with_an_unsigned_comparison_differs_from_a_relu():
    text = """
    builtin.module {
      func.func @forward(%x: tensor<3xi32>) -> tensor<3xi32> {
        %out = tensor.empty() : tensor<3xi32>
        %r = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]
        } ins(%x : tensor<3xi32>) outs(%out : tensor<3xi32>) {
        ^bb0(%value: i32, %unused: i32):
          %zero = arith.constant 0 : i32
          %above = arith.cmpi sgt, %value, %zero : i32
          %kept = arith.select %above, %value, %zero : i32
          linalg.yield %kept : i32
        } -> tensor<3xi32>
        func.return %r : tensor<3xi32>
      }
    }"""
    values = [np.array([-5, 0, 5], np.int32)]
    assert reference.evaluate(reference.parse(text), values)[0].tolist() == [0, 0, 5]
    assert reference.evaluate(reference.parse(text.replace("sgt", "ugt")), values)[0].tolist() == [-5, 0, 5]


@pytest.mark.parametrize("expression, expected", [
    ("arith.extsi %a : i1 to i32", -1), ("arith.index_cast %a : i1 to index", -1), ("arith.sitofp %a : i1 to f32", -1.0),
    ("arith.extui %a : i1 to i32", 1), ("arith.uitofp %a : i1 to f32", 1.0),
])
def test_a_true_i1_is_minus_one_where_it_is_read_as_signed(expression, expected):
    assert scalar(expression, "true") == expected


@pytest.mark.parametrize("expression, expected", [
    ("arith.addi %a, %b : i1", True), ("arith.addi %a, %a : i1", False), ("arith.subi %b, %a : i1", True),
    ("arith.maxsi %a, %b : i1", False), ("arith.minsi %a, %b : i1", True), ("arith.maxui %a, %b : i1", True),
    ("arith.cmpi slt, %a, %b : i1", True), ("arith.cmpi ult, %a, %b : i1", False),
])
def test_arithmetic_and_order_of_i1(expression, expected):
    assert scalar(expression, "true", "false") is expected


@pytest.mark.parametrize("expression, a, b, expected", [
    ("arith.addi %a, %b : i4", 7, 7, -2), ("arith.subi %a, %b : i4", -8, 1, 7), ("arith.muli %a, %b : i4", 5, 3, -1),
    ("arith.shli %a, %b : i4", 5, 1, -6), ("arith.shrui %a, %b : i4", -8, 0, -8), ("arith.divui %a, %b : i4", -8, 1, -8),
    ("arith.remui %a, %b : i4", -7, -6, -7), ("math.absi %a : i4", -8, 0, -8), ("arith.addi %a, %b : i6", 31, 1, -32),
])
def test_a_narrow_result_wraps_at_its_width(expression, a, b, expected):
    width = expression[-2:]
    assert scalar(expression, f"{a} : {width}", f"{b} : {width}") == expected


@pytest.mark.parametrize("expression, value, expected", [
    ("arith.trunci %a : i32 to i1", 2, False), ("arith.trunci %a : i32 to i4", 9, -7), ("arith.index_cast %a : index to i4", 17, 1),
    ("arith.extui %a : i4 to i6", -1, 15), ("arith.extsi %a : i4 to i6", -1, -1),
])
def test_a_conversion_to_a_narrow_type_wraps(expression, value, expected):
    assert scalar(expression, f"{value} : {expression.split(' : ')[1].split()[0]}") == expected


@pytest.mark.parametrize("width, least", [("i4", -8), ("i8", -128), ("i32", -1 << 31), ("i64", -1 << 63)])
@pytest.mark.parametrize("name", ["divsi", "floordivsi"])
def test_a_signed_division_that_overflows_is_refused(name, width, least):
    with pytest.raises(reference.ReferenceError, match=f"{name} of the least value by -1"):
        scalar(f"arith.{name} %a, %b : {width}", f"{least} : {width}", f"-1 : {width}")
    assert scalar(f"arith.{name} %a, %b : {width}", f"{least + 1} : {width}", f"-1 : {width}") == -least - 1


@pytest.mark.parametrize("width, value", [("i1", "1.0"), ("i4", "8.0"), ("i4", "0x7FC00000"), ("i6", "-33.0")])
def test_a_float_outside_a_narrow_integer_is_refused(width, value):
    with pytest.raises(reference.ReferenceError, match=f"outside {width}"):
        scalar(f"arith.fptosi %a : f32 to {width}", f"{value} : f32")
    assert scalar("arith.fptosi %a : f32 to i4", "-8.9 : f32") == -8


@pytest.mark.parametrize("combiner, expected", [("addi", True), ("maxsi", False), ("minsi", True), ("ori", True)])
@pytest.mark.parametrize("form", ["generic", "reduce"])
def test_a_reduction_of_i1_combines_as_its_operation_does(form, combiner, expected):
    body = f"%n = arith.{combiner} %x, %t : i1\nlinalg.yield %n : i1"
    reduction = {
        "generic": f"""linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
            iterator_types = ["reduction"]}} ins(%v : tensor<4xi1>) outs(%i : tensor<i1>) {{
          ^bb0(%x: i1, %t: i1):
            {body}
          }} -> tensor<i1>""",
        "reduce": f"""linalg.reduce ins(%v : tensor<4xi1>) outs(%i : tensor<i1>) dimensions = [0]
          (%x: i1, %t: i1) {{
            {body}
          }}""",
    }[form]
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%v: tensor<4xi1>, %i: tensor<i1>) -> tensor<i1> {{
        %r = {reduction}
        func.return %r : tensor<i1>
      }}
    }}""")
    initial = np.array(False)
    assert reference.evaluate(module, [np.array([True, True, True, False]), initial])[0].item() is expected


@pytest.mark.parametrize("result, dtype", [("i32", np.int32), ("f32", np.float32)])
def test_a_matmul_widens_its_operands_before_the_product(result, dtype):
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%a: tensor<1x2xi8>, %b: tensor<2x1xi8>, %c: tensor<1x1x{result}>) -> tensor<1x1x{result}> {{
        %r = linalg.matmul ins(%a, %b : tensor<1x2xi8>, tensor<2x1xi8>) outs(%c : tensor<1x1x{result}>)
            -> tensor<1x1x{result}>
        func.return %r : tensor<1x1x{result}>
      }}
    }}""")
    a, b = np.array([[100, -128]], np.int8), np.array([[100], [127]], np.int8)
    assert reference.evaluate(module, [a, b, np.ones((1, 1), dtype)])[0].tolist() == [[100 * 100 - 128 * 127 + 1]]


@pytest.mark.parametrize("operand, dtype", [("i1", np.bool_), ("i8", np.int8)])
def test_a_matmul_with_an_i1_result_is_refused(operand, dtype):
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%a: tensor<1x2x{operand}>, %b: tensor<2x1x{operand}>, %c: tensor<1x1xi1>) -> tensor<1x1xi1> {{
        %r = linalg.matmul ins(%a, %b : tensor<1x2x{operand}>, tensor<2x1x{operand}>) outs(%c : tensor<1x1xi1>)
            -> tensor<1x1xi1>
        func.return %r : tensor<1x1xi1>
      }}
    }}""")
    with pytest.raises(reference.ReferenceError, match="a matmul with an i1 result is not evaluated"):
        reference.evaluate(module, [np.ones((1, 2), dtype), np.ones((2, 1), dtype), np.zeros((1, 1), np.bool_)])


@pytest.mark.parametrize("index", [-1, 3])
@pytest.mark.parametrize("access", ["extract", "insert"])
def test_an_index_outside_the_tensor_is_refused(access, index):
    operation = {"extract": "tensor.extract %x[%i] : tensor<3xi32>",
                 "insert": "tensor.insert %one into %x[%i] : tensor<3xi32>"}[access]
    result = {"extract": "i32", "insert": "tensor<3xi32>"}[access]
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%x: tensor<3xi32>, %i: index) -> {result} {{
        %one = arith.constant 1 : i32
        %r = {operation}
        func.return %r : {result}
      }}
    }}""")
    values = np.array([4, 5, 6], np.int32)
    reference.evaluate(module, [values, np.int64(2)])
    with pytest.raises(reference.ReferenceError, match="an index outside"):
        reference.evaluate(module, [values, np.int64(index)])


@pytest.mark.parametrize("expression", ["d0 - 1", "d0 + 1"])
def test_an_indexing_map_that_leaves_its_operand_is_refused(expression):
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%x: tensor<3xi32>, %o: tensor<3xi32>) -> tensor<3xi32> {{
        %r = linalg.generic {{indexing_maps = [affine_map<(d0) -> ({expression})>, affine_map<(d0) -> (d0)>],
            iterator_types = ["parallel"]}} ins(%x : tensor<3xi32>) outs(%o : tensor<3xi32>) {{
        ^bb0(%v: i32, %u: i32):
          linalg.yield %v : i32
        }} -> tensor<3xi32>
        func.return %r : tensor<3xi32>
      }}
    }}""")
    with pytest.raises(reference.ReferenceError, match="an index outside"):
        reference.evaluate(module, [np.arange(3, dtype=np.int32), np.zeros(3, np.int32)])


def test_a_contraction_of_the_least_i32_sums_exactly():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<2xi32>, %o: tensor<i32>) -> tensor<i32> {
        %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
            iterator_types = ["reduction"]} ins(%a, %a : tensor<2xi32>, tensor<2xi32>) outs(%o : tensor<i32>) {
        ^bb0(%x: i32, %y: i32, %s: i32):
          %p = arith.muli %x, %y : i32
          %t = arith.addi %p, %s : i32
          linalg.yield %t : i32
        } -> tensor<i32>
        func.return %r : tensor<i32>
      }
    }""")
    values = [np.array([-1 << 31, 1], np.int32), np.zeros((), np.int32)]
    assert reference.evaluate(module, values)[0].tolist() == 1


@pytest.mark.parametrize("cast", ["signed", "unsigned"])
def test_a_matmul_with_an_unsigned_cast_is_refused(cast):
    types = "tensor<1x1xi8>, tensor<1x1xi8>"
    module = reference.parse(f"""
    builtin.module {{
      func.func @forward(%a: tensor<1x1xi8>, %b: tensor<1x1xi8>, %o: tensor<1x1xi32>) -> tensor<1x1xi32> {{
        %r = "linalg.matmul"(%a, %b, %o) <{{cast = #linalg.type_fn<cast_{cast}>, operandSegmentSizes = array<i32: 2, 1>}}> ({{
        ^bb0(%x: i8, %y: i8, %s: i32):
          "linalg.yield"(%s) : (i32) -> ()
        }}) : ({types}, tensor<1x1xi32>) -> tensor<1x1xi32>
        func.return %r : tensor<1x1xi32>
      }}
    }}""")
    values = [np.array([[-1]], np.int8), np.array([[1]], np.int8), np.zeros((1, 1), np.int32)]
    if cast == "signed":
        assert reference.evaluate(module, values)[0].tolist() == [[-1]]
    else:
        with pytest.raises(reference.ReferenceError, match="unsigned cast is not evaluated"):
            reference.evaluate(module, values)


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_signed_comparison_uses_instruction_semantics_for_unsigned_buffers(width):
    text = f"""
    builtin.module {{
      func.func @forward(%x: tensor<2xi{width}>) -> tensor<2xi{width}> {{
        %out = tensor.empty() : tensor<2xi{width}>
        %r = linalg.generic {{
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]
        }} ins(%x : tensor<2xi{width}>) outs(%out : tensor<2xi{width}>) {{
        ^bb0(%value: i{width}, %unused: i{width}):
          %zero = arith.constant 0 : i{width}
          %positive = arith.cmpi sgt, %value, %zero : i{width}
          %chosen = arith.select %positive, %value, %zero : i{width}
          linalg.yield %chosen : i{width}
        }} -> tensor<2xi{width}>
        func.return %r : tensor<2xi{width}>
      }}
    }}"""
    values = np.array([(1 << width) - 1, 1], dtype=f"uint{width}")
    for buffer in (values, values.view(f"int{width}")):
        assert reference.evaluate(reference.parse(text), [buffer])[0].tolist() == [0, 1]
        unsigned = reference.evaluate(reference.parse(text.replace("sgt", "ugt")), [buffer])[0]
        assert unsigned.tobytes() == values.tobytes()
