import numpy as np
from tests.assertions import raises

from merlin.verification import reference


def program(element):
    tensor = f"tensor<9x{element}>"
    return reference.parse(f"""
    builtin.module {{
      func.func @forward(%a: {tensor}, %b: {tensor}, %c: {tensor}) -> {tensor} {{
        %out = "tensor.empty"() : () -> {tensor}
        %r = linalg.generic {{
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>,
                           affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        }} ins(%a, %b, %c : {tensor}, {tensor}, {tensor}) outs(%out : {tensor}) {{
        ^bb0(%x: {element}, %y: {element}, %z: {element}, %unused: {element}):
          %fused = math.fma %x, %y, %z : {element}
          linalg.yield %fused : {element}
        }} -> {tensor}
        func.return %r : {tensor}
      }}
    }}""")


def test_binary32_fma_rounds_once():
    ulp = 2**-23
    max_f32 = np.finfo(np.float32).max
    a = np.array([1 + ulp, 1.5, 1.5, 1.5, -0.0, np.inf, np.inf, 2**-126, max_f32], np.float32)
    b = np.array([1 - ulp, 1 + ulp, 1 + ulp, 1 + ulp, 2, 2, 0, 2**-24, 2], np.float32)
    c = np.array([-1, -2**-100, 0, 2**-100, -0.0, 5, 1, 0, -max_f32], np.float32)
    expected = np.array([-2**-46, 1.5 + ulp, 1.5 + 2*ulp, 1.5 + 2*ulp, -0.0,
                         np.inf, np.nan, 0, max_f32], np.float32)
    actual, = reference.evaluate(program("f32"), [a, b, c])
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    ordered = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[ordered].view(np.uint32), expected[ordered].view(np.uint32))


def test_unimplemented_f64_fma_is_refused():
    with raises(reference.ReferenceError, contains="no numpy evaluation for math.fma"):
        reference.evaluate(program("f64"), [np.zeros(9)] * 3)
