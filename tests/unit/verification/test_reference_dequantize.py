"""Exercise independent affine dequantization in the verifier's serialized IR context."""

import numpy as np
import pytest
from xdsl.dialects.builtin import IntegerAttr, i64

from tests.assertions import raises

from merlin.verification import reference


def program(element="i8", scale_type="f32", result_type="f32"):
    sig = f"(tensor<2x2x{element}>, tensor<{scale_type}>, tensor<i64>) -> tensor<2x2x{result_type}>"
    return reference.parse(f"""
    builtin.module {{
      func.func @forward(%x: tensor<2x2x{element}>, %s: tensor<{scale_type}>, %z: tensor<i64>)
          -> tensor<2x2x{result_type}> {{
        %y = "quant_ext.dequantize_per_tensor"(%x, %s, %z): {sig}
        func.return %y : tensor<2x2x{result_type}>
      }}
    }}
    """)


def test_nonzero_zero_point_and_per_tensor_broadcast():
    args = [np.array([[-128, -3], [2, 127]], np.int8), np.array(0.25, np.float32), np.array(-3, np.int64)]
    actual, = reference.evaluate(program(), args)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, [[-31.25, 0.], [1.25, 32.5]])


def test_round_to_float_before_subtracting_zero_point():
    args = [np.array([[16777216, 16777217], [16777218, 16777219]], np.int32),
            np.array(0.5, np.float32), np.array(16777216, np.int64)]
    actual, = reference.evaluate(program(element="i32"), args)
    np.testing.assert_array_equal(actual, np.array([[0, 0], [1, 2]], np.float32))


@pytest.mark.parametrize("high,expected", [(127, [-64., -0.5]), (255, [64., 127.5])])
def test_quant_max_states_the_sign_of_byte_codes(high, expected):
    module = program()
    op = next(op for op in module.walk() if op.name == "builtin.unregistered")
    op.properties["quant_max"] = IntegerAttr(high, i64)
    args = [np.array([[-128, -1]] * 2, np.int8), np.array(0.5, np.float32), np.array(0, np.int64)]
    np.testing.assert_array_equal(reference.evaluate(module, args)[0], [expected] * 2)


@pytest.mark.parametrize("kwargs", [{"element": "f32"}, {"scale_type": "2xf32"}, {"result_type": "f16"}])
def test_unsupported_signatures_refused(kwargs):
    with raises(reference.ReferenceError, contains="unsupported per-tensor dequantize signature"):
        reference.evaluate(program(**kwargs), [np.zeros((2, 2), np.int8), np.ones((), np.float32), np.zeros((), np.int64)])
