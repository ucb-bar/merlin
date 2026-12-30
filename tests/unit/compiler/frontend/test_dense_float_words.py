"""Reading keeps the hex words of dense float constants, and the evaluator computes with them.

xDSL prints infinities, NaNs, and many large FP32 values as hex words, and its own parser reads those as integers.
"""

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.verification import reference

CASES = [
    pytest.param("f32", "1234567.0", "38b49649" * 4, id="f32-large"),
    pytest.param("f32", "[1234567.0, 16777216.0, 1.0, 0.1]", "38b496490000804b0000803fcdcccc3d", id="f32-large-list"),
    pytest.param("bf16", "0xFF80", "80ff" * 4, id="bf16-splat"),
    pytest.param("bf16", "[0x7F80, 0xFF80, 0x7FC1, 1.0]", "807f80ffc17f803f", id="bf16-list"),
    pytest.param("f32", "0xFF800000", "000080ff" * 4, id="f32-splat"),
    pytest.param("f32", "[0x7F800000, 0xFF800000, 0x7FC00001, -0.0]", "0000807f000080ff0100c07f00000080", id="f32-list"),
]


def constant(module):
    value, = (op.properties["value"] for op in module.walk() if op.name == "arith.constant")
    return value.data.data.hex()


@pytest.mark.parametrize("parse", [ir.parse, reference.parse])
@pytest.mark.parametrize("element,literal,words", CASES)
def test_dense_words_survive_parse_and_print(parse, element, literal, words):
    module = parse(f"builtin.module {{ %a = arith.constant dense<{literal}> : tensor<4x{element}> }}")
    assert constant(module) == words
    assert constant(parse(ir.print_generic(module))) == words


def test_a_mask_of_minus_infinity_evaluates():
    module = reference.parse("""builtin.module {
      func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {
        %mask = arith.constant dense<[0xFF800000, 0.0]> : tensor<2xf32>
        %y = arith.addf %x, %mask : tensor<2xf32>
        func.return %y : tensor<2xf32>
      }
    }""")
    result, = reference.evaluate(module, [np.array([1, 2], np.float32)])
    assert result.tolist() == [-np.inf, 2.0]
