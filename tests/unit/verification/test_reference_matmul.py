"""A named matrix product in BF16 adds up in the order of its region, like the loop that says the same."""

import numpy as np
import pytest

from merlin.verification import reference

ml_dtypes = pytest.importorskip("ml_dtypes")

TYPES = "(tensor<2x40xbf16>, tensor<40x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>"
PROGRAM = """builtin.module {{
  func.func @main(%a: tensor<2x40xbf16>, %b: tensor<40x3xbf16>, %c: tensor<2x3xbf16>) -> tensor<2x3xbf16> {{
    %0 = {product}
    func.return %0 : tensor<2x3xbf16>
  }}
}}"""
BODY = """({
    ^bb0(%x: bf16, %y: bf16, %sum: bf16):
      %1 = arith.mulf %x, %y : bf16
      %2 = arith.addf %1, %sum : bf16
      linalg.yield %2 : bf16
    }) : """ + TYPES
MAPS = """indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, affine_map<(i, j, k) -> (i, j)>]"""
SIZES = "operandSegmentSizes = array<i32: 2, 1>"


def test_a_named_bf16_product_equals_its_loop():
    kinds = ", ".join(f"#linalg.iterator_type<{kind}>" for kind in ("parallel", "parallel", "reduction"))
    loop = f'"linalg.generic"(%a, %b, %c) <{{{MAPS}, iterator_types = [{kinds}], {SIZES}}}> {BODY}'
    named = f'"linalg.matmul"(%a, %b, %c) <{{{MAPS}, {SIZES}}}> {BODY}'
    rng = np.random.default_rng(0)
    operands = [rng.standard_normal(shape).astype(ml_dtypes.bfloat16) for shape in ((2, 40), (40, 3), (2, 3))]
    one, other = (reference.evaluate(reference.parse(PROGRAM.format(product=product)), operands)[0] for product in (loop, named))
    np.testing.assert_array_equal(one.view(np.uint16), other.view(np.uint16))
    wide = (operands[0].astype(np.float32) @ operands[1].astype(np.float32) + operands[2]).astype(ml_dtypes.bfloat16)
    assert (wide != one).any()      # the order and the precision of the sum show
