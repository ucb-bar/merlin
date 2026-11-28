"""quant_ext quantization: the frontend lowering against the independent reference, at edges."""

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.quant import lower_quantize
from merlin.verification import reference

PROGRAM = """
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<16xf32>, tensor<f32>, tensor<i64>) -> tensor<16xi8>}> ({
  ^bb0(%x : tensor<16xf32>, %s : tensor<f32>, %z : tensor<i64>):
    %q = "quant_ext.quantize_per_tensor"(%x, %s, %z) <{quant_min = QMIN : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_0"} : (tensor<16xf32>, tensor<f32>, tensor<i64>) -> tensor<16xi8>
    "func.return"(%q) : (tensor<16xi8>) -> ()
  }) : () -> ()
}) : () -> ()
"""

EDGES = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -0.0, 0.0, np.nan, np.inf, -np.inf, 1e30, -1e30,
                  127.49, -128.5, 63.75, 3.0000002], np.float32)


@pytest.mark.parametrize("scale,zero_point,qmin", [(1.0, 0, -128), (0.5, 3, -128), (0.1, -5, -127)])
def test_lowering_matches_reference_bit_for_bit(scale, zero_point, qmin):
    text = PROGRAM.replace("QMIN", str(qmin))
    arguments = [EDGES, np.array(scale, np.float32), np.array(zero_point, np.int64)]
    expected = reference.evaluate(reference.parse(text), arguments)[0]
    module = ir.parse(text)
    assert lower_quantize(module) == 1
    lowered = reference.evaluate(reference.parse(ir.print_generic(module)), arguments)[0]
    assert expected.dtype == lowered.dtype == np.int8
    np.testing.assert_array_equal(lowered, expected)


def test_reference_semantics_at_ties_and_nonfinite_values():
    out = reference.evaluate(reference.parse(PROGRAM.replace("QMIN", "-128")),
                             [EDGES, np.array(1.0, np.float32), np.array(0, np.int64)])[0]
    #           0.5 1.5 2.5 -0.5 -1.5 -0 0 nan inf -inf 1e30 -1e30 127.49 -128.5 63.75 3.0000002
    assert out.tolist() == [0, 2, 2, 0, -2, 0, 0, 0, 127, -128, 127, -128, 127, -128, 64, 3]
