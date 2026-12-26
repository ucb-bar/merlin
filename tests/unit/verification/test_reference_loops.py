import numpy as np

from merlin.verification import reference


def test_parallel_body_loop_uses_enclosing_tensor_and_returns_multiple_values():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
        %out = tensor.empty() : tensor<2xf32>
        %sum, %sum2 = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        } outs(%out, %out : tensor<2xf32>, tensor<2xf32>) {
        ^bb0(%unused: f32, %unused2: f32):
          %row = linalg.index 0 : index
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %end = arith.constant 3 : index
          %init = arith.constant 0.0 : f32
          %s, %s2 = scf.for %col = %zero to %end step %one
              iter_args(%total = %init, %square = %init) -> (f32, f32) {
            %value = tensor.extract %a[%row, %col] : tensor<2x3xf32>
            %product = arith.mulf %value, %value : f32
            %next = arith.addf %total, %value : f32
            %next2 = arith.addf %square, %product : f32
            scf.yield %next, %next2 : f32, f32
          }
          linalg.yield %s, %s2 : f32, f32
        } -> tensor<2xf32>, tensor<2xf32>
        func.return %sum, %sum2 : tensor<2xf32>, tensor<2xf32>
      }
    }""")
    values = np.array([[1, 2, 3], [-4, 0, 5]], dtype=np.float32)

    total, squared = reference.evaluate(module, [values])

    np.testing.assert_array_equal(total, [6, 1])
    np.testing.assert_array_equal(squared, [14, 41])


def test_a_named_product_is_as_wide_as_its_result():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<2x3xi8>, %b: tensor<3x2xi8>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
        %r = linalg.matmul ins(%a, %b : tensor<2x3xi8>, tensor<3x2xi8>) outs(%c : tensor<2x2xi32>) -> tensor<2x2xi32>
        func.return %r : tensor<2x2xi32>
      }
    }""")
    a, b, c = np.full((2, 3), -128, np.int8), np.full((3, 2), 127, np.int8), np.full((2, 2), 5, np.int32)
    assert np.array_equal(reference.evaluate(module, [a, b, c])[0], np.full((2, 2), 3 * -128 * 127 + 5))
