import numpy as np

from merlin.verification import reference


def test_binary32_exponential_rounds_a_wide_intermediate():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {
        %out = tensor.empty() : tensor<8xf32>
        %r = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        } ins(%x : tensor<8xf32>) outs(%out : tensor<8xf32>) {
        ^bb0(%x0: f32, %unused: f32):
          %value = math.exp %x0 : f32
          linalg.yield %value : f32
        } -> tensor<8xf32>
        func.return %r : tensor<8xf32>
      }
    }
    """)
    values = np.array([-3.99609375, -3.96484375, -103, -104, -0.0, -np.inf, np.inf, np.nan], np.float32)
    # The finite witnesses were rounded from a high-precision exponential.
    expected = [0x3C96A104, 0x3C9B6912, 1, 0, 0x3F800000, 0, 0x7F800000]
    actual, = reference.evaluate(module, [values])
    np.testing.assert_array_equal(actual[:-1].view(np.uint32), expected)
    assert np.isnan(actual[-1])
