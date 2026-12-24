"""Run-time readout bounds.

Expected values are NumPy arithmetic.  Run: python -m unittest discover -s tests"""
import unittest

import numpy as np

from devsim import run


def clamped(kind, bound):
    """fptosi(clamp(roundeven(f32(x) * s))) for a run-time s, with one further bound outside the rounding."""
    return f"""func.func @f(%x: tensor<1x32xi32>, %scale: tensor<1xf32>) -> tensor<1x32xi8> {{
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %c = arith.constant {bound} : f32
  %e = tensor.empty() : tensor<1x32xi8>
  %r = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}} ins(%x, %scale : tensor<1x32xi32>, tensor<1xf32>) outs(%e : tensor<1x32xi8>) {{
  ^bb0(%a: i32, %s: f32, %o: i8):
    %f = arith.sitofp %a : i32 to f32
    %m = arith.mulf %f, %s : f32
    %q = math.roundeven %m : f32
    %l = arith.maximumf %q, %lo : f32
    %h = arith.minimumf %l, %hi : f32
    %b = arith.{kind} %h, %c : f32
    %z = arith.fptosi %b : f32 to i8
    linalg.yield %z : i8
  }} -> tensor<1x32xi8>
  func.return %r : tensor<1x32xi8>
}}"""


class RunTimeBounds(unittest.TestCase):
    def test_a_bound_outside_the_rounding_is_truncated(self):
        x = np.r_[np.arange(-13, 14), -1000, 1000, 126, 127, -128].astype(np.int32).reshape(1, 32)
        for scale in (1.0, 0.5):
            code = np.clip(np.rint(x.astype(np.float32) * np.float32(scale)), -128, 127)
            for bound in (-127.5, -5.5, -5.0, -1.5, -0.7, -0.5, 0.0, 0.5, 0.7, 1.5, 2.5, 5.0, 5.5, 126.5):
                for kind, f in (("maximumf", np.maximum), ("maxnumf", np.maximum), ("minimumf", np.minimum), ("minnumf", np.minimum)):
                    with self.subTest(scale=scale, bound=bound, kind=kind):
                        got, = run(clamped(kind, bound), [x, np.array([scale], np.float32)])
                        np.testing.assert_array_equal(got, np.trunc(f(code, bound)).astype(np.int8))

    def test_an_infinite_bound_changes_nothing(self):
        x = np.arange(-16, 16, dtype=np.int32).reshape(1, 32) * 20
        for kind, bits in (("maximumf", "0xFF800000"), ("minimumf", "0x7F800000")):
            with self.subTest(kind=kind):
                got, = run(clamped(kind, bits), [x, np.array([1.0], np.float32)])
                np.testing.assert_array_equal(got, np.clip(x, -128, 127).astype(np.int8))


if __name__ == "__main__":
    unittest.main()
