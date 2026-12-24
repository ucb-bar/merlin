"""Run-time readout bounds, literal operands and the result order of the pointer ABI.

Expected values are NumPy arithmetic.  Run: python -m unittest discover -s tests"""
import unittest

import numpy as np

from devsim import lower_program, parse_program, run
from gemmini_oot.cmdbuf import command_buffer
from test_integer_shapes import ty

# Commands whose destination the pointer ABI lists as a result, in program order (logical_kernel_abi.published_by).
PUBLISHING = {"COMMIT", "BIAS_ADD", "RESIDUAL_ADD", "ATTENTION_QK", "ATTENTION_PV", "CONV2D", "BATCHED_MATMUL", "MOVEMENT"}


def pointer_order(text):
    """(declared results, the results in the order the default pointer ABI passes them)."""
    p = parse_program(text)
    cb = command_buffer(p, lower_program(p).k)
    if "kernel_abi" in cb:
        return cb["outputs"], cb["kernel_abi"]["outputs"]
    published = [c["operands"]["dst"] for c in cb["commands"] if c["opcode"] in PUBLISHING]
    declared = [n for n, t in cb["tensors"].items() if t["role"] == "output"]
    return cb["outputs"], [n for n in dict.fromkeys(published + declared) if n in cb["outputs"]]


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


class ResultOrder(unittest.TestCase):
    SLICE = ('"tensor.extract_slice"(%x) <{{static_offsets = array<i64: {0}>, static_sizes = array<i64: 2>, static_strides = array<i64: 1>, '
             'operandSegmentSizes = array<i32: 1, 0, 0, 0>}}> : (tensor<4xi8>) -> tensor<2xi8>')

    def moved(self, body, results):
        x, types = np.array([1, 2, 3, 4], np.int8), ", ".join(["tensor<2xi8>"] * len(results))
        text = f"func.func @f(%x: tensor<4xi8>) -> ({types}) {{\n{body}\n  func.return {', '.join(results)} : {types}\n}}"
        declared, passed = pointer_order(text)
        self.assertEqual(declared, passed)
        return [y.tolist() for y in run(text, [x])]

    def test_movements_returned_in_another_order(self):
        body = f"  %a = {self.SLICE.format(0)}\n  %b = {self.SLICE.format(2)}\n  %c = {self.SLICE.format(1)}"
        value = {"%a": [1, 2], "%b": [3, 4], "%c": [2, 3]}
        for results in (["%a", "%b"], ["%b", "%a"], ["%c", "%a", "%b"], ["%c", "%b", "%a"], ["%b", "%b", "%a"]):
            with self.subTest(results=results):
                self.assertEqual(self.moved(body, results), [value[r] for r in results])

    def test_a_filled_result_before_a_moved_one(self):
        body = f"  %k = arith.constant 9 : i8\n  %f = \"tensor.splat\"(%k) : (i8) -> tensor<2xi8>\n  %b = {self.SLICE.format(2)}"
        self.assertEqual(self.moved(body, ["%f", "%b"]), [[9, 9], [3, 4]])
        self.assertEqual(self.moved(body, ["%b", "%f"]), [[3, 4], [9, 9]])


def product(left, right, literal):
    """b x m x p x n products whose operands are stored in the given axis orders; unit batches are stored too."""
    size = dict(b=1, m=3, p=2, n=5, k=4)
    shapes = [[size[d] for d in order] for order in (left, right, "bmpn")]
    index = [f"affine_map<(b, m, p, n, k) -> ({', '.join(order)})>" for order in (left, right, "bmpn")]
    a, w, out = ty(shapes[0], "i8"), ty(shapes[1], "i8"), ty(shapes[2], "i32")
    held = "" if literal is None else f"  %w = arith.constant dense<{literal.tolist()}> : {w}\n"
    return f"""func.func @f(%x: {a}{f', %w: {w}' if literal is None else ''}) -> {out} {{
{held}  %z = arith.constant 0 : i32
  %e = "tensor.splat"(%z) : (i32) -> {out}
  %r = linalg.generic {{indexing_maps = [{', '.join(index)}], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]}} ins(%x, %w : {a}, {w}) outs(%e : {out}) {{
  ^bb0(%p: i8, %q: i8, %acc: i32):
    %pe = arith.extsi %p : i8 to i32
    %qe = arith.extsi %q : i8 to i32
    %m = arith.muli %pe, %qe : i32
    %s = arith.addi %acc, %m : i32
    linalg.yield %s : i32
  }} -> {out}
  func.return %r : {out}
}}""", shapes


class UnitBatches(unittest.TestCase):
    def test_operands_in_every_order(self):
        rng = np.random.default_rng(3)
        for left in ("bmpk", "mpbk", "kbmp", "mkbp", "pbkm"):
            for right in ("bkn", "bnk", "kbn", "nbk", "knb"):
                shapes = product(left, right, None)[1]
                x, w = (rng.integers(-128, 128, s, dtype=np.int8) for s in shapes[:2])
                want = np.einsum(f"{left},{right}->bmpn", x.astype(np.int32), w.astype(np.int32))
                for literal in (None, w):
                    with self.subTest(left=left, right=right, literal=literal is not None):
                        got, = run(product(left, right, literal)[0], [x, w] if literal is None else [x])
                        np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
    unittest.main()
