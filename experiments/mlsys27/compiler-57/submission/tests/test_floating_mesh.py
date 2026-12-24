"""The pass network of lower/floating_mesh.py against the declared model: its tables, and whole lowered programs."""
import unittest
from fractions import Fraction

import numpy as np

import devsim
from gemmini_oot.float_model import dequantize_word, evaluate, quantize_word, readout, rne, round_literal, sat
from gemmini_oot.lower.floating_mesh import DIM, _entry_tables, _exit_tables

LOW = (0, 1, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFF00, 0xFFFF)


def ramps(x):
    return np.clip(x, 0, 127)


def entry(words):
    b = words.astype("<u4").view(np.int8).reshape(-1, 4).astype(np.int64)
    return readout(sum(ramps(ramps(b @ w1 + bias) @ w2) @ w3 for bias, w1, w2, w3 in _entry_tables())[:, 0], 1 / 256)


def leave(p, sign, shift):
    row = np.full((len(p), DIM), 127)
    row[:, 0], row[:, 1] = p, 1
    total = sum(ramps(row @ ramp) @ high for ramp, high in _exit_tables(sign, shift))
    out = readout(total[:, :4], 1 / 127).astype(np.int8)
    out[:, :3] = readout(total[:, :3], 1 / 64)
    return out.reshape(-1).view("<u4")


class Network(unittest.TestCase):
    def test_entry_around_every_exponent(self):
        high = [h for e in range(256) for m in (*range(0, 128, 9), 127) for s in (0, 1) for h in [s << 15 | e << 7 | m]]
        words = np.array([h << 16 | low for h in high for low in LOW], np.uint32)
        np.testing.assert_array_equal(entry(words), [quantize_word(int(w), "f32") for w in words])

    def test_exit_of_every_code(self):
        p = np.arange(-128, 128)
        for sign, shift in [(s, b) for s in (1, -1) for b in range(-255, 256, 15)]:
            want = [dequantize_word(int(c), "f32", 6) for c in np.clip(sign * p + shift, -128, 127)]
            np.testing.assert_array_equal(leave(p, sign, shift), np.array(want, np.uint32))

    def check(self, n, lines, tree, operands=1):
        """`tree` is the exact expression of the last of the `lines` over %a0, %a1."""
        ty, live = f"tensor<{n}xf32>", range(operands)
        maps = ", ".join(["affine_map<(d0) -> (d0)>"] * (operands + 1))
        text = f"""module {{
  func.func @forward({", ".join(f"%x{i}: {ty}" for i in live)}) -> {ty} {{
    %e = tensor.empty() : {ty}
    %r = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel"]}}
      ins({", ".join(f"%x{i}" for i in live)} : {", ".join([ty] * operands)}) outs(%e : {ty}) {{
    ^bb0({", ".join(f"%a{i}: f32" for i in live)}, %o: f32):
      {lines}
      linalg.yield %y : f32
    }} -> {ty}
    return %r : {ty}
  }}
}}"""
        rng = np.random.default_rng(n)
        x = [rng.integers(0, 1 << 32, n, dtype=np.uint32) for _ in live]
        for a in x:                             # half of the words lie near the domain, some on ties
            a[::2] = (rng.integers(-300, 300, len(a[::2])) / 128).astype(np.float32).view(np.uint32)
        got, = devsim.run(text, [a.view(np.float32) for a in x])
        codes = [[Fraction(quantize_word(int(w), "f32"), 64) for w in a] for a in x]
        want = [dequantize_word(sat(rne(64 * evaluate(tree, v))), "f32", 6) for v in zip(*codes)]
        np.testing.assert_array_equal(got.view(np.uint32), np.array(want, np.uint32))

    def test_programs(self):
        x, y = ("x", 0), ("x", 1)
        c = lambda v: ("c", round_literal(v, "f32"))
        lit = lambda name, v: f"%{name} = arith.constant {v:.9e} : f32\n"
        for n in (1, 6, 16, 17, 128):
            for v in (2.0, 0.3, -1.5, 200.0):
                self.check(n, lit("c", v) + "%y = arith.divf %a0, %c : f32", ("div", x, c(v)))
                self.check(n, lit("c", v) + "%y = arith.subf %c, %a0 : f32", ("sub", c(v), x))
            self.check(n, lit("c", 0.7) + lit("d", 0.3) + "%m = arith.mulf %a0, %c : f32\n%y = arith.addf %m, %d : f32",
                       ("add", ("mul", x, c(0.7)), c(0.3)))
            self.check(n, lit("c", 0.3) + "%m = arith.mulf %a1, %c : f32\n%y = arith.subf %a0, %m : f32",
                       ("sub", x, ("mul", y, c(0.3))), 2)


if __name__ == "__main__":
    unittest.main()
