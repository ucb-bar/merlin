"""f32 arithmetic of one integer tensor: result words, admission, and the DMA shapes RTL accepts.

    python3 -m unittest discover -s tests"""
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemmini_oot import float_model as fm, lower, promote  # noqa: E402,F401
from gemmini_oot.devir import F_CONFIG, F_MVIN, F_MVIN2, F_MVIN3, F_MVOUT, FULL_BIT, Cmd  # noqa: E402
from gemmini_oot.driver import parse_program  # noqa: E402
from gemmini_oot.linalg import native_float as nf  # noqa: E402
from gemmini_oot.planes import Circuit  # noqa: E402
from gemmini_oot.program import Decline  # noqa: E402
from gemmini_oot.registry import lower_program  # noqa: E402

CODES = np.arange(-128, 128)


def boundary_words():
    """Integers around every power of two, every rounding tie, and random ones of every length."""
    s = {0, 1, -1, 2**31 - 1, -2**31}
    for k in range(32):
        for unit in {1, 1 << max(k - 24, 0), 1 << max(k - 23, 0)}:
            for m in range(-5, 6):
                s |= {(1 << k) + m * unit + d for d in (-1, 0, 1)}
    s |= {-v for v in s}
    rng = np.random.default_rng(1)
    s |= {int(a) >> int(b) for a, b in zip(rng.integers(-2**31, 2**31, 4000), rng.integers(0, 31, 4000))}
    return np.array([v for v in sorted(s) if -2**31 <= v < 2**31])


def source(t, body, shape="7", in_map="(d0) -> (d0)", extra=""):
    return f"""module {{
  func.func @forward(%x: tensor<{shape}x{t}>) -> tensor<{shape}xf32> {{
    %e = tensor.empty() : tensor<{shape}xf32>
    %r = linalg.generic {{indexing_maps = [affine_map<{in_map}>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}}
      ins(%x : tensor<{shape}x{t}>) outs(%e : tensor<{shape}xf32>) {{
    ^bb0(%a: {t}, %o: f32):
      %f = arith.sitofp %a : {t} to f32
      {body}
      linalg.yield %y : f32
    }} -> tensor<{shape}xf32>
    return %r : tensor<{shape}xf32>
  }}
}}"""


def scalar(op, c):
    return f"%c = arith.constant {c} : f32\n %y = arith.{op} %f, %c : f32"


def compiled(text):
    p = parse_program(text)
    assert [o.kind for o in p.ops] == ["promoted_map"]
    return p


def result(text, x, arm=0):
    """Words the circuit of one arm computes for the operands x."""
    a = compiled(text).ops[0].attrs
    n = len(a["circuit"].inputs)
    planes = a["circuit"].run(a["arms"][arm], [((x >> 8 * i & 255) ^ 128) - 128 for i in range(n)])
    return sum((np.broadcast_to(p, x.shape) & 255) << 8 * i for i, p in enumerate(planes))


# The vector body and the scalar tail of  x + other * alpha  as captured programs spell them.
TWO_ARMS = """%other = arith.constant {other} : f32
 %alpha = arith.constant {alpha} : f32
 %v0 = math.fma %other, %alpha, %f : f32
 %nan = arith.cmpf uno, %v0, %v0 : f32
 %q = arith.constant -4194304 : i32
 %qf = arith.bitcast %q : i32 to f32
 %v = arith.select %nan, %qf, %v0 : f32
 %p = arith.mulf %other, %alpha : f32
 %s = arith.addf %p, %f : f32
 %i = linalg.index 0 : index
 %four = arith.constant 4 : index
 %tail = arith.cmpi sge, %i, %four : index
 %y = arith.select %tail, %s, %v : f32"""


class Words(unittest.TestCase):
    ops = {"addf": np.add, "subf": np.subtract, "mulf": np.multiply, "divf": np.divide}

    def check(self, t, x, op, c):
        with np.errstate(all="ignore"):
            want = self.ops[op](x.astype(np.float32), np.float32(c)).astype(np.float32).view(np.uint32)
        got = result(source(t, scalar(op, c)), x)
        self.assertEqual(int((got != want).sum()), 0, (t, op, c))

    def test_int8_every_code(self):
        for op in self.ops:
            for c in ("0.5", "-2.0", "1.0", "3.0", "0.1", "1.0e+30", "1.0e-40"):
                self.check("i8", CODES, op, c)
        for c in ("0.0", "-0.0"):
            for op in ("addf", "subf", "mulf"):
                self.check("i8", CODES, op, c)

    def test_int32_rounding_boundaries(self):
        x = boundary_words()
        for op in ("addf", "subf"):
            for c in ("0.0", "-0.0", "0.5", "-0.5", "1.0", "-2.0", "65536.0", "1.52587890625e-05", "16777216.0"):
                self.check("i32", x, op, c)
        for op in ("mulf", "divf"):
            for c in ("0.5", "-0.5", "1.0", "-2.0", "65536.0", "1.52587890625e-05"):
                self.check("i32", x, op, c)
        for c in ("0.0", "-0.0"):
            self.check("i32", x, "mulf", c)

    def test_int32_several_roundings(self):
        x = boundary_words()
        f = x.astype(np.float32)
        body = """%c = arith.constant 3.0 : f32
 %d = arith.constant -4.0 : f32
 %g = arith.addf %f, %c : f32
 %h = arith.mulf %d, %g : f32
 %y = arith.subf %c, %h : f32"""
        want = (np.float32(3) - np.float32(-4) * (f + np.float32(3))).view(np.uint32)
        self.assertTrue(np.array_equal(result(source("i32", body), x), want))

    def test_int32_wide_magnitude(self):
        x = boundary_words()
        body = """%c = arith.constant 65536.0 : f32
 %d = arith.constant 1.52587890625e-05 : f32
 %g = arith.mulf %f, %c : f32
 %h = arith.mulf %g, %c : f32
 %i = arith.mulf %h, %c : f32
 %y = arith.addf %i, %d : f32"""
        want = (x.astype(np.float32) * np.float32(2.0**48) + np.float32(2.0**-16)).view(np.uint32)
        self.assertTrue(np.array_equal(result(source("i32", body), x), want))

    def test_int32_any_literal(self):
        x = boundary_words()
        for op, cs in (("mulf", ("3.0", "0.1", "-255.0", "1.0e+38", "3.4e+38", "1.0e-38", "1.0e-45", "1.00000012", "-0.99999994")),
                       ("divf", ("3.0", "0.1", "-255.0", "2.5521178e+38", "3.4e+38", "1.0e-38", "4.2e-45", "1.00000012", "-0.99999994")),
                       ("addf", ("1.0e+30", "-3.4e+38", "1.0e-30", "1.0e-45", "0x7F800000")),
                       ("subf", ("0.1", "-1.0e-45", "1.6777217e+07"))):
            for c in cs:
                if c.startswith("0x"):
                    self.assertTrue((result(source("i32", scalar(op, c)), x) == int(c, 16)).all())
                else:
                    self.check("i32", x, op, c)

    def test_int32_chains_through_subnormals_and_infinities(self):
        x = boundary_words()
        rng = np.random.default_rng(7)
        for _ in range(25):
            v, y = nf.Chain(nf.LiveInt()), x.astype(np.float32)
            for _ in range(3):
                op, w = str(rng.choice(list(self.ops))), int(rng.integers(1, 255)) << 23 | int(rng.integers(0, 2**23))
                v = nf.apply(nf.S.E("arith." + op, "f32"), [v, nf.Known("f32", w)], ())
                with np.errstate(all="ignore"):
                    y = self.ops[op](y, np.uint32(w).view(np.float32))
            c = Circuit()
            for _ in range(4):
                c.input()
            planes = c.run(promote.chain(c, v), [((x >> 8 * i & 255) ^ 128) - 128 for i in range(4)])
            got = sum((np.broadcast_to(p, x.shape) & 255) << 8 * i for i, p in enumerate(planes))
            self.assertTrue(np.array_equal(got, y.view(np.uint32)), v)
            for i in rng.integers(0, len(x), 20):
                self.assertEqual(nf.reference(v, int(x[i])), y.view(np.uint32)[i])

    def test_fused_product(self):
        """x * a + c rounds once: where the double sum is exact, numpy's double arithmetic is the reference."""
        x = boundary_words()
        x = x[abs(x) < 1 << 24]
        body = "%c = arith.constant 0.1 : f32\n %d = arith.constant 3.0 : f32\n %y = math.fma %f, %c, %d : f32"
        want = (x * np.float64(np.float32(0.1)) + 3).astype(np.float32).view(np.uint32)
        self.assertTrue(np.array_equal(result(source("i32", body), x), want))

    def test_wrapping_integers_before_the_conversion(self):
        x = boundary_words()
        body = """%k = arith.constant 123457 : i32
 %l = arith.constant -7 : i32
 %p = arith.muli %a, %k : i32
 %q = arith.subi %l, %p : i32
 %g = arith.sitofp %q : i32 to f32
 %c = arith.constant 3.0 : f32
 %y = arith.divf %g, %c : f32"""
        want = ((-7 - x * 123457).astype(np.int32).astype(np.float32) / np.float32(3)).view(np.uint32)
        self.assertTrue(np.array_equal(result(source("i32", body), x), want))

    def test_boolean_operand(self):
        x = np.array([0, 1])
        for conversion, v in (("uitofp", x), ("sitofp", -x)):
            got = result(source("i1", scalar("mulf", "0.1")).replace("sitofp", conversion), x)
            self.assertEqual(got.tolist(), (v.astype(np.float32) * np.float32(0.1)).view(np.uint32).tolist())

    def test_integer_literal_converted_beside_the_body(self):
        """2**60 + 2**36 + 1 rounds up; through binary64 it would become a tie and round down."""
        x, c = boundary_words(), 2**60 + 2**36 + 1
        text = source("i32", "%y = arith.divf %f, %k : f32").replace(
            "%e =", f"%n = arith.constant {c} : i64\n %k = arith.sitofp %n : i64 to f32\n %e =")
        want = (x.astype(np.float32) / np.float32(2.0**60 + 2.0**37)).view(np.uint32)
        self.assertEqual(int((result(text, x) != want).sum()), 0)

    def test_unordered_predicates(self):
        body = """%c = arith.constant 5.0 : f32
 %p = arith.cmpf {}, %f, %c : f32
 %y = arith.select %p, %f, %c : f32"""
        f = CODES.astype(np.float32)
        for name, p in (("ueq", f == 5), ("ugt", f > 5), ("ule", f <= 5), ("une", f != 5), ("uno", f != f)):
            want = np.where(p, f, np.float32(5)).view(np.uint32)
            self.assertTrue(np.array_equal(result(source("i8", body.format(name)), CODES), want), name)

    def test_position_choice_between_different_functions(self):
        """other * alpha is inexact, so one rounding (vector body) and two (tail, from index 4) differ."""
        for t, x, other, alpha in (("i8", CODES, "0.1", "0.3"), ("i32", boundary_words(), "16777215.0", "1.0000001")):
            text = source(t, TWO_ARMS.format(other=other, alpha=alpha))
            o, a, f = np.float32(other), np.float32(alpha), x.astype(np.float32)
            p = compiled(text).ops[0].attrs
            which = p["which"]
            self.assertEqual([len(set(which[:4])), len(set(which[4:])), len(set(which))], [1, 1, 2])
            fused = np.array([nf.round_f32(Fraction(float(o)) * Fraction(float(a)) + Fraction(float(v)) or Fraction(0)) for v in f])
            self.assertTrue(np.array_equal(result(text, x, which[0]), fused))
            self.assertTrue(np.array_equal(result(text, x, which[4]), (f + o * a).view(np.uint32)))
            c, arms = p["circuit"], p["arms"]
            flags, planes = promote.by_position(c, arms)
            pick = np.arange(len(x)) % 2
            inputs = [((x >> 8 * i & 255) ^ 128) - 128 for i in range(len(c.inputs) - 2)] + [127 * (pick == i) for i in range(2)]
            got = sum((np.broadcast_to(v, x.shape) & 255) << 8 * i for i, v in enumerate(c.run(planes, inputs)))
            self.assertTrue(np.array_equal(got, np.where(pick, result(text, x, 1), result(text, x, 0))))

    def test_position_choice_between_equal_functions(self):
        for t, x in (("i8", CODES), ("i32", boundary_words())):
            want = (x.astype(np.float32) + np.float32(-1)).view(np.uint32)
            self.assertTrue(np.array_equal(result(source(t, TWO_ARMS.format(other="0.5", alpha="-2.0")), x), want))


class DeclaredModel(unittest.TestCase):
    def codes(self, text):
        p = parse_program(text)
        self.assertEqual([o.kind for o in p.ops], ["float_map"])
        return fm.apply_codes(p.ops[0].attrs["codes"], [CODES])

    def test_captured_bodies_over_floating_storage(self):
        two = TWO_ARMS.format(other="0.1", alpha="0.3").replace("%f :", "%a :").replace("%f,", "%a,")
        text = source("f32", two).replace("%f = arith.sitofp %a : f32 to f32\n", "")
        c = Fraction(float(np.float32(0.1))) * Fraction(float(np.float32(0.3)))
        want = [fm.sat(fm.rne((Fraction(int(q), 64) + c) * 64)) for q in CODES]
        self.assertEqual(self.codes(text).tolist(), want)


class Admission(unittest.TestCase):
    def refuse(self, text):
        try:
            kinds = [o.kind for o in parse_program(text).ops]
        except Decline:
            return
        self.assertNotIn("promoted_map", kinds)

    def test_outside_the_rule(self):
        self.refuse(source("i8", scalar("divf", "0.0")))                       # 0 / 0 has no determined payload
        self.refuse(source("i32", scalar("divf", "0.0")))
        self.refuse(source("i32", "%y = arith.mulf %f, %f : f32"))
        self.refuse(source("i32", scalar("mulf", "0x7F800000")))               # so does 0 times an infinity
        self.refuse(source("i8", scalar("addf", "1.0"), in_map="(d0) -> (-d0 + 6)"))


class Transfers(unittest.TestCase):
    def test_every_transfer_is_an_aligned_byte_row(self):
        for t, n in (("i8", 5), ("i8", 300), ("i32", 1), ("i32", 23), ("i32", 600)):
            k = lower_program(compiled(source(t, scalar("addf", "0.5"), shape=str(n)))).k
            state = {}
            for c in k.walk():
                if not isinstance(c, Cmd):
                    continue
                if c.funct == F_CONFIG and c.rs1.const & 3 == 1:
                    state[c.rs1.const >> 3 & 3] = bool(c.rs1.const & 4)
                if c.funct in (F_MVIN, F_MVIN2, F_MVIN3, F_MVOUT):
                    self.assertIsNotNone(c.rs1.base)                           # no zero fills
                    self.assertTrue(all(v % 16 == 0 for v in (c.rs1.const, *(m for _, m in c.rs1.terms))))
                if c.funct == F_MVOUT:
                    self.assertFalse(c.rs2.const & FULL_BIT)
                elif c.funct in (F_MVIN, F_MVIN2) and c.rs2.const >> 31 & 1 and not state[c.funct == F_MVIN2]:
                    self.fail("int32 accumulator load of tensor data")


if __name__ == "__main__":
    unittest.main()
