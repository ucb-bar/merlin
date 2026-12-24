"""Integer maps and sums over every operand shape, and the byte limit of accumulator loads.

Run: python -m unittest discover -s tests"""
import itertools
import unittest

import numpy as np

from devsim import D, NP, lower_program, parse_program, run
from gemmini_oot import registry
from gemmini_oot.program import Decline


def ty(shape, d):
    return "tensor<" + "".join(f"{n}x" for n in shape) + d + ">"


def access(shape, out):
    """Trailing-aligned broadcasting, a stretched unit axis read at constant index 0."""
    skip = len(out) - len(shape)
    names = ", ".join(f"d{i}" for i in range(len(out)))
    return f"affine_map<({names}) -> ({', '.join(f'd{i + skip}' if n == out[i + skip] else '0' for i, n in enumerate(shape))})>"


def elementwise(d, shapes, body, value):
    out = np.broadcast_shapes(*shapes)
    args = [f"%a{i}" for i in range(len(shapes))]
    maps = ", ".join(access(s, out) for s in [*shapes, out])
    return f"""builtin.module {{
func.func @f({', '.join(f'{a}: {ty(s, d)}' for a, s in zip(args, shapes))}) -> {ty(out, d)} {{
  %e = tensor.empty() : {ty(out, d)}
  %r = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{', '.join('"parallel"' for _ in out)}]}} ins({', '.join(args)} : {', '.join(ty(s, d) for s in shapes)}) outs(%e : {ty(out, d)}) {{
  ^bb0({', '.join(f'%x{i}: {d}' for i in range(len(shapes)))}, %o: {d}):
    {body.replace('T', d)}
    linalg.yield {value} : {d}
  }} -> {ty(out, d)}
  func.return %r : {ty(out, d)}
}}
}}"""


def total(d, shape, dims, init=0, keep=False):
    kept = tuple(n for i, n in enumerate(shape) if i not in dims)
    one, tail = (1,) * len(shape), ""
    if keep:
        tail = f"%s = tensor.extract %r[] : {ty((), d)}\n  %k = tensor.from_elements %s : {ty(one, d)}"
    dense = f"array<i64: {', '.join(map(str, dims))}>" if dims else "array<i64>"
    res = ("%k", ty(one, d)) if keep else ("%r", ty(kept, d))
    return f"""builtin.module {{
func.func @f(%a: {ty(shape, d)}) -> {res[1]} {{
  %c = arith.constant {init} : {d}
  %i = "tensor.splat"(%c) : ({d}) -> {ty(kept, d)}
  %r = "linalg.reduce"(%a, %i) <{{dimensions = {dense}}}> ({{
  ^bb0(%x: {d}, %o: {d}):
    %q = arith.addi %x, %o : {d}
    "linalg.yield"(%q) : ({d}) -> ()
  }}) : ({ty(shape, d)}, {ty(kept, d)}) -> {ty(kept, d)}
  {tail}
  func.return {res[0]} : {res[1]}
}}
}}"""


def values(d, shape, seed=0):
    """Full-range values, a third of them at the ends of the type and around zero."""
    i, rng = np.iinfo(NP[d]), np.random.default_rng(seed)
    a = rng.integers(i.min, i.max, shape, NP[d], endpoint=True)
    edge = np.array([i.min, i.min + 1, -1, 0, 1, i.max], NP[d])
    return np.where(rng.random(shape) < 0.35, rng.choice(edge, shape), a).astype(NP[d])


SHAPES = [((), ()), ((1,), ()), ((), (5,)), ((2, 1, 5), (1, 3, 1)), ((2, 1, 5), (3, 1)), ((4, 1, 3, 1), (1, 5, 1, 2)),
          ((2, 1, 1, 3, 1), (1, 2, 1, 1, 70)), ((17, 1), (1, 33)), ((2, 1, 0), (1, 3, 1))]
NEGATIVE = ["%c = arith.cmpi slt, %v, %z : T\n %r = arith.select %c, %z, %v : T",
            "%c = arith.cmpi sle, %z, %v : T\n %r = arith.select %c, %v, %z : T",
            "%c = arith.cmpi sgt, %v, %z : T\n %r = arith.select %c, %v, %z : T",
            "%r = arith.maxsi %z, %v : T"]


class Maps(unittest.TestCase):
    def test_broadcast_sum_and_difference(self):
        for d, shapes, w in itertools.product(("i8", "i32"), SHAPES, (1, -1, -2, 3)):
            with self.subTest(d=d, shapes=shapes, w=w):
                body = f"%w = arith.constant {w} : T\n %m = arith.muli %x1, %w : T\n %s = arith.addi %x0, %m : T"
                x, y = values(d, shapes[0]), values(d, shapes[1], 1)
                want = (x.astype(np.int64) + w * y.astype(np.int64)).astype(NP[d])
                np.testing.assert_array_equal(run(elementwise(d, shapes, body, "%s"), [x, y])[0], want)

    def test_negation(self):
        for d, shape in itertools.product(("i8", "i32"), [(), (1,), (3, 1, 5), (65,), (0,)]):
            with self.subTest(d=d, shape=shape):
                x = values(d, shape)
                got = run(elementwise(d, [shape], "%z = arith.constant 0 : T\n %s = arith.subi %z, %x0 : T", "%s"), [x])[0]
                np.testing.assert_array_equal(got, (-x.astype(np.int64)).astype(NP[d]))

    def test_rectifier_of_a_wrapping_map(self):
        for d, shape, act, c in itertools.product(("i8", "i16", "i32", "i64"), [(), (37,)], NEGATIVE, (0, 5)):
            with self.subTest(d=d, shape=shape, act=act, c=c):
                body = f"%z = arith.constant 0 : T\n %k = arith.constant {c} : T\n %v = arith.addi %x0, %k : T\n {act}"
                x = values(d, shape)
                with np.errstate(over="ignore"):
                    want = np.maximum(x + NP[d](c), 0)
                np.testing.assert_array_equal(run(elementwise(d, [shape], body, "%r"), [x])[0], want)

    def test_int8_rectifier_on_every_code(self):
        x = np.arange(-128, 128, dtype=np.int8)
        body = "%z = arith.constant 0 : T\n %v = arith.addi %x0, %z : T\n " + NEGATIVE[0]
        np.testing.assert_array_equal(run(elementwise("i8", [(256,)], body, "%r"), [x])[0], np.maximum(x, 0))

    def test_a_flipped_select_is_not_a_rectifier(self):
        body = "%z = arith.constant 0 : T\n %c = arith.cmpi slt, %x0, %z : T\n %r = arith.select %c, %x0, %z : T"
        with self.assertRaises((AssertionError, Decline)):       # a comparison left to the host or refused
            run(elementwise("i32", [(4,)], body, "%r"), [values("i32", (4,))])


class Sums(unittest.TestCase):
    def test_axes(self):
        for d, (shape, dims), init in itertools.product(("i8", "i32"), [
                ((), ()), ((0,), (0,)), ((5,), (0,)), ((1, 2, 3, 5), (0, 1, 2, 3)), ((1, 2, 3, 5), (1, 3)), ((2, 0, 3), (1,)),
                ((2, 0, 3), (0,)), ((2, 3), ()), ((300,), (0,)), ((4, 70), (0,)), ((4, 70), (1,))], (0, 7)):
            with self.subTest(d=d, shape=shape, dims=dims, init=init):
                x = values(d, shape)
                want = (x.sum(axis=dims, dtype=np.int64) + init).astype(NP[d])
                np.testing.assert_array_equal(run(total(d, shape, dims, init), [x])[0], want)
                if len(dims) == len(shape) > 0:
                    kept = run(total(d, shape, dims, init, keep=True), [x])[0]
                    np.testing.assert_array_equal(kept, want.reshape((1,) * len(shape)))


class LoadLimit(unittest.TestCase):
    def lowered(self, emit):
        k = D.Kernel()
        emit(k, k.arg("x", 4096))
        return k

    def test_wide_accumulator_load_is_split_in_place(self):
        def emit(k, x):
            k.config_ld(256, block_stride=20, id=1)
            k.mvin(x.at(8), D.acc(3, accumulate=True), 50, 7, id=1)
        k = self.lowered(emit)
        self.assertIsNone(k.illegal_load())
        loads = [(n.rs1.const, n.rs2.const & 0x3FFF, n.rs2.const >> 32 & 0xFFFF, n.rs2.const >> 48) for n in k.body[1:]]
        self.assertEqual(loads, [(8, 3, 16, 7), (72, 23, 16, 7), (136, 43, 16, 7), (200, 63, 2, 7)])

    def test_byte_rows_keep_four_blocks(self):
        def emit(k, x):
            k.config_ld(64, shrink=True)
            k.mvin(x.at(0), D.acc(0), 64, 16)
            k.mvin(x.at(0), D.sp(0), 64, 16)
        k = self.lowered(emit)
        self.assertEqual(len(k.body), 3)
        self.assertIsNone(k.illegal_load())

    def raw(self, k, x, cols):
        k.cmd(D.F_MVIN, x, D.acc(0) + ((1 << 48) | (cols << 32)), "mvin")

    def test_refuses_a_long_row(self):
        def emit(k, x):
            k.config_ld(0)
            self.raw(k, x.at(0), 17)
        self.assertIn("68 bytes", self.lowered(emit).illegal_load())

    def test_refuses_a_state_carried_around_a_loop(self):
        def emit(k, x):
            k.config_ld(0, shrink=True)
            with k.loop(2):
                self.raw(k, x.at(0), 64)
                k.config_ld(0)
        self.assertIn("256 bytes", self.lowered(emit).illegal_load())

    def test_refuses_a_shrinking_zero_fill(self):
        def emit(k, x):
            k.config_ld(0, shrink=True)
            k.mvin(0, D.acc(0), 4, 1)
        self.assertIn("zero fill", self.lowered(emit).illegal_load())

    def test_a_lowering_cannot_emit_an_illegal_load(self):
        def illegal(cx, op):
            cx.k.config_ld(0)
            self.raw(cx.k, cx.buf(op.operands["src0"]).at(0), 64)
        body = "%w = arith.constant -1 : T\n %s = arith.muli %x0, %w : T"
        before = dict(registry.LOWERINGS)
        try:
            registry.LOWERINGS["wide_linear"] = illegal
            with self.assertRaisesRegex(Decline, "illegal load"):
                lower_program(parse_program(elementwise("i32", [(20,)], body, "%s")))
        finally:
            registry.LOWERINGS.update(before)


if __name__ == "__main__":
    unittest.main()
