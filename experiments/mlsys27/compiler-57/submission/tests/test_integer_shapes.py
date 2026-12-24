"""Integer maps and sums over every operand shape, and the byte limit of accumulator loads.

Run: python -m unittest discover -s tests"""
import itertools
import unittest

import numpy as np

from devsim import D, NP, lower_program, parse_program, run
from gemmini_oot import registry
from gemmini_oot.devir import Kernel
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


class Booleans(unittest.TestCase):
    def widened(self, d, shape, body, want):
        text = elementwise(d, [shape], body, "%s").replace(f"%a0: {ty(shape, d)}", f"%a0: {ty(shape, 'i1')}")
        text = text.replace(f"ins(%a0 : {ty(shape, d)})", f"ins(%a0 : {ty(shape, 'i1')})").replace(f"%x0: {d}", "%x0: i1")
        x = np.random.default_rng(len(shape)).random(shape) < 0.5
        with self.subTest(d=d, shape=shape, body=body):
            np.testing.assert_array_equal(run(text, [x.astype(np.int8)])[0], want(x.astype(np.int64)).astype(NP[d]))

    def test_widening_a_view(self):
        text = f"""builtin.module {{
func.func @f(%a: {ty((3, 5), 'i1')}) -> {ty((5, 3), 'i8')} {{
  %e = tensor.empty() : {ty((5, 3), 'i1')}
  %t = linalg.transpose ins(%a : {ty((3, 5), 'i1')}) outs(%e : {ty((5, 3), 'i1')}) permutation = [1, 0]
  %o = tensor.empty() : {ty((5, 3), 'i8')}
  %r = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}} ins(%t : {ty((5, 3), 'i1')}) outs(%o : {ty((5, 3), 'i8')}) {{
  ^bb0(%x: i1, %y: i8):
    %w = arith.extui %x : i1 to i8
    linalg.yield %w : i8
  }} -> {ty((5, 3), 'i8')}
  func.return %r : {ty((5, 3), 'i8')}
}}
}}"""
        x = (np.random.default_rng(3).random((3, 5)) < 0.5).astype(np.int8)
        np.testing.assert_array_equal(run(text, [x])[0], x.T)

    def test_widening(self):
        for d, shape in itertools.product(("i8", "i16", "i32", "i64"), [(), (1,), (3, 1, 5), (65,), (0,)]):
            self.widened(d, shape, "%s = arith.extui %x0 : i1 to T", lambda x: x)
            self.widened(d, shape, "%s = arith.extsi %x0 : i1 to T", lambda x: -x)
            self.widened(d, shape, "%u = arith.extui %x0 : i1 to T\n %c = arith.constant 100 : T\n %m = arith.muli %u, %c : T\n"
                                   " %s = arith.addi %m, %c : T", lambda x: 100 * x + 100)


class Scalars(unittest.TestCase):
    """Elements read from a tensor and put back into one."""

    def moved(self, args, result, body, inputs, want):
        head = ", ".join(f"%a{i}: {ty(x.shape, d)}" for i, (x, d) in enumerate(zip(inputs, args)))
        text = f"""builtin.module {{
func.func @f({head}) -> {ty(*result)} {{
  {body}
  func.return %r : {ty(*result)}
}}
}}"""
        np.testing.assert_array_equal(run(text, inputs)[0], want)

    def test_one_element(self):
        for d in ("i8", "i32"):
            x, y = values(d, (3, 5)), values(d, (), 1)
            read = f"%i = arith.constant 2 : index\n %j = arith.constant 4 : index\n %s = tensor.extract %a0[%i, %j] : {ty((3, 5), d)}\n"
            self.moved([d], ((), d), read + f" %r = tensor.from_elements %s : {ty((), d)}", [x], x[2, 4])
            self.moved([d], ((2, 70), d), read + f" %r = tensor.splat %s : {ty((2, 70), d)}", [x], np.full((2, 70), x[2, 4]))
            self.moved([d, d], ((3, 5), d), f"""%s = tensor.extract %a1[] : {ty((), d)}
  %t = tensor.from_elements %s : {ty((1, 1), d)}
  %r = "tensor.insert_slice"(%t, %a0) <{{static_offsets = array<i64: 1, 3>, static_sizes = array<i64: 1, 1>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}}> : ({ty((1, 1), d)}, {ty((3, 5), d)}) -> {ty((3, 5), d)}""",
                       [x, y], np.where(np.arange(15).reshape(3, 5) == 8, y, x))

    def test_several_elements(self):
        x = values("i32", (4,))
        self.moved(["i32"], ((3, 1), "i32"), f"""%i = arith.constant 3 : index
  %j = arith.constant 0 : index
  %s = tensor.extract %a0[%i] : {ty((4,), 'i32')}
  %t = tensor.extract %a0[%j] : {ty((4,), 'i32')}
  %c = arith.constant -7 : i32
  %r = tensor.from_elements %s, %c, %t : {ty((3, 1), 'i32')}""", [x], [[x[3]], [-7], [x[0]]])

    def test_slice_to_rank_0(self):
        x = values("i8", (6,))
        self.moved(["i8"], ((), "i8"), """%s = "tensor.extract_slice"(%a0) <{static_offsets = array<i64: 2>, static_sizes = array<i64: 1>, static_strides = array<i64: 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> : (tensor<6xi8>) -> tensor<1xi8>
  %r = "tensor.collapse_shape"(%s) <{reassociation = []}> : (tensor<1xi8>) -> tensor<i8>""", [x], x[2])

    def test_an_undefined_callee_declines(self):
        with self.assertRaisesRegex(Decline, "@g, whose meaning"):
            parse_program("""builtin.module {
  func.func private @g(tensor<6xi8>) -> tensor<i8>
  func.func @f(%a: tensor<6xi8>) -> tensor<i8> {
    %r = func.call @g(%a) : (tensor<6xi8>) -> tensor<i8>
    func.return %r : tensor<i8>
  }
}""")


class ReadoutScale(unittest.TestCase):
    def test_products_stay_inside_int64(self):
        """Every product a configured scale can form fits the int64 of Spike, and no int8 result changes."""
        x = np.array([-2**31, -(2**24) - 1, -128, -1, 0, 1, 127, 2**31 - 1], np.float64)
        out = lambda s: np.clip(np.rint(x * s), -128, 127)
        for scale in (1e-40, 0.3, 127.5, 2.0**29, 2.0**31, -2.0**58, 1e30, -3e38):
            k = Kernel()
            k.config_st(16, scale=scale)
            used = float(np.uint32(k.body[-1].rs2.const >> 32).view(np.float32))
            self.assertLess(np.abs(x * used).max(), 2.0**63)
            np.testing.assert_array_equal(out(used), out(float(np.float32(scale))))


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
