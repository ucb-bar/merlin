"""Exact persisted spellings of integer maps, and the result order of the pointer ABI.

AFFINE_MAP defines `activation` as a string while the schema types that attribute as a list, so a linear map is
stated with RESIDUAL_ADD (exact products and sum, one half-even rounding, saturation), FILL and MOVEMENT.
"""
from __future__ import annotations

import struct
from fractions import Fraction

from .program import Decline, Op, Program

I32 = (-(1 << 31), (1 << 31) - 1)
FULL = {"i8": (-128, 127), "i32": I32}
# Kinds whose persisted form ends in a command which publishes its destination as a result.
PUBLISHED = ("commit", "bias_add", "residual_add", "attention_qk", "attention_pv", "conv2d", "batched_matmul",
             "movement", "affine_map", "linear_map", "prefix_sum", "grouped_conv2d", "conv2d_shared")


def is_f32(x: Fraction) -> bool:
    try:
        return Fraction(struct.unpack("<f", struct.pack("<f", float(x)))[0]) == x
    except OverflowError:
        return False


class LinearSpelling:
    """dst = clamp(rne(act(sum(w * tensor) + const) * scale) + zero_point, lo, hi) as ABI commands.

    `terms` are (weight, tensor name); `ranges` bounds int32 operands.  `exact` turns False when an int32
    intermediate could leave its range: the commands would saturate where the accumulator wraps."""

    def __init__(self, p: Program, terms, const, relu, dst, scale=Fraction(1), zero_point=0, lo=-128, hi=127, ranges=None):
        self.p, self.dst, self.recs, self.exact = p, dst, [], True
        self.shape, dtype = p.tensors[dst].shape, p.tensors[dst].dtype
        self.range = dict(ranges or {})
        self.unit = None
        scale = Fraction(scale)
        if relu and scale < 0:                      # max(v, 0) * scale is the upper bound zero of v * scale
            relu, hi = False, max(min(hi, zero_point), lo)
        todo = [(Fraction(w), self._full(n)) for w, n in terms]
        if const:
            if -128 <= const <= 127:
                todo.append((Fraction(1), self.fill(const)))
            else:                                   # every int32 is the sum of two exact binary32 integers
                low = const & 255 if not is_f32(Fraction(const)) else 0
                todo += [(Fraction(c), self.ones()) for c in (const - low, low) if c]
        if not todo:
            raise ValueError("a linear map without operands is a fill")
        bound = self.bound(todo)
        if relu and bound[0] >= 0:
            relu = False
        if relu and bound[1] <= 0:
            todo, relu = [(Fraction(0), todo[0][1])], False
        if dtype == "i32":
            todo = self.reduce(todo)
            if relu:
                self.full_relu(todo, bound[1])
            else:
                self.add(todo, "i32", out=dst)
            return
        plain = zero_point == 0 and (lo, hi) == FULL["i8"]
        out = dst if plain else None
        narrow = "i8" if plain else "i32"
        if not all(is_f32(w * scale) for w, _ in todo) or len(todo) > 2:
            todo = [(Fraction(1), self.add(self.reduce(todo), "i32"))]
        if all(is_f32(w * scale) for w, _ in todo):
            q = self.add([(w * scale, n) for w, n in todo], narrow, relu and plain, out)
        else:                                       # an exact rational readout; relu commutes with a positive scale
            if not relu or not plain:
                q = self.move(todo[0][1], narrow, {"scale_numerator": str(scale.numerator),
                                                   "scale_denominator": str(scale.denominator)}, out)
            else:
                q = self.move(todo[0][1], "i8", {"scale_numerator": str(scale.numerator),
                                                 "scale_denominator": str(scale.denominator)})
                self.add([(Fraction(1), q)], "i8", True, dst)
        if not plain:
            if relu:
                lo = min(max(lo, zero_point), hi)
            self.clamp(q, zero_point, lo, hi)

    # ---- commands ------------------------------------------------------------------------------
    def temp(self, dtype, hint="part") -> str:
        n = self.p.fresh(hint)
        self.p.add(n, self.shape, dtype, "intermediate")
        return n

    def record(self, opcode, operands, attrs, dtype, out=None) -> str:
        out = out or self.temp(dtype)
        self.recs.append({"opcode": opcode, "operands": {**operands, "dst": out},
                          "attributes": {**attrs, "output_dtype": dtype}})
        return out

    def fill(self, code) -> str:
        n = self.record("FILL", {}, {"value_code": int(code)}, "i8")
        self.range[n] = (code, code)
        return n

    def ones(self) -> str:
        self.unit = self.unit or self.fill(1)
        return self.unit

    def move(self, src, dtype, attrs, out=None) -> str:
        return self.record("MOVEMENT", {"src": src}, attrs, dtype, out)

    def _full(self, name) -> str:
        t = self.p.tensors[name]
        if t.shape == self.shape:
            return name
        n = self.move(name, t.dtype, {"form": "broadcast"})
        self.range[n] = self.range.get(name, FULL[t.dtype])
        return n

    def bound(self, todo):
        lo = hi = Fraction(0)
        for w, n in todo:
            a, b = self.range.get(n, FULL[self.p.tensors[n].dtype])
            lo, hi = lo + min(w * a, w * b), hi + max(w * a, w * b)
        return lo, hi

    def add(self, todo, dtype, act=False, out=None) -> str:
        (w0, a), (w1, b) = todo if len(todo) == 2 else (todo[0], (Fraction(0), todo[0][1]))
        lo, hi = self.bound([(w0, a), (w1, b)])
        if dtype == "i32" and (lo < I32[0] or hi > I32[1]):
            self.exact = False
        out = self.record("RESIDUAL_ADD", {"lhs": a, "rhs": b},
                          {"lhs_scale": float(w0), "rhs_scale": float(w1), "bound_lsb": 0,
                           "epilogue": ["relu"] if act else []}, dtype, out)
        cap = FULL[dtype]
        near = lambda x: max(cap[0], min(cap[1], round(x)))
        self.range[out] = (max(near(lo), 0) if act else near(lo), max(near(hi), 0) if act else near(hi))
        return out

    def reduce(self, todo):
        """At most two terms, the leading ones summed in int32."""
        while len(todo) > 2:
            todo = [(Fraction(1), self.add(todo[:2], "i32"))] + todo[2:]
        return todo

    # ---- forms ---------------------------------------------------------------------------------
    def full_relu(self, todo, hi):
        """max(v, 0) in int32 as nonnegative digits: only a narrow readout applies relu."""
        if hi >= 1 << 23:
            raise Decline("relu on a full-width accumulator exit needs bounded operands", "affine_map")
        parts, top = [], int(hi)
        if top > 127:
            v = self.add(todo, "i32")
            while top > 127:
                s = top.bit_length() - 7
                # exact floor: v/2^s - 1/2 + 1/2^(s+1) never ties
                h = self.add([(Fraction(1, 1 << s), v), (Fraction(1, 2 << s) - Fraction(1, 2), self.ones())], "i8", True)
                v = self.add([(Fraction(1), v), (Fraction(-(1 << s)), h)], "i32")
                self.range[v] = (self.range[v][0], (1 << s) - 1)
                top = (1 << s) - 1
                parts.append((Fraction(1 << s), h))
            todo = [(Fraction(1), v)]
        last = self.add(todo, "i8", True)
        if not parts:
            self.move(last, "i32", {}, self.dst)
        for i, x in enumerate(parts):
            last = self.add([(Fraction(1), last), x], "i32", False, self.dst if i == len(parts) - 1 else None)

    def clamp(self, q, zp, lo, hi):
        """clamp(q + zp, lo, hi) from int8 saturations at a shifted origin."""
        one = Fraction(1)
        steps = [zp + 127 - hi] + ([hi - lo - 255, 128 + lo] if lo > -128 else [hi - 127] if hi < 127 else [])
        for i, c in enumerate(steps):
            todo = [(one, q)] + ([(Fraction(c), self.ones())] if c else [])
            q = self.add(todo, "i8", False, self.dst if i == len(steps) - 1 else None)


def substitute(p: Program, old: str, new: str):
    """Rename a tensor in every operand position."""
    for o in p.ops:
        for rec in [o.operands] + [r["operands"] for r in o.persist or []]:
            rec.update({k: new for k, n in rec.items() if n == old})
        if o.attrs.get("bias") == old:
            o.attrs["bias"] = new


def publish_in_order(p: Program):
    """The pointer ABI lists results in the order of the commands publishing them, then the results no publishing
    command writes.  Where that differs from the result order, a view states the result in its place; the
    producer writes the same storage, so nothing moves twice."""
    made = {o.operands["dst"]: o for o in p.ops if "dst" in o.operands}
    published = [i for i, y in enumerate(p.outputs) if y in made and made[y].kind in PUBLISHED]
    last = -1
    for i, y in enumerate(p.outputs):
        if y not in made:
            continue
        at = next(j for j, x in enumerate(p.ops) if x is made[y])
        known = made[y].kind in PUBLISHED
        if known and at > last:
            last = at
        elif known or (published and i < published[-1]):
            t = p.fresh("result")
            p.add(t, p.tensors[y].shape, p.tensors[y].dtype, "intermediate")
            substitute(p, y, t)
            p.storage[t] = y
            last = max(at, last) + 1
            p.ops.insert(last, Op("movement", {"src": t, "dst": y}, {"output_dtype": p.tensors[y].dtype}, made[y].source))
