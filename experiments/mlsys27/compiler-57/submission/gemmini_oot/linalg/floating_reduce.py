"""Floating-storage sums, means, average pools, contractions and convolutions under the declared quantized model.

Every live floating argument is quantized once; from there each interior value is known exactly as

    value = scale * I + offset          scale, offset rational; I an integer tensor (int8 codes or an int32 sum)

The integer tensors form an ordinary integer program, the *twin*, built here as xDSL IR with the source's own
indexing maps and handed to the integer matchers (convolution.py, components.py).  Literal factors, divisions and
offsets only change the rational bookkeeping.  Each program output is one readout of its integer tensor, proven
equal to rounding the exact rational value (float_model.prove_narrow), followed by a dequantization.

A program with an operation outside this vocabulary is not matched; one inside it whose exact value does not fit
the unit (a product of sums, a nonlinear function of a sum before another reduction) is declined.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from xdsl.builder import Builder as RegionBuilder
from xdsl.dialects import arith, func as func_d, tensor
from xdsl.dialects.builtin import (AffineMapAttr, DenseIntOrFPElementsAttr, DenseArrayBase, IntegerAttr, IntegerType, TensorType,
                                   i8, i32, i64)
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineDimExpr, AffineMap

from .. import float_model as fm
from ..program import Decline, Op, Program, prod
from ..spelling import substitute
from ..wholeprog import bind_single_task
from . import components, convolution, ir
from . import scalar as S
from .floating import _NAMED, _OPS

PRIORITY = 22
_VIEWS = ("tensor.expand_shape", "tensor.collapse_shape", "tensor.cast")
_SKIP = ("arith.constant", "tensor.empty", "tensor.splat", "linalg.fill")
LIMIT = 1 << 31


class NotMine(Exception):
    pass


# ---- integer tensors of the twin --------------------------------------------------------------------------
@dataclass(eq=False)
class Node:
    kind: str          # leaf | lit | view | move | pad | slice | sum | mac | add
    shape: tuple
    dtype: str
    lo: int
    hi: int
    kids: tuple = ()
    data: object = None

    def root(self):
        """The entry leaf when only movement separates it from this node."""
        n = self
        while n.kind in ("view", "move", "slice"):
            n = n.kids[0]
        return n if n.kind == "leaf" else None


@dataclass(frozen=True)
class Lin:
    node: Node
    s: Fraction
    c: Fraction


@dataclass(frozen=True)
class Post:
    """e applied to one linear value, elementwise."""
    e: tuple
    of: Lin


@dataclass(frozen=True)
class Product:
    """scale * a * b elementwise; maps give each factor's dimensions among the result's."""
    a: Lin
    b: Lin
    ma: tuple
    mb: tuple
    shape: tuple
    s: Fraction


@dataclass(frozen=True)
class Table:
    """A literal tensor of rationals."""
    values: tuple
    shape: tuple


def _gcd(xs):
    n = d = 0
    for x in xs:
        if x:
            n, d = (abs(x.numerator), x.denominator) if not n else (math.gcd(n * x.denominator, abs(x.numerator) * d), d * x.denominator)
            f = Fraction(n, d)
            n, d = f.numerator, f.denominator
    return Fraction(n, d) if n else Fraction(1)


def _subst(e, to):
    if e[0] == "x":
        return to[e[1]]
    if e[0] == "c":
        return e
    if e[0] == "select":
        return (*e[:2], *(_subst(a, to) for a in e[2:]))
    return (e[0], *(_subst(a, to) for a in e[1:]))


def _leaves(e):
    if e[0] == "x":
        return {e[1]}
    return set().union(*[_leaves(a) for a in e[1:] if isinstance(a, tuple)]) if e[0] != "c" else set()


def _lines(lin):
    return ("add", ("mul", ("x", 0), ("c", lin.s)), ("c", lin.c))


def _dims(n, positions):
    return AffineMap(n, 0, tuple(AffineDimExpr(p) for p in positions))


def _positions(m):
    """Dimension numbers of a map of plain, distinct dimensions, else None."""
    out = tuple(r.position if isinstance(r, AffineDimExpr) else None for r in m.results)
    return None if None in out or len(set(out)) != len(out) else out


class Graph:
    def __init__(self, func):
        self.func, self.env, self.leaves = func, {}, {}

    # ---- nodes ---------------------------------------------------------------------------------------
    def leaf(self, arg, table=None):
        key = (arg, table)
        if key not in self.leaves:
            t = table or tuple(range(-128, 128))
            self.leaves[key] = Node("leaf", ir.shape(arg.type), "i8", min(t), max(t), (), key)
        return self.leaves[key]

    def relabel(self, n, table):
        """The same movement of the entry leaf seen through another code table."""
        if n.kind == "leaf":
            old = n.data[1] or tuple(range(-128, 128))
            return self.leaf(n.data[0], tuple(table[v] for v in old))
        kid = self.relabel(n.kids[0], table)
        return Node(n.kind, n.shape, n.dtype, kid.lo, kid.hi, (kid,), n.data)

    def literal(self, t: Table):
        """[(coefficient, int8 literal node)]: an exact expansion in digits of base 16, and the grid step."""
        g = _gcd(t.values)
        ks, out, w = [int(v / g) for v in t.values], [], 1
        while True:
            if all(-128 <= k <= 127 for k in ks):
                digit, ks = ks, None
            else:
                digit = [(k + 8) % 16 - 8 for k in ks]
                ks = [(k - d) // 16 for k, d in zip(ks, digit)]
            out.append((w, Node("lit", t.shape, "i8", min(digit), max(digit), (), tuple(digit))))
            if ks is None:
                return out, g
            w *= 16
            if w > 1 << 20:
                raise Decline("a literal operand needs more than six exact digits", "arith.constant")

    def move(self, n, m, shape):
        """The operand read through map m (result dimensions of its axes), as a tensor of the result shape."""
        if m == tuple(range(len(shape))):
            return n
        return Node("move", tuple(shape), n.dtype, n.lo, n.hi, (n,), m)

    # ---- values --------------------------------------------------------------------------------------
    def value(self, v):
        if v not in self.env:
            self.env[v] = self.compute(v)
        return self.env[v]

    def compute(self, v):
        if isinstance(v.owner, Block):
            if ir.dtype(v.type) not in fm.FMT:
                raise NotMine
            return Lin(self.leaf(v), Fraction(1, 1 << fm.ENTRY_SHIFT), Fraction(0))
        t = ir.dtype(v.type)
        c = S.splat(v)
        if c is not None:
            if c.type not in fm.FMT and c.type != "f64":
                raise NotMine
            return ("c", fm.round_literal(float(c.value), c.type))
        d = S.dense(v)
        if d is not None and t in fm.FMT:
            return Table(tuple(fm.round_literal(float(x), t) for x in d[2]), d[0])
        op, n = v.owner, ir.op_name(v.owner)
        if t not in fm.FMT or len(op.results) != 1:
            raise NotMine
        shape = ir.shape(v.type)
        if n in _VIEWS or n in ("tensor.extract_slice", "tensor.pad"):
            x = self.value(op.operands[0])
            if len(op.operands) != 1 or isinstance(x, (tuple, Table)):
                raise NotMine
            if isinstance(x, Product) or isinstance(x, Post) and n == "tensor.pad":
                raise Decline("a nonlinear floating value which is reshaped before its use", n)
            lin = x.of if isinstance(x, Post) else x
            k = lin.node
            if n == "tensor.pad":
                if len(op.regions[0].blocks) != 1:
                    raise NotMine
                fill = S.splat(op.regions[0].block.last_op.operands[0])
                if fill is None:
                    raise NotMine
                code = (fm.round_literal(float(fill.value), fill.type) - lin.c) / lin.s
                if code.denominator != 1 or not -128 <= code <= 127 or k.dtype != "i8":
                    raise Decline("padding by a value off the integer grid of the padded tensor", n)
                k = Node("pad", shape, k.dtype, min(k.lo, int(code)), max(k.hi, int(code)), (k,), (op, int(code)))
            else:
                k = Node("slice" if n == "tensor.extract_slice" else "view", shape, k.dtype, k.lo, k.hi, (k,), op)
            lin = Lin(k, lin.s, lin.c)
            return Post(x.e, lin) if isinstance(x, Post) else lin
        if n in _NAMED:
            arity = 1 if _NAMED[n] in ("neg", "abs") else 2
            m = tuple(range(len(shape)))
            return self.elementwise((_NAMED[n], *(("x", i) for i in range(arity))), {i: (op.operands[i], m) for i in range(arity)}, shape)
        g = S.structured(op)
        if g is None:
            raise NotMine
        out = len(g.ins)
        om = g.maps[out]
        if None in om or len(set(om)) != len(om):
            raise NotMine
        e = self.scalar(g.yields[0])
        if g.parallel:
            if sorted(om) != list(range(len(g.iterators))):
                raise NotMine
            operands = {}
            for i in _leaves(e):
                m = g.maps[i]
                if None in m or len(set(m)) != len(m):
                    raise NotMine
                operands[i] = ((*g.ins, *g.outs)[i], tuple(om.index(x) for x in m))
            return self.elementwise(e, operands, shape)
        return self.reduction(g, e, out, shape)

    def scalar(self, e):
        """The typed scalar body as an exact expression over operand positions."""
        if e.op == "const":
            if e.type in ("f16", "bf16", "f32", "f64"):
                return ("c", fm.round_literal(float(e.value), e.type))
            if S.width(e.type):
                return ("c", Fraction(int(e.value)))
            raise NotMine
        if e.op == "arg":
            if not isinstance(e.value, int):
                raise NotMine
            return ("x", e.value)
        if e.op in ("arith.extf", "arith.truncf"):
            return self.scalar(e.args[0])
        if e.op in ("arith.sitofp", "arith.uitofp") and e.args[0].op == "const":
            return ("c", fm.round_literal(float(int(e.args[0].value)), e.type))
        if e.op in _OPS and e.type in ("f16", "bf16", "f32", "f64"):
            return (_OPS[e.op], *(self.scalar(a) for a in e.args))
        if e.op == "arith.select" and e.args[0].op == "arith.cmpf" and int(e.args[0].value) in fm._CMP:
            c = e.args[0]
            return ("select", int(c.value), *(self.scalar(a) for a in (*c.args, *e.args[1:])))
        raise NotMine

    def constant(self, e):
        return fm.evaluate(e, ()) if not _leaves(e) else None

    # ---- elementwise ---------------------------------------------------------------------------------
    def elementwise(self, e, operands, shape):
        vals, to = {}, {}
        for i, (v, m) in operands.items():
            x = self.value(v)
            if isinstance(x, tuple):
                to[i] = x
                continue
            if isinstance(x, Table):
                parts, g = self.literal(x)
                x = self.combine([(Fraction(w) * g, Lin(n, Fraction(1), Fraction(0))) for w, n in parts], Fraction(0))
            j = next((j for j, y in vals.items() if y == (x, m)), len(vals))
            vals[j], to[i] = (x, m), ("x", j)
        e = _subst(e, to)
        if self.constant(e) is not None:
            return ("c", self.constant(e))
        used = sorted(_leaves(e))
        if any(isinstance(vals[j][0], Product) for j in used):
            x, m = vals[used[0]]
            f = fm.linear(e)
            if len(used) == 1 and f and not f[1] and m == tuple(range(len(shape))):
                return Product(x.a, x.b, x.ma, x.mb, x.shape, x.s * f[0][used[0]])
            raise Decline("a sum containing an elementwise product of live values", "linalg.generic")
        if len(used) == 1:
            x, m = vals[used[0]]
            e = _subst(e, {used[0]: ("x", 0)})
            if isinstance(x, Post):
                return self.apply(_subst(e, {0: x.e}), self.moved(x.of, m, shape))
            return self.apply(e, self.moved(x, m, shape))
        if any(isinstance(vals[j][0], Post) for j in used):
            raise Decline("a nonlinear function of an exact sum used in further arithmetic", "linalg.generic")
        lin = fm.linear(e)
        if lin is not None:
            return self.combine([(a, self.moved(*vals[j], shape)) for j, a in sorted(lin[0].items())], lin[1])
        if len(used) == 2:
            p = fm._poly(_subst(e, {j: ("x", i) for i, j in enumerate(used)}))
            (a, ma), (b, mb) = (vals[j] for j in used)
            if p is not None and set(p) == {(1, 1)} and not a.c and not b.c:
                return Product(a, b, ma, mb, tuple(shape), p[1, 1])
        raise Decline("an interior floating expression of several live operands which is not exact on this unit", "linalg.generic")

    def moved(self, x: Lin, m, shape):
        return Lin(self.move(x.node, m, shape), x.s, x.c)

    def apply(self, e, x: Lin):
        f = fm.linear(e)
        if f is not None:
            a = f[0].get(0, Fraction(0))
            return Lin(x.node, a * x.s, a * x.c + f[1]) if a else ("c", f[1])
        if x.node.root() is not None and x.node.dtype == "i8":     # a function of one entry code: another code table
            ks = range(x.node.lo, x.node.hi + 1)
            vs = [fm.evaluate(e, [x.s * k + x.c]) for k in ks]
            g = _gcd(vs)
            if all(-128 <= v / g <= 127 for v in vs):
                return Lin(self.relabel(x.node, {k: int(v / g) for k, v in zip(ks, vs)}), g, Fraction(0))
        return Post(e, x)

    def combine(self, terms, const):
        """sum of a * value + const as one int32 tensor on the common grid."""
        merged: dict = {}
        for a, x in terms:
            const += a * x.c
            merged[id(x.node)] = (merged.get(id(x.node), (0,))[0] + a * x.s, x.node)
        terms = [(a, n) for a, n in merged.values() if a]
        if not terms:
            return ("c", const)
        if len(terms) == 1:
            return Lin(terms[0][1], terms[0][0], const)
        g = _gcd([a for a, _ in terms])
        if all(a < 0 for a, n in terms if n.dtype == "i32"):
            g = -g if any(n.dtype == "i32" for _, n in terms) else g
        flat = []
        for a, n in terms:                    # a sum of sums is one sum
            w = int(a / g)
            flat += [(w * v, k) for v, k in zip(n.data, n.kids)] if n.kind == "add" and w > 0 else [(w, n)]
        for w, n in flat:
            if n.dtype == "i32" and not 1 <= w <= 16 or abs(w) > 381:
                raise Decline(f"exact terms of a floating sum differ in scale by {w}", "linalg.generic")
        ends = [(min(w * n.lo, w * n.hi), max(w * n.lo, w * n.hi)) for w, n in flat]
        node = Node("add", flat[0][1].shape, "i32", sum(a for a, _ in ends), sum(b for _, b in ends),
                    tuple(n for _, n in flat), tuple(w for w, _ in flat))
        return Lin(self.bounded(node), g, const)

    def bounded(self, n):
        if n.lo < -LIMIT or n.hi >= LIMIT:
            raise Decline("an exact interior sum exceeds the 32-bit accumulator", "linalg.generic")
        return n

    # ---- reductions ----------------------------------------------------------------------------------
    def reduction(self, g, e, out, shape):
        if e[0] != "add" or ("x", out) not in e[1:]:
            if out in _leaves(e) and e[0] in ("max", "min"):
                raise Decline("a floating maximum over a window has no admitted standalone device form", ir.op_name(g.op))
            raise NotMine
        f = e[2] if e[1] == ("x", out) else e[1]
        if out in _leaves(f):
            raise NotMine
        loops = len(g.iterators)
        raw = list(g.raw_maps) or [_dims(loops, m) for m in g.maps]
        om, ext = g.maps[out], g.extents
        operands = (*g.ins, *g.outs)
        to, live = {}, []                     # live: (value, map)
        for i in sorted(_leaves(f)):
            x = self.value(operands[i])
            if isinstance(x, tuple):
                to[i] = x
            else:
                to[i] = ("x", len(live))
                live.append((x, raw[i]))
        f = _subst(f, to)
        times = prod(self.extent(g, d) for d, k in enumerate(g.iterators) if k != "parallel")
        init = self.value(g.outs[0])
        if not live or self.constant(f) is not None:
            raise NotMine
        # Factors: a square, a delayed elementwise product and a two-operand body are all one multiply-accumulate.
        if len(live) == 1 and isinstance(live[0][0], Post):
            x, m = live[0]
            f, live = _subst(f, {0: x.e}), [(x.of, m)]
        p = fm._poly(f) if len(live) <= 2 else None
        if p is None:
            raise Decline("a reduction whose body is not a sum or a product of floating operands", ir.op_name(g.op))
        const, a = p.pop((0, 0), Fraction(0)), None
        if len(live) == 1 and isinstance(live[0][0], Product) and set(p) == {(1, 0)}:
            x, m = live[0]
            pick = lambda own: AffineMap(loops, 0, tuple(m.results[d] for d in own))
            a, factors = p[1, 0] * x.s, [(x.a, pick(x.ma)), (x.b, pick(x.mb))]
        elif len(live) == 1 and set(p) == {(2, 0)}:
            a, factors = p[2, 0], [live[0], live[0]]
        elif len(live) == 2 and set(p) == {(1, 1)}:
            a, factors = p[1, 1], live
        elif len(live) == 1 and set(p) == {(1, 0)} and isinstance(live[0][0], (Lin, Table)):
            a, factors = p[1, 0], live
            read = {d for r in live[0][1].results for d in r.used_dims()}
            if any(d not in read for d in om):       # a uniform factor alone supplies some result dimensions
                rest = [d for d in range(loops) if d not in read or d not in om]
                factors = [*live, (Table((Fraction(1),) * prod(self.extent(g, d) for d in rest),
                                         tuple(self.extent(g, d) for d in rest)), _dims(loops, rest))]
        if a is None or any(isinstance(x, (Post, Product)) for x, _ in factors):
            raise Decline("a reduction over a nonlinear function of floating operands", ir.op_name(g.op))
        windows = [(ir.shape(v.type), raw[i]) for i, v in enumerate(g.ins) if i not in g.used() and S.splat(v) is None]
        frame = (raw[out], tuple("parallel" if d in om else "reduction" for d in range(loops)), tuple(windows))
        terms, offset = self.products(factors, frame, shape, times, ir.op_name(g.op))
        r = self.combine([(a * w, x) for w, x in terms], (a * offset + const) * times)
        if isinstance(init, tuple):
            if isinstance(r, tuple):
                return ("c", r[1] + init[1])
            return Lin(r.node, r.s, r.c + init[1])
        if not isinstance(init, Lin) or not isinstance(r, Lin):
            raise Decline("a reduction onto a nonlinear floating value", ir.op_name(g.op))
        return self.combine([(Fraction(1), r), (Fraction(1), init)], Fraction(0))

    def extent(self, g, d):
        if g.extents[d] is None:
            raise NotMine
        return g.extents[d]

    def products(self, factors, frame, shape, times, name):
        """([(coefficient, Lin)], offset per accumulated term) of the reduced product of one or two factors."""
        if len(factors) == 1:
            x, m = factors[0]
            if isinstance(x, Table):
                raise NotMine
            return [(Fraction(1), Lin(self.sum(x.node, m, frame, shape, times, name), x.s, Fraction(0)))], x.c
        sides = []
        for x, m in factors:
            if isinstance(x, Table):
                parts, g = self.literal(x)
                sides.append([(Fraction(w) * g, n, m) for w, n in parts])
            elif x.c:
                raise Decline("a contraction with an operand whose exact value carries an offset", name)
            elif x.node.dtype != "i8":
                raise Decline("a contraction with an operand which is itself an exact sum: mesh operands are bytes", name)
            else:
                sides.append([(x.s, x.node, m)])
        out = []
        for wa, a, ma in sides[0]:
            for wb, b, mb in sides[1]:
                ends = [p * q for p in (a.lo, a.hi) for q in (b.lo, b.hi)]
                n = self.bounded(Node("mac", tuple(shape), "i32", times * min(0, *ends), times * max(0, *ends), (a, b), (ma, mb, *frame)))
                out.append((wa * wb, Lin(n, Fraction(1), Fraction(0))))
        return out, Fraction(0)

    def sum(self, n, m, frame, shape, times, name):
        """Sum of node n; a sum of an unshared-axis sum becomes one sum over both axes."""
        om, kinds, windows = frame
        if n.dtype == "i32":
            own = _positions(m)
            if n.kind not in ("sum", "mac") or own is None or n.data[-1]:
                raise Decline("a sum over exact 32-bit sums which are not themselves one reduction", name)
            *inner, iom, ikinds, _ = n.data
            iout = _positions(iom)
            if iout is None:
                raise Decline("a sum over exact 32-bit sums which are not themselves one reduction", name)
            loops, new = len(kinds), {}
            for d in range(len(ikinds)):
                new[d] = own[iout.index(d)] if d in iout else loops + sum(e not in iout for e in range(d))
            total = loops + sum(d not in iout for d in range(len(ikinds)))
            move = lambda x: AffineMap(total, 0, tuple(r.replace_dims_and_symbols([AffineDimExpr(new[d]) for d in range(len(ikinds))], []) for r in x.results))
            data = (*(move(x) for x in inner), AffineMap(total, 0, om.results), kinds + ("reduction",) * (total - loops), windows)
            return self.bounded(Node(n.kind, tuple(shape), "i32", n.lo * times, n.hi * times, n.kids, data))
        return self.bounded(Node("sum", tuple(shape), "i32", min(0, n.lo * times), max(0, n.hi * times), (n,), (m, *frame)))


# ---- the twin as IR ---------------------------------------------------------------------------------------
_TYPES = {"i8": i8, "i32": i32}


class Twin:
    """func @twin(int8 codes, int8 literals) -> int32 sums or moved codes."""

    def __init__(self, nodes, names, literals):
        self.args, self.block, self.memo = [], Block(), {}
        self.names, self.literals = names, literals
        for n in nodes:
            self.emit(n)
        results = [self.memo[id(n)] for n in nodes]
        self.block.add_op(func_d.ReturnOp(*results))
        self.func = func_d.FuncOp("twin", ([a.type for a in self.block.args], [r.type for r in results]), Region(self.block))

    def op(self, o):
        self.block.add_op(o)
        return o.results[0]

    def zero(self, shape, dtype, value=0):
        t = TensorType(_TYPES[dtype], shape)
        return self.op(arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(t, [value]), t))

    def generic(self, ins, init, maps, kinds, body):
        types = [x.type.element_type for x in (*ins, init)]
        region = Region(Block(arg_types=types))
        body(region.block)
        it = [IteratorTypeAttr.parallel() if k == "parallel" else IteratorTypeAttr.reduction() for k in kinds]
        return self.op(GenericOp(ins, [init], region, [AffineMapAttr(m) for m in maps], it, [init.type]))

    def emit(self, n):
        if id(n) in self.memo:
            return self.memo[id(n)]
        if n.kind in ("leaf", "lit"):
            v = self.block.insert_arg(TensorType(i8, n.shape), len(self.block.args))
            v.name_hint = self.names(n)
        else:
            kids = [self.emit(k) for k in n.kids]
            v = getattr(self, "_" + n.kind)(n, *kids)
        self.memo[id(n)] = v
        return v

    def _view(self, n, x):
        o = n.data
        return self.op(type(o).create(operands=[x], result_types=[TensorType(_TYPES[n.dtype], n.shape)],
                                      properties=dict(o.properties), attributes=dict(o.attributes)))

    _slice = _view

    def _pad(self, n, x):
        o, code = n.data
        c = arith.ConstantOp(IntegerAttr(code, _TYPES[n.dtype]))
        self.block.add_op(c)
        old = o.regions[0].block
        b = Block(arg_types=[a.type for a in old.args])
        b.add_op(tensor.YieldOp.create(operands=[c.results[0]]))
        return self.op(type(o).create(operands=[x], result_types=[TensorType(_TYPES[n.dtype], n.shape)],
                                      properties=dict(o.properties), attributes=dict(o.attributes), regions=[Region(b)]))

    def _move(self, n, x):
        r = len(n.shape)
        return self.generic([x], self.zero(n.shape, n.dtype), [_dims(r, n.data), _dims(r, range(r))], ["parallel"] * r,
                            lambda b: b.add_op(YieldOp(b.args[0])))

    def _reduce(self, n, kids, maps):
        om, kinds, windows = n.data[-3:]
        extra = [self.op(tensor.EmptyOp((), TensorType(i8, s))) for s, _ in windows]

        def body(b):
            ops = [arith.ExtSIOp(b.args[i], i32) for i in range(len(kids))]
            if len(kids) == 2:
                ops.append(arith.MuliOp(ops[0].results[0], ops[1].results[0]))
            ops.append(arith.AddiOp(b.args[len(kids) + len(extra)], ops[-1].results[0]))
            b.add_ops([*ops, YieldOp(ops[-1].results[0])])
        return self.generic([*kids, *extra], self.zero(n.shape, "i32"), [*maps, *(m for _, m in windows), om], kinds, body)

    def _sum(self, n, x):
        return self._reduce(n, [x], n.data[:1])

    def _mac(self, n, a, b):
        return self._reduce(n, [a, b], n.data[:2])

    def _add(self, n, *kids):
        r = len(n.shape)

        def body(b):
            total = None
            for w, x in zip(n.data, b.args):
                ops = [arith.ExtSIOp(x, i32)] if x.type == i8 else []
                v = ops[0].results[0] if ops else x
                if w != 1:
                    ops.append(arith.ConstantOp(IntegerAttr(w, i32)))
                    ops.append(arith.MuliOp(v, ops[-1].results[0]))
                    v = ops[-1].results[0]
                if total is not None:
                    ops.append(arith.AddiOp(total, v))
                    v = ops[-1].results[0]
                b.add_ops(ops)
                total = v
            b.add_op(YieldOp(total))
        return self.generic(kids, self.zero(n.shape, "i32"), [_dims(r, range(r))] * (len(kids) + 1), ["parallel"] * r, body)


# ---- results ----------------------------------------------------------------------------------------------
def _clamped(e):
    """(alpha, beta, lo, hi): e == min(hi, max(lo, alpha x + beta)), lo and hi None when absent; or None."""
    f = fm.linear(e)
    if f is not None:
        return (f[0].get(0, Fraction(0)), f[1], None, None)
    op = e[0]
    if op == "select":                        # x > c ? x : c and its mirror images
        kind, a, b, x, y = fm._CMP[e[1]], *e[2:]
        if {a, b} == {x, y} and kind in ("gt", "ge", "lt", "le"):
            return _clamped(("max" if (kind in ("gt", "ge")) == (x == a) else "min", x, y))
        return None
    if op in ("max", "min"):
        c, x = next(((y[1], z) for y, z in ((e[1], e[2]), (e[2], e[1])) if y[0] == "c"), (None, None))
        g = _clamped(x) if x else None
        if g is None:
            return None
        a, b, lo, hi = g
        pick = max if op == "max" else min
        lo = pick(lo, c) if lo is not None else (c if op == "max" else None)
        hi = pick(hi, c) if hi is not None else (c if op == "min" else None)
        return a, b, lo, hi
    if op in ("neg", "add", "sub", "mul", "div"):
        # an affine function of one clamped expression
        inner = [y for y in e[1:] if fm._poly(y) is None or _leaves(y)]
        if len(inner) != 1:
            return None
        outer = fm.linear((op, *(("x", 0) if y is inner[0] else y for y in e[1:])))
        g = _clamped(inner[0])
        if g is None or outer is None or not outer[0].get(0):
            return None
        a, b, lo, hi = g
        k, d = outer[0][0], outer[1]
        ends = [None if v is None else k * v + d for v in (lo, hi)]
        return (k * a, k * b + d, *(ends if k > 0 else ends[::-1]))
    return None


def _result(x):
    """float_narrow attributes and node of one program result."""
    e, lin = (x.e, x.of) if isinstance(x, Post) else (("x", 0), x)
    f = _clamped(_subst(e, {0: _lines(lin)}))
    if f is None:
        raise Decline("a nonlinear function of an exact floating sum other than a clamp", "linalg.generic")
    a, b, lo, hi = f
    one = Fraction(1 << fm.ENTRY_SHIFT)
    r = fm.prove_narrow(a * one, b * one, lin.node.lo, lin.node.hi)
    if r is None:
        raise Decline("no single accumulator readout reproduces the exact rational result", "linalg.generic")
    after = None
    if lo is not None or hi is not None:      # rounding is monotone: clamp the rounded code by the rounded ends
        p, q = (-128 if lo is None else fm.sat(fm.rne(lo * one))), (127 if hi is None else fm.sat(fm.rne(hi * one)))
        after = fm.pieces([min(q, max(p, v)) for v in range(-128, 128)])
        if after.even:
            raise Decline("a clamp to one value", "linalg.generic")
    return {"gain": r[0], "bias": r[1], "scale": r[2], "after": after}, lin.node


def match(func, text):
    rets = ir.returned(func)
    args = func.body.block.args
    if not rets or not args or any(ir.dtype(v.type) not in fm.FMT for v in (*rets, *args)):
        return None
    if len(set(rets)) != len(rets) or any(isinstance(r.owner, Block) for r in rets):
        return None
    if not any(g is not None and not g.parallel for g in map(S.structured, ir.body_ops(func))):
        return None
    graph = Graph(func)
    late = None
    values = []
    for r in rets:
        try:
            values.append(graph.value(r))
        except NotMine:
            return None                       # another route may take the whole program
        except Decline as d:
            late = late or d
    if late is not None:
        if any(not _known(o) for o in ir.body_ops(func)):
            return None
        raise late
    if any(isinstance(x, Table) or isinstance(x, tuple) for x in values):
        return None
    if any(isinstance(x, Product) for x in values):
        raise Decline("an elementwise product of live values beside a reduction", "linalg.generic")
    return _program(func, text, args, rets, values)


def _known(o) -> bool:
    """The operation belongs to this module's vocabulary, whatever its operands are."""
    n = ir.op_name(o)
    if n in _SKIP or n in _VIEWS or n in _NAMED or n in ("tensor.extract_slice", "tensor.pad"):
        return True
    g = S.structured(o)
    if g is None:
        return n.startswith("arith.")
    try:
        for e in g.yields:
            Graph(None).scalar(e)
        return True
    except (NotMine, Decline):
        return False


def _program(func, text, args, rets, values):
    p = Program("linalg", source_text=text)
    own = {}
    for a in args:
        own[a] = ir.arg_name(a)
        p.add(own[a], ir.shape(a.type), ir.dtype(a.type), "input")
    outs = components.result_names(func)
    results = [_result(x) for x in values]
    names, tables, ops = {}, {}, []

    def name(n):
        """Twin argument of a leaf or literal: private scratch filled by the entry stage, or module data."""
        key = n.data if n.kind == "leaf" else id(n)
        if key in names:
            return names[key]
        new = names[key] = _fresh(p, "fq" if n.kind == "leaf" else "fw", outs)
        if n.kind == "lit":
            p.add(new, n.shape, "i8", "weight", bytes(v & 0xFF for v in n.data))
            return new
        arg, table = n.data
        p.add(new, n.shape, "i8", "scratch")
        codes = fm.CodeMap((1,), 0, 1.0) if table is None else fm.pieces(table)
        ops.append(Op("float_codes", {"src": own[arg], "dst": new}, {"codes": codes}, (), []))
        return new
    nodes = []
    for _, n in results:
        if n.kind != "leaf" and all(n is not m for m in nodes):
            nodes.append(n)
    held = {id(n): name(n) for _, n in results if n.kind == "leaf"}
    if nodes:
        twin = Twin(nodes, name, None).func
        q = convolution.match(twin, "") or components.match(twin, "")
        if q is None:
            raise Decline("the integer form of this floating program has no matcher", "func.func")
        if q.tasks is not None and any(t.host is not None for t in q.tasks):
            raise Decline("the integer form of this floating program is not entirely device work", "func.func")
        for i, y in enumerate(list(q.outputs)):           # the twin's results are private: free the public names
            new = _fresh(p, f"fy{i}_", (*outs, *q.tensors))
            q.tensors[new] = t = q.tensors.pop(y)
            t.name, q.outputs[i] = new, new
            substitute(q, y, new)
            q.storage = {a: new if b == y else b for a, b in q.storage.items()}
        for t in q.tensors.values():
            if t.role == "input":
                continue                      # already present: a code tensor or a literal
            if t.name in p.tensors:
                raise Decline(f"tensor name {t.name} is used twice", "func.func")
            p.add(t.name, t.shape, t.dtype, t.role if t.data is not None else "scratch", t.data)
        p.storage.update(q.storage)
        for o in q.ops:
            o.persist, o.source = [], ()
        ops += q.ops
        for n, y in zip(nodes, q.outputs):
            held[id(n)] = y
    for (attrs, n), r, y in zip(results, rets, outs):
        code = _fresh(p, "fp", outs)
        p.add(code, ir.shape(r.type), "i8", "scratch")
        ops += [Op("float_narrow", {"src": held[id(n)], "dst": code}, attrs, (), []),
                Op("float_words", {"src": code, "dst": y}, {}, (), [])]
    for r, y in zip(rets, outs):
        p.add(y, ir.shape(r.type), ir.dtype(r.type), "output")
        p.outputs.append(y)
    p.ops = ops
    return bind_single_task(p, func)


def _fresh(p, hint, taken):
    i = 0
    while f"{hint}{i}" in p.tensors or f"{hint}{i}" in taken:
        i += 1
    return f"{hint}{i}"
