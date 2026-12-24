"""Typed analysis of structured operations and their scalar bodies.

    g = structured(op)            # Struct: ins, outs, maps (tuples of loop dims), iterators, extents, yields
    e = g.yields[0]               # E: hash-consed-by-value scalar expression with source types
    evaluate(e, args, index)      # exact numpy evaluation, every operation wrapped in its own source type
    affine(e)                     # integer linear form over sign-extended leaves, proven or None
    fit_i8(e, positions)          # weights/constant/relu of a body over int8 operands, proven on every code

Scalar leaves are `arg` (position in ins+outs), `const`, and `index` (loop dimension).  Values captured from
outside the region, and block arguments bound to splat operands, become constants.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from xdsl.dialects.builtin import (AffineMapAttr, DenseIntOrFPElementsAttr, FloatAttr, IndexType, IntegerAttr,
                                   IntegerType, TensorType)
from xdsl.ir import Block, BlockArgument, Operation, SSAValue

from . import ir

_PRED = ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge")


@dataclass(frozen=True)
class E:
    op: str              # "arg" | "const" | "index" | source operation name such as "arith.addi"
    type: str            # source result type: "i8", "i32", "index", "f32", ...
    args: tuple = ()
    value: object = None  # arg: position; const: python number (integers signed); index: loop dim; cmpi: predicate

    def leaves(self):
        if not self.args:
            yield self
        for a in self.args:
            yield from a.leaves()

    def has(self, *ops) -> bool:
        return self.op in ops or any(a.has(*ops) for a in self.args)

    def __str__(self):
        if self.op in ("arg", "const", "index"):
            return f"{self.op}{'' if self.op != 'const' else ' '}{self.value}:{self.type}"
        p = f"[{self.value}]" if self.value is not None else ""
        return f"{self.op.split('.')[-1]}{p}({', '.join(map(str, self.args))}):{self.type}"


def width(t: str) -> int:
    """Bits of an integer type; `index` is 64."""
    if t == "index":
        return 64
    s = t.lstrip("su")
    return int(s[1:]) if s.startswith("i") and s[1:].isdigit() else 0


def signed(v: int, w: int) -> int:
    v = int(v) & ((1 << w) - 1)
    return v - (1 << w) if w > 1 and v >> (w - 1) else v


# ---- constants ----------------------------------------------------------------------------------
def _const(a, t) -> E | None:
    ty = ir.dtype(t)
    if isinstance(a, IntegerAttr):
        return E("const", ty, value=signed(a.value.data, width(ty)) if width(ty) else a.value.data)
    if isinstance(a, FloatAttr):
        return E("const", ty, value=a.value.data)
    return None


def splat(v: SSAValue) -> E | None:
    """The single element value of a source-independent uniform tensor (or a scalar constant), else None."""
    o = v.owner
    if isinstance(o, Block):
        return None
    n = ir.op_name(o)
    if n == "arith.constant":
        a = ir.attr(o, "value")
        if isinstance(a, DenseIntOrFPElementsAttr):
            vals = a.get_values() if a.is_splat() else None
            if vals is None:
                return None
            ty = ir.dtype(v.type)
            x = vals[0]
            return E("const", ty, value=signed(x, width(ty)) if width(ty) else x)
        return _const(a, v.type)
    if n in ("tensor.splat", "tensor.collapse_shape", "tensor.expand_shape", "tensor.extract_slice", "tensor.cast"):
        return splat(o.operands[0])
    if n == "linalg.fill":
        return splat(o.operands[0])
    if n in ("linalg.broadcast", "linalg.transpose", "linalg.copy"):
        return splat(o.operands[0])
    if n == "linalg.generic":
        g = structured(o)
        e = g.yields[o.results.index(v)]
        return e if e.op == "const" else None
    return None


def dense(v: SSAValue):
    """(shape, dtype, flat python values) of a literal tensor constant, else None."""
    o = v.owner
    if isinstance(o, Block) or ir.op_name(o) != "arith.constant" or not isinstance(v.type, TensorType):
        return None
    a = ir.attr(o, "value")
    if not isinstance(a, DenseIntOrFPElementsAttr):
        return None
    n = 1
    for d in ir.shape(v.type):
        n *= d
    vals = list(a.get_values())
    return ir.shape(v.type), ir.dtype(v.type), vals * n if len(vals) == 1 != n else vals


def is_empty(v: SSAValue) -> bool:
    return not isinstance(v.owner, Block) and ir.op_name(v.owner) == "tensor.empty"


# ---- structured operations ----------------------------------------------------------------------
@dataclass
class Struct:
    op: Operation
    ins: tuple            # SSA tensor operands
    outs: tuple           # SSA initial values
    maps: tuple           # per operand (ins then outs): tuple of loop dims, or None where not a plain dim
    iterators: tuple      # "parallel" | "reduction"
    extents: tuple        # loop bounds
    yields: tuple         # one E per result; arg leaves index ins+outs
    raw_maps: tuple = field(default=())  # AffineMap objects (generic ops), for non-projected accesses

    def used(self, e: E | None = None) -> set[int]:
        return {x.value for y in ([e] if e else self.yields) for x in y.leaves() if x.op == "arg"}

    @property
    def parallel(self) -> bool:
        return all(i == "parallel" for i in self.iterators)


def _dims(m) -> tuple:
    return tuple(getattr(r, "position", None) if type(r).__name__ == "AffineDimExpr" else None for r in m.results)


def _body(block: Block, bound: dict) -> tuple:
    env: dict = dict(bound)

    def get(v: SSAValue) -> E:
        if v in env:
            return env[v]
        o = v.owner
        if isinstance(o, Block):
            env[v] = E("arg", str(v.type), value=("outer", ir.arg_name(v)))
            return env[v]
        n = ir.op_name(o)
        ty = str(v.type)
        if n == "arith.constant":
            e = _const(ir.attr(o, "value"), v.type)
            if e is None:
                e = E("opaque", ty, value=n)
        elif n == "linalg.index":
            e = E("index", "index", value=ir.attr(o, "dim").value.data)
        elif n == "tensor.extract":
            e = E("tensor.extract", ty, tuple(get(x) for x in o.operands[1:]), o.operands[0])
        else:
            val = None
            if n in ("arith.cmpi", "arith.cmpf"):
                val = ir.attr(o, "predicate").value.data
                val = _PRED[val] if n == "arith.cmpi" else val
            e = E(n, ty, tuple(get(x) for x in o.operands), val)
            if len(o.results) > 1:
                e = E(n, ty, e.args, ("result", v.index))
        env[v] = e
        return e

    return tuple(fold(get(x)) for x in block.last_op.operands)


def structured(op: Operation) -> Struct | None:
    """Uniform view of linalg.generic and the elementwise/contraction/movement named operations."""
    n = ir.op_name(op)
    if n == "linalg.generic":
        ins, outs = tuple(op.inputs), tuple(op.outputs)
        raw = tuple(m.data for m in op.indexing_maps.data if isinstance(m, AffineMapAttr))
        maps = tuple(_dims(m) for m in raw)
        its = tuple(str(getattr(i.data, "value", i.data)) for i in op.iterator_types.data)
        bound = {}
        for i, a in enumerate(op.regions[0].blocks[0].args):
            s = splat(ins[i]) if i < len(ins) else None
            bound[a] = s if s is not None else E("arg", str(a.type), value=i)
        return Struct(op, ins, outs, maps, its, _extents(len(its), ins + outs, maps), _body(op.regions[0].blocks[0], bound), raw)
    if not n.startswith("linalg.") or not op.results:
        return None
    ops = tuple(op.operands)
    rank = len(ir.shape(op.results[0].type))
    ident = tuple(range(rank))
    arg = lambda i: splat(ops[i]) or E("arg", ir.dtype(ops[i].type), value=i)
    t = ir.dtype(op.results[0].type)

    def ext(e):
        return e if e.type == t else fold(E("arith.extsi", t, (e,)))
    par = ("parallel",)
    two = {"linalg.add": "arith.addi", "linalg.sub": "arith.subi", "linalg.mul": "arith.muli",
           "linalg.max": "arith.maxsi", "linalg.min": "arith.minsi"}
    if n in two and len(ops) == 3 and width(t):
        return Struct(op, ops[:2], ops[2:], (ident,) * 3, par * rank, ir.shape(op.results[0].type),
                      (fold(E(two[n], t, (ext(arg(0)), ext(arg(1))))),))
    if n == "linalg.copy":
        return Struct(op, ops[:1], ops[1:], (ident,) * 2, par * rank, ir.shape(op.results[0].type), (ext(arg(0)),))
    if n == "linalg.transpose":
        p = tuple(int(x) for x in op.permutation.get_values())
        src = [0] * rank
        for out_dim, in_dim in enumerate(p):
            src[in_dim] = out_dim
        return Struct(op, ops[:1], ops[1:], (tuple(src), ident), par * rank, ir.shape(op.results[0].type), (arg(0),))
    if n == "linalg.broadcast":
        new = {int(x) for x in ir.attr(op, "dimensions").get_values()}
        return Struct(op, ops[:1], ops[1:], (tuple(d for d in ident if d not in new), ident), par * rank,
                      ir.shape(op.results[0].type), (arg(0),))
    if n == "linalg.reduce" and len(op.results) == 1:
        red = {int(x) for x in ir.attr(op, "dimensions").get_values()}
        r = len(ir.shape(ops[0].type))
        b = op.regions[0].blocks[0]
        bound = {b.args[0]: arg(0), b.args[1]: E("arg", str(b.args[1].type), value=1)}
        its = tuple("reduction" if d in red else "parallel" for d in range(r))
        return Struct(op, ops[:1], ops[1:], (tuple(range(r)), tuple(d for d in range(r) if d not in red)), its,
                      ir.shape(ops[0].type), _body(b, bound))
    return None


def _extents(n: int, tensors, maps) -> tuple:
    out = [None] * n
    for v, m in zip(tensors, maps):
        for d, s in zip(m, ir.shape(v.type)):
            if d is not None:
                if out[d] not in (None, s):
                    raise ValueError(f"loop dimension {d} has extents {out[d]} and {s}")
                out[d] = s
    return tuple(out)


# ---- folding and exact evaluation ---------------------------------------------------------------
def fold(e: E) -> E:
    """Evaluate integer subtrees without payload or index leaves; floating subtrees stay as written.

    Bodies are shared DAGs: every node is folded once and equal results are interned, so the work is linear
    and equality of two folded values is identity."""
    memo: dict = {}      # id(source node) -> (source node, folded node)
    pool: dict = {}      # structural key over interned children -> node

    def intern(op, typ, args, value) -> E:
        key = (op, typ, tuple(id(a) for a in args), type(value), value)
        try:
            return pool.setdefault(key, E(op, typ, args, value))
        except TypeError:        # unhashable payload
            return E(op, typ, args, value)

    def rebuild(x: E, args: tuple) -> E:
        n = intern(x.op, x.type, args, x.value)
        if args and all(a.op == "const" for a in args) and x.op in _EVAL and width(x.type):
            try:
                return intern("const", x.type, (), int(evaluate(n, {}, {})))
            except Unsupported:
                return n
        if x.op == "arith.select":
            if args[0].op == "const":
                return args[1] if args[0].value & 1 else args[2]
            if args[1] is args[2]:
                return args[1]
        return n

    stack = [e]
    while stack:
        x = stack[-1]
        if id(x) in memo:
            stack.pop()
            continue
        todo = [a for a in x.args if id(a) not in memo]
        if todo:
            stack += todo
            continue
        memo[id(x)] = (x, rebuild(x, tuple(memo[id(a)][1] for a in x.args)))
        stack.pop()
    return memo[id(e)][1]


def _wrap(x, t: str):
    w = width(t)
    x = np.asarray(x, np.int64)
    if w >= 64:
        return x
    if w == 1:
        return x & 1
    return ((x + (1 << (w - 1))) & ((1 << w) - 1)) - (1 << (w - 1))


def _uns(x, t: str):
    w = width(t)
    return np.asarray(x, np.int64).astype(np.uint64) if w >= 64 else np.asarray(x, np.int64) & ((1 << w) - 1)


def _shift(kind):
    def f(a, b, t):
        w = width(t)
        if np.any((_uns(b, t) >= w)):
            raise Unsupported("shift amount reaches the type width")
        b = np.asarray(b, np.int64)
        return {"l": lambda: np.left_shift(a, b), "s": lambda: np.right_shift(a, b),
                "u": lambda: np.right_shift(_uns(a, t), b.astype(np.uint64) if w >= 64 else b)}[kind]()
    return f


_EVAL = {
    "arith.addi": lambda a, b, t: a + b, "arith.subi": lambda a, b, t: a - b, "arith.muli": lambda a, b, t: a * b,
    "arith.andi": lambda a, b, t: a & b, "arith.ori": lambda a, b, t: a | b, "arith.xori": lambda a, b, t: a ^ b,
    "arith.maxsi": lambda a, b, t: np.maximum(a, b), "arith.minsi": lambda a, b, t: np.minimum(a, b),
    "arith.maxui": lambda a, b, t: np.maximum(_uns(a, t), _uns(b, t)),
    "arith.minui": lambda a, b, t: np.minimum(_uns(a, t), _uns(b, t)),
    "arith.shli": _shift("l"), "arith.shrsi": _shift("s"), "arith.shrui": _shift("u"),
    "arith.extsi": None, "arith.extui": None, "arith.trunci": None, "arith.index_cast": None,
    "arith.cmpi": None, "arith.select": None,
}
_CMP = {"eq": np.equal, "ne": np.not_equal, "slt": np.less, "sle": np.less_equal, "sgt": np.greater,
        "sge": np.greater_equal, "ult": np.less, "ule": np.less_equal, "ugt": np.greater, "uge": np.greater_equal}


class Unsupported(Exception):
    """The scalar expression uses an operation outside the exact integer evaluator."""


def evaluate(e: E, args: dict, index: dict):
    """Exact value as int64 numpy (signed interpretation of e.type). args/index map positions/dims to arrays."""
    memo: dict = {}

    def ev(x: E):
        if id(x) in memo:
            return memo[id(x)]
        if width(x.type) > 64:
            raise Unsupported(f"{x.type} arithmetic")
        if x.op == "const":
            r = np.int64(x.value) if width(x.type) else None
        elif x.op == "arg":
            r = args.get(x.value)
        elif x.op == "index":
            r = index.get(x.value)
        elif x.op not in _EVAL:
            raise Unsupported(x.op)
        else:
            a = [ev(y) for y in x.args]
            t0 = x.args[0].type
            with np.errstate(over="ignore"):
                if x.op == "arith.extui":
                    r = _uns(a[0], t0)
                elif x.op == "arith.extsi":      # i1 is stored as 0/1; its signed value is 0/-1
                    r = -np.asarray(a[0], np.int64) if width(t0) == 1 else a[0]
                elif x.op in ("arith.trunci", "arith.index_cast"):
                    r = a[0]
                elif x.op == "arith.cmpi":
                    f = (lambda v: _uns(v, t0)) if x.value.startswith("u") else (lambda v: v)
                    r = _CMP[x.value](f(a[0]), f(a[1])).astype(np.int64)
                elif x.op == "arith.select":
                    r = np.where(np.asarray(a[0]) != 0, a[1], a[2])
                else:
                    r = _EVAL[x.op](a[0], a[1], t0)
                r = _wrap(np.asarray(r).astype(np.int64), x.type)
        if r is None:
            raise Unsupported(f"unbound {x}")
        memo[id(x)] = r
        return r
    return ev(e)


# ---- linear forms -------------------------------------------------------------------------------
@dataclass(frozen=True)
class Affine:
    """value == const + sum(coef * leaf)  (mod 2**width).  `exact`: also true without the modulus."""
    coefs: tuple          # ((leaf E, int), ...) nonzero, leaves are arg/index values read as signed integers
    const: int
    width: int
    exact: bool

    def coef(self, position: int) -> int:
        return sum(c for x, c in self.coefs if x.op == "arg" and x.value == position)

    def interval(self) -> tuple[int, int]:
        lo = hi = self.const
        for x, c in self.coefs:
            w = width(x.type)
            a, b = ((0, 1) if w == 1 else (-(1 << (w - 1)), (1 << (w - 1)) - 1))
            lo, hi = lo + min(a * c, b * c), hi + max(a * c, b * c)
        return lo, hi


def affine(e: E) -> Affine | None:
    """Linear form in e's own modulus.  A widening is crossed only when its operand provably did not wrap."""
    w = width(e.type)

    def make(terms: dict, c: int, exact: bool) -> Affine:
        a = Affine(tuple((x, k) for x, k in terms.items() if k), c, w, exact)
        lo, hi = a.interval()
        return Affine(a.coefs, c, w, exact and -(1 << (w - 1)) <= lo and hi < 1 << (w - 1))
    if not w:
        return None
    if e.op == "const":
        return Affine((), int(e.value), w, True)
    if e.op in ("arg", "index"):
        return Affine(((e, 1),), 0, w, w > 1)
    if e.op in ("arith.addi", "arith.subi"):
        a, b = affine(e.args[0]), affine(e.args[1])
        if a is None or b is None:
            return None
        s = 1 if e.op == "arith.addi" else -1
        t = dict(a.coefs)
        for x, k in b.coefs:
            t[x] = t.get(x, 0) + s * k
        return make(t, a.const + s * b.const, a.exact and b.exact)
    if e.op == "arith.muli":
        a, b = affine(e.args[0]), affine(e.args[1])
        if a is None or b is None or (a.coefs and b.coefs):
            return None
        if a.coefs:
            a, b = b, a
        return make({x: k * a.const for x, k in b.coefs}, b.const * a.const, a.exact and b.exact)
    if e.op == "arith.shli" and e.args[1].op == "const" and 0 <= e.args[1].value < w:
        a = affine(e.args[0])
        k = 1 << e.args[1].value
        return a and make({x: c * k for x, c in a.coefs}, a.const * k, a.exact)
    if e.op == "arith.extsi":
        a = affine(e.args[0])
        return Affine(a.coefs, a.const, w, True) if a and a.exact else None
    if e.op == "arith.extui":
        a = affine(e.args[0])
        return Affine(a.coefs, a.const, w, True) if a and a.exact and a.interval()[0] >= 0 else None
    if e.op == "arith.trunci":
        a = affine(e.args[0])
        return a and make(dict(a.coefs), a.const, a.exact)
    return None


@dataclass(frozen=True)
class Linear:
    """value == const + sum(coef * ext(leaf))  (mod 2**width) at any width up to 64.

    A leaf is (expression, "s" | "u"): an operand, or a subexpression to be evaluated first in its own type, read
    as a signed or unsigned integer of that type."""
    terms: tuple          # (((E, ext), coef), ...), coef signed and nonzero modulo 2**width
    const: int
    width: int


def linear_form(e: E) -> Linear | None:
    """Wrapping linear form of an integer expression; None when its top operation is not linear."""
    w = width(e.type)
    if not 1 < w <= 64:
        return None

    def make(terms: dict, c: int) -> Linear:
        t = {x: signed(k, w) for x, k in terms.items()}
        return Linear(tuple((x, k) for x, k in t.items() if k), signed(c, w), w)

    def part(x: E) -> Linear:
        return linear_form(x) or Linear((((x, "s"), 1),), 0, w)
    if e.op == "const":
        return make({}, int(e.value))
    if e.op == "arg":
        return make({(e, "s"): 1}, 0)
    if e.op in ("arith.addi", "arith.subi"):
        a, b, k = part(e.args[0]), part(e.args[1]), 1 if e.op == "arith.addi" else -1
        t = dict(a.terms)
        for x, c in b.terms:
            t[x] = t.get(x, 0) + k * c
        return make(t, a.const + k * b.const)
    if e.op == "arith.muli" or (e.op == "arith.shli" and e.args[1].op == "const" and 0 <= e.args[1].value < w):
        a, b = e.args if e.op == "arith.muli" else (e.args[0], E("const", e.type, value=signed(1 << e.args[1].value, w)))
        if a.op == "const":
            a, b = b, a
        fa, fb = part(a), part(b)
        if fb.terms:
            fa, fb = fb, fa
        return None if fb.terms else make({x: c * fb.const for x, c in fa.terms}, fa.const * fb.const)
    if e.op == "arith.trunci":
        f = linear_form(e.args[0]) or Linear((((e.args[0], "s"), 1),), 0, width(e.args[0].type))
        return make(dict(f.terms), f.const)
    if e.op in ("arith.extsi", "arith.extui"):
        inner, ext = e.args[0], "s" if e.op == "arith.extsi" else "u"
        n = width(inner.type)
        f = linear_form(inner)
        if inner.op != "arg" and f is not None:     # the extension distributes over a sum which cannot leave its type
            lo = hi = f.const
            for (x, s), c in f.terms:
                b = width(x.type)
                p, q = (-(1 << (b - 1)), (1 << (b - 1)) - 1) if s == "s" else (0, (1 << b) - 1)
                lo, hi = lo + min(c * p, c * q), hi + max(c * p, c * q)
            if (-(1 << (n - 1)) if ext == "s" else 0) <= lo and hi < (1 << (n - 1 if ext == "s" else n)):
                return make(dict(f.terms), f.const)
        return None if n == 1 else make({(inner, ext): 1}, 0)
    return None


@dataclass(frozen=True)
class Fit:
    weights: tuple        # per requested position
    constant: int
    relu: bool


def fit_i8(e: E, positions, clamp: tuple | None = None) -> Fit | None:
    """Weights with  e == act(sum(w*x) + c)  for one or two int8 operands, checked on every code (or pair).

    `clamp` = (lo, hi) additionally admits a final saturation, for bodies which narrow by clamping."""
    positions = tuple(positions)
    if not 1 <= len(positions) <= 2:
        return None
    grid = np.meshgrid(*[np.arange(-128, 128, dtype=np.int64)] * len(positions), indexing="ij")
    try:
        t = np.broadcast_to(evaluate(e, dict(zip(positions, grid)), {}), grid[0].shape)
    except Unsupported:
        return None
    lo, hi = clamp or (-(1 << 62), 1 << 62)

    def check(ws, c, relu):
        v = sum(w * g for w, g in zip(ws, grid)) + c
        v = np.maximum(v, 0) if relu else v
        return np.array_equal(np.clip(v, lo, hi), t)

    def line(mask):
        """Slopes from neighbouring cells of `mask`, constant from one of its cells."""
        ws = []
        for ax in range(t.ndim):
            a, b = (np.take(mask, range(0, 255), ax), np.take(mask, range(1, 256), ax))
            at = np.argwhere(a & b)
            if not len(at):
                return None
            p = tuple(at[len(at) // 2])
            q = tuple(x + (i == ax) for i, x in enumerate(p))
            ws.append(int(t[q] - t[p]))
        p = tuple(np.argwhere(mask)[0])
        return tuple(ws), int(t[p] - sum(w * int(g[p]) for w, g in zip(ws, grid)))
    for relu, mask in ((False, (t > lo) & (t < hi)), (True, (t > max(lo, 0)) & (t < hi))):
        got = line(mask)
        if got and check(*got, relu):
            return Fit(*got, relu)
    if (t == t.flat[0]).all():
        return Fit((0,) * len(positions), int(t.flat[0]), False)
    return None
