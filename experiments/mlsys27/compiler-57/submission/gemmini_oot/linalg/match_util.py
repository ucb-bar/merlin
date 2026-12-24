"""Typed-dataflow helpers shared by linalg matchers: scalar bodies as expressions, maps, literals."""
from __future__ import annotations

import struct

import numpy as np
from xdsl.dialects.builtin import AffineMapAttr, DenseIntOrFPElementsAttr, FloatAttr, IntegerAttr, StringAttr
from xdsl.ir import BlockArgument, Operation, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr

from . import ir

COMMUTATIVE = {"arith.addi", "arith.muli", "arith.addf", "arith.mulf", "arith.maxsi", "arith.minsi",
               "arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf"}


def f32(x: float) -> float:
    """Nearest binary32 value (ties to even); overflow becomes a signed infinity."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


# ---- literals --------------------------------------------------------------------------------------
def scalar_literal(v: SSAValue):
    """Python value of a scalar `arith.constant`, else None (floats are rounded to their type)."""
    op = v.owner
    if not isinstance(op, Operation) or ir.op_name(op) != "arith.constant":
        return None
    a = ir.attr(op, "value")
    if isinstance(a, IntegerAttr):
        return int(a.value.data)
    if isinstance(a, FloatAttr):
        x = float(a.value.data)
        return f32(x) if ir.dtype(v.type) == "f32" else x
    return None


def tensor_literal(v: SSAValue):
    """Row-major list of a literal tensor (dense constant, or a fill/splat of a scalar literal), else None."""
    op = v.owner
    if not isinstance(op, Operation):
        return None
    name, shape = ir.op_name(op), ir.shape(v.type)
    n = 1
    for d in shape:
        n *= d
    if name == "arith.constant":
        a = ir.attr(op, "value")
        if not isinstance(a, DenseIntOrFPElementsAttr):
            return None
        vals = list(a.get_values())
        if len(vals) == 1:
            vals = vals * n
        if len(vals) != n:
            return None
        return [f32(x) for x in vals] if ir.dtype(v.type) == "f32" else vals
    if name in ("linalg.fill", "tensor.splat"):
        x = scalar_literal(op.operands[0])
        return None if x is None else [x] * n
    if name == "tensor.from_elements":
        vals = [scalar_literal(x) for x in op.operands]
        return None if None in vals else vals
    return None


def is_empty(v: SSAValue) -> bool:
    return isinstance(v.owner, Operation) and ir.op_name(v.owner) == "tensor.empty"


# ---- scalar bodies ---------------------------------------------------------------------------------
# Expression := ("arg", i, type) | ("lit", value, type) | ("live", i, type) | (op name, result type, operand, ...)
_LESS = {"slt", "sle", "olt", "ole", "ult", "ule"}
_MORE = {"sgt", "sge", "ogt", "oge", "ugt", "uge"}
_CMPI = ("eq", "ne", "slt", "sle", "sgt", "sge")          # unsigned integer orders are not a signed max
_CMPF = ("false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno", "true")


def _select(op, walk):
    """`select(a < b, a, b)` and its mirrored spellings as max/min.  Exact for ordered values: no caller admits
    an expression whose operands can be NaN, and the sign of a zero is lost by the integer conversion."""
    cmp = op.operands[0].owner
    if not isinstance(cmp, Operation) or ir.op_name(cmp) not in ("arith.cmpi", "arith.cmpf"):
        return None
    is_int, code = ir.op_name(cmp) == "arith.cmpi", ir.attr(cmp, "predicate").value.data
    table = _CMPI if is_int else _CMPF
    pred = table[code] if code < len(table) else ""
    a, b, x, y = (walk(v) for v in (*cmp.operands, *op.operands[1:]))
    if None in (a, b, x, y) or pred not in _LESS | _MORE or (x, y) not in ((a, b), (b, a)):
        return None
    small = (pred in _LESS) == ((x, y) == (a, b))
    name = ("arith.minsi" if small else "arith.maxsi") if is_int else ("arith.minimumf" if small else "arith.maximumf")
    return (name, ir.dtype(op.results[0].type), *sorted((a, b), key=_key))
def _key(e):
    return repr(e)


def body_expr(op: Operation, live: list | None = None):
    """The yielded value of a one-result region op as an expression over its block arguments.
    Scalars extracted outside the region from a function argument are appended to `live` when it is given.

    Operands of commutative operations are ordered canonically.  None when the body has several blocks,
    several results, or an operation which carries information this form would lose."""
    if len(op.regions) != 1 or len(op.regions[0].blocks) != 1:
        return None
    block = op.regions[0].block
    term = block.last_op
    if term is None or ir.op_name(term) != "linalg.yield" or len(term.operands) != 1:
        return None

    def walk(v):
        if isinstance(v, BlockArgument):
            return ("arg", v.index, ir.dtype(v.type)) if v.owner is block else None
        x = scalar_literal(v)
        if x is not None:
            return ("lit", x, ir.dtype(v.type))
        o = v.owner
        name = ir.op_name(o)
        if name == "tensor.extract" and live is not None:
            at = [scalar_literal(i) for i in o.operands[1:]]
            if not isinstance(o.operands[0], BlockArgument) or any(i != 0 for i in at) or any(
                    d != 1 for d in ir.shape(o.operands[0].type)):
                return None
            if o.operands[0] not in live:
                live.append(o.operands[0])
            return ("live", live.index(o.operands[0]), ir.dtype(v.type))
        if name == "arith.select":
            return _select(o, walk)
        if len(o.results) != 1 or o.regions or not name.startswith(("arith.", "math.")) or name.startswith("arith.cmp"):
            return None
        for flag in ("overflowFlags", "fastmath", "roundingmode"):
            a = ir.attr(o, flag)
            if a is not None and str(a) not in ("#arith.overflow<none>", "#arith.fastmath<none>"):
                return None
        xs = [walk(p) for p in o.operands]
        if any(p is None for p in xs):
            return None
        if name in COMMUTATIVE:
            xs.sort(key=_key)
        return (name, ir.dtype(v.type), *xs)

    return walk(term.operands[0])


def split(e, name: str):
    """(other operands around one literal, literal) of a commutative node `name(x, literal)`, else None."""
    if not isinstance(e, tuple) or e[0] != name or len(e) != 4:
        return None
    a, b = e[2], e[3]
    if b[0] == "lit" and a[0] != "lit":
        return a, b[1]
    if a[0] == "lit" and b[0] != "lit":
        return b, a[1]
    return None


# ---- indexing maps ---------------------------------------------------------------------------------
def maps(op: Operation):
    """Each indexing map as a tuple of dim numbers; `("c", k)` marks a constant index; None if neither."""
    a = ir.attr(op, "indexing_maps")
    if a is None:
        return None
    out = []
    for m in a.data:
        if not isinstance(m, AffineMapAttr):
            return None
        row = []
        for r in m.data.results:
            if isinstance(r, AffineDimExpr):
                row.append(r.position)
            elif isinstance(r, AffineConstantExpr):
                row.append(("c", r.value))
            else:
                row.append(None)
        out.append(tuple(row))
    return out


def iterators(op: Operation):
    a = ir.attr(op, "iterator_types")
    if a is None:
        return None
    return [x.data if isinstance(x, StringAttr) else x.data.value for x in a.data]


def dps(op: Operation):
    """(inputs, inits) of a destination-style op."""
    sizes = ir.attr(op, "operandSegmentSizes")
    ops = list(op.operands)
    n = len(ops) - 1 if sizes is None else list(sizes.get_values())[0]
    return ops[:n], ops[n:]


# ---- monotone scalar functions ---------------------------------------------------------------------
_INT = {"i8": 8, "i16": 16, "i32": 32, "i64": 64}
_FLT = {"f32": np.float32, "f64": np.float64}


def _fits(t, *ends):
    b = _INT[t]
    return all((x >= -(1 << (b - 1))).all() and (x <= (1 << (b - 1)) - 1).all() for x in ends)


class Monotone:
    """An expression of one integer argument, proven monotone and free of wrap and poison over [lo, hi].

    `values` maps every other argument to a [columns, 1] array.  `f(x)` evaluates it exactly in the source
    types; `sign` is its direction per column.  `slope`/`offset` describe its linear part (a hint, not a proof)."""

    def __init__(self, e, arg: int, values: dict, lo: int, hi: int):
        self.arg, self.values = arg, values
        self.lo, self.hi = (np.array([[x]], np.int64) for x in (lo, hi))
        with np.errstate(all="ignore"):
            self.f, self.sign, _, _, self.slope, self.offset = self.rec(e)

    def rec(self, e):
        """(function, direction, value at lo, value at hi, slope, offset); ValueError when unproven."""
        op, t = e[0], e[1]
        if op == "lit" or (op == "arg" and t != self.arg):
            x = np.array([[e[1]]]) if op == "lit" else self.values[t]
            x = x.astype(_FLT[e[2]] if e[2] in _FLT else np.int64)
            if not np.isfinite(x).all():
                raise ValueError("non-finite literal")
            return (lambda v: x), np.zeros(x.shape, int), x, x, np.zeros(x.shape), x.astype(float)
        if op == "arg":
            return (lambda v: v), np.ones((1, 1), int), self.lo, self.hi, np.ones((1, 1)), np.zeros((1, 1))
        if t not in _INT and t not in _FLT:
            raise ValueError(f"type {t}")
        subs = [self.rec(x) for x in e[2:]]
        fs, ds = [s[0] for s in subs], [s[1] for s in subs]
        name = op.split(".")[1]
        slope, off = subs[0][4], subs[0][5]
        if len(subs) == 1:
            to = _FLT.get(t, np.int64)
            fn = {"extsi": lambda x: x, "trunci": lambda x: x, "sitofp": lambda x: x.astype(to), "extf": lambda x: x.astype(to),
                  "truncf": lambda x: x.astype(to), "roundeven": np.rint, "negf": np.negative,
                  "fptosi": lambda x: np.clip(np.trunc(x), -(2.0 ** 62), 2.0 ** 62).astype(np.int64)}.get(name)
            if fn is None:
                raise ValueError(op)
            d = -ds[0] if name == "negf" else ds[0]
            slope, off = (-slope, -off) if name == "negf" else (slope, off)
            f = lambda v: fn(fs[0](v))
        else:
            (f0, f1), (d0, d1), (s1, o1) = fs, ds, (subs[1][4], subs[1][5])
            if name in ("subi", "subf"):
                d1, s1, o1 = -d1, -s1, -o1
            fn = {"addi": np.add, "addf": np.add, "subi": np.subtract, "subf": np.subtract, "muli": np.multiply, "mulf": np.multiply,
                  "divf": np.divide, "maxsi": np.maximum, "minsi": np.minimum, "maximumf": np.maximum, "minimumf": np.minimum,
                  "maxnumf": np.maximum, "minnumf": np.minimum}.get(name)
            if fn is None:
                raise ValueError(op)
            if name in ("muli", "mulf", "divf"):
                if (d1 != 0).any():
                    if name == "divf" or (d0 != 0).any():
                        raise ValueError("product of two variables")
                    d0, slope, off, d1, s1, o1 = d1, s1, o1, d0, slope, off
                if name == "divf" and (o1 == 0).any():
                    raise ValueError("division by zero")
                k = 1 / o1 if name == "divf" else o1
                d, slope, off = d0 * np.sign(o1).astype(int), slope * k, off * k
            else:
                if (d0 * d1 < 0).any():
                    raise ValueError("opposite directions")
                d = np.where(d0 != 0, d0, d1)
                if name.startswith(("add", "sub")):
                    slope, off = slope + s1, off + o1
                else:                               # a bound does not change the linear part it limits
                    keep = d0 != 0
                    slope, off = np.where(keep, slope, s1), np.where(keep, off, o1)
            f = lambda v: fn(f0(v), f1(v))
        a, b = f(self.lo), f(self.hi)
        if t in _INT:
            if name == "fptosi" and not all(np.isfinite(fs[0](x)).all() for x in (self.lo, self.hi)):
                raise ValueError("conversion of a non-finite value")
            if not _fits(t, a, b):
                raise ValueError("integer result leaves its type")
        elif np.isnan(a).any() or np.isnan(b).any():
            raise ValueError("NaN")
        return f, d, a, b, slope, off


def thresholds(f, sign, lo: int, hi: int):
    """[columns, 255]: how far into [lo, hi] (walking in the rising direction) f first reaches -127..127."""
    level = np.arange(-127, 128, dtype=np.int64)[None, :]
    n = sign.shape[0]
    a, b = np.full((n, 255), lo, np.int64), np.full((n, 255), hi + 1, np.int64)
    with np.errstate(all="ignore"):
        while (a < b).any():
            mid = (a + b) // 2
            x = np.minimum(mid, hi)
            up = f(np.where(sign >= 0, x, lo + hi - x)) >= level
            live = a < b
            b, a = np.where(live & up, mid, b), np.where(live & ~up, mid + 1, a)
    return a


def device_readout(x, scale, relu, shift):
    """What the store applies to an int32 accumulator x + shift, in int64."""
    v = x + shift
    if relu:
        v = np.maximum(v, 0)
    return np.clip(np.rint(v.astype(np.float32) * scale), -128, 127).astype(np.int64)


def prove_readout(fn: Monotone):
    """Device form of an int8-valued Monotone: (scales, relu, shifts, low, high) or None.

    fn(x) == clamp(device(x + shift), low, high) on the whole domain, per column.  Both sides are monotone step
    functions, so equality of all 255 thresholds and of the direction is equality everywhere."""
    lo, hi = int(fn.lo[0, 0]), int(fn.hi[0, 0])
    n = max(fn.sign.shape[0], fn.slope.shape[0], fn.offset.shape[0])
    sign = np.broadcast_to(fn.sign, (n, 1)).copy()
    with np.errstate(all="ignore"):
        s0 = np.broadcast_to(fn.slope, (n, 1)).astype(np.float32)
        ends = np.concatenate([np.broadcast_to(fn.f(e), (n, 1)) for e in (fn.lo, fn.hi)], 1)
        shift = np.where(s0 != 0, np.rint(np.broadcast_to(fn.offset, (n, 1)) / np.where(s0 != 0, fn.slope, 1)), 0)
    if not np.isfinite(s0).all() or (np.abs(shift) > 1 << 31).any():
        return None
    shift = shift.astype(np.int64)
    sign[s0 == 0] = 1
    want = thresholds(lambda x: np.broadcast_to(fn.f(x), x.shape), sign, lo, hi)
    fmin, fmax = ends.min(1, keepdims=True), ends.max(1, keepdims=True)
    moves = (0, 1, -1) if shift.any() else (0,)
    for relu in ([True] if (fmin >= 0).all() and (s0 >= 0).all() else []) + [False]:
        with np.errstate(all="ignore"):
            d = np.concatenate([device_readout(e, s0, relu, shift) for e in (fn.lo, fn.hi)], 1)
        low, high = np.unique(fmin[d.min(1, keepdims=True) < fmin]), np.unique(fmax[d.max(1, keepdims=True) > fmax])
        if len(low) > 1 or len(high) > 1:
            continue
        low, high = int(low[0]) if len(low) else -128, int(high[0]) if len(high) else 127
        scale, move, open_ = s0.copy(), shift.copy(), np.ones(n, bool)
        for ulp in (0, 1, -1, 2, -2):
            for dc in moves:
                s = s0.copy()
                for _ in range(abs(ulp)):
                    s = np.nextafter(s, np.float32(np.inf if ulp > 0 else -np.inf))
                c = shift + dc
                ok = (lo + c >= -(1 << 31)) & (hi + c <= (1 << 31) - 1) & (np.sign(s) == np.sign(s0)) & np.isfinite(s)
                got = thresholds(lambda x: np.clip(device_readout(x, s, relu, c), low, high), sign, lo, hi)
                hit = open_ & ok[:, 0] & (got == want).all(1)
                scale[hit], move[hit] = s[hit], c[hit]
                open_ &= ~hit
                if not open_.any():
                    return scale[:, 0], relu, move[:, 0], low, high
    return None
