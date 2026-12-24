"""Fused compositions: contraction or operand sum -> accumulator stages -> readouts of the same accumulator.

A function is a composition when every result, and every int8 value a result is made of, is
`exit(stages(producer))`:
  producer  sum_k A[batch, m, k] * W[batch, k, n] (W an argument, a literal or an earlier result), or
            round(sl*L) + round(sr*R) over int8 tensors
  stages    + int32 seed (full, per column, per row, scalar), + c * int8 residual, all before the only rounding
  exit      the raw int32 accumulator, or a scalar body proven equal to relu? -> f32 -> * gain -> round-even ->
            saturate int8, possibly after an integer shift of the accumulator and before a clamp of the code
Everything is read from SSA dataflow, indexing maps and scalar bodies.  Axes are followed through every map, so
operands, stages and results may be stored in any order; a layout the mesh cannot read is transposed first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from xdsl.ir import BlockArgument, Operation

from ..program import Decline, Op, Program, prod
from ..wholeprog import bind_single_task
from . import ir
from .match_util import Monotone, body_expr, device_readout, dps, f32, iterators, maps, prove_readout, split, tensor_literal

PRIORITY = 10    # claims (or refuses) only results produced by a contraction or a two-operand int8 sum

MESH_MIN, MESH_MAX = -(1 << 19), (1 << 19) - 1   # native_unit_contract.mesh_mac.os_value_bound
MAX_K = 131071                                    # k_extension_within.max_k
F32_EXACT = 1 << 24                               # every int32 of at most this magnitude converts exactly
MAX_LITERAL = 1 << 22                             # elements of an expanded literal seed
I32 = (-(1 << 31), (1 << 31) - 1)
DIM = 16


class NotThisForm(Exception):
    """The program is well formed but is not a composition; another matcher may own it."""


def need(cond):
    if not cond:
        raise NotThisForm


@dataclass
class Seed:
    """An int32 operand of the accumulator; strides in bytes between rows and between batches."""
    name: str
    row: int
    batch: int


@dataclass
class Exit:
    """One store of the accumulator [batch, m, n]."""
    dst: str
    dtype: str
    relu: bool = False
    gains: list | None = None            # one f32 per column
    live: str | None = None              # run-time f32 argument: one word, or one per column
    live_columns: bool = False


@dataclass
class Unit:
    """One accumulator [b, m, n] and its exits. Operand names refer to Program tensors."""
    b: int
    m: int
    n: int
    k: int = 0
    producer: str = "contraction"        # | "operand_sum" | "load" (the seeds are the whole accumulator)
    a: str = ""                          # contraction: A[b, m, k]; operand_sum: left operand
    w: str = ""                          # contraction: W[b, k, n], or [b, n, k] when w_swapped; operand_sum: right
    w_swapped: bool = False
    repeat_a: bool = False               # the operand has no batch extent: every batch reads the same bytes
    repeat_w: bool = False
    load_scales: list | None = None      # operand_sum: one (left, right) pair per column
    seeds: list = field(default_factory=list)
    extension: list = field(default_factory=list)   # [(R[b, m, n], integer c)]
    exits: list = field(default_factory=list)
    dataflow: str = "WS"
    literal_w: object = None             # numpy [k, n] when W is a literal
    level: int = 0                       # 1 + the level of every unit it reads


# ---- axes ------------------------------------------------------------------------------------------
def _owner(v):
    return v.owner if isinstance(v.owner, Operation) else None


def _parallel(op, axes):
    """loop -> canonical result dimension of an all-parallel generic whose result has the given axes."""
    need(op is not None and ir.op_name(op) == "linalg.generic" and len(op.results) == 1)
    its, mm = iterators(op), maps(op)
    need(mm is not None and all(i == "parallel" for i in its) and all(isinstance(r, int) for r in mm[-1]))
    need(sorted(mm[-1]) == list(range(len(its))))
    return dict(zip(mm[-1], axes)), mm


def _axes(m, loops, v):
    """Canonical dimension of every axis of operand v read through map m; None for a unit axis read at 0."""
    out = []
    for r, d in zip(m, ir.shape(v.type), strict=True):
        if isinstance(r, tuple) and r[1] == 0 and d == 1:
            out.append(None)
        else:
            need(isinstance(r, int) and r in loops and loops[r] not in out)
            out.append(loops[r])
    return tuple(out)


# ---- readout ---------------------------------------------------------------------------------------
_MAX, _MIN = ("arith.maximumf", "arith.maxnumf"), ("arith.minimumf", "arith.minnumf")


def _bound(e, names):
    for n in names:
        s = split(e, n)
        if s:
            return s
    return None


def _code_bound(c, inside):
    """A bound c, inside or outside the rounding, as a bound of the int8 code: the conversion truncates toward zero."""
    need(not math.isnan(c))
    if math.isinf(c):
        return c
    need(not inside or c.is_integer())        # a fractional bound inside the rounding is not a bound of the code
    return float(math.trunc(c))


def _live_body(e, src_arg, src_type, gain):
    """(low, high) when e = clamp(rne(relu?(f32(acc)) * gain), low, high) for a run-time gain.

    The declared domain of a run-time scale is finite and non-negative, so relu commutes with it, and every
    monotone bound outside the product moves through the rounding."""
    need(e is not None and e[0] == "arith.fptosi" and e[1] == "i8")
    e, low, high, rounded = e[2], -math.inf, math.inf, False
    while True:
        if (s := _bound(e, _MAX)) is not None:
            low = min(max(_code_bound(s[1], rounded), low), high)
        elif (s := _bound(e, _MIN)) is not None:
            high = max(min(_code_bound(s[1], rounded), high), low)
        elif e[0] == "math.roundeven" and not rounded:
            e, rounded = e[2], True
            continue
        else:
            break
        e = s[0]
    need(rounded and e[0] == "arith.mulf" and e[1] == "f32" and gain in e[2:])
    e = e[3] if e[2] == gain else e[2]
    while (s := _bound(e, _MAX)) is not None:
        need(s[1] == 0)
        e, low = s[0], min(max(low, 0), high)
    need(e[0] == "arith.sitofp" and e[1] == "f32")
    e = e[2]
    while (s := split(e, "arith.maxsi")) is not None:
        need(s[1] == 0)
        e, low = s[0], min(max(low, 0), high)
    need(e == ("arg", src_arg, src_type) and -128 <= low <= high <= 127)
    return int(low), int(high)


def _readout_body(e, src_type: str):
    """(relu, relu_before_scale, literal gain | None) when `e` is a saturating readout of argument 0, its gain a
    literal or argument 1.  Syntactic form used by linalg/convolution.py."""
    if e is None or e[0] != "arith.fptosi" or e[1] != "i8":
        return None
    e, relu_after, lo, hi = e[2], False, False, False
    while (s := _bound(e, _MAX + _MIN)) is not None:
        is_min = e[0] in _MIN
        if s[1] != 127.0 if is_min else s[1] not in (-128.0, 0.0):
            return None
        hi, lo, relu_after = hi or is_min, lo or s[1] == -128.0, relu_after or s[1] == 0.0
        e = s[0]
    if not hi or not (lo or relu_after) or e[0] != "math.roundeven":
        return None
    e = e[2]
    while (s := _bound(e, _MAX)) is not None and s[1] == 0:
        e, relu_after = s[0], True
    if e[0] != "arith.mulf" or e[1] != "f32":
        return None
    s, g = split(e, "arith.mulf"), ("arg", 1, "f32")
    if s:
        e, gain = s
    elif g in e[2:]:
        e, gain = (e[3] if e[2] == g else e[2]), None
    else:
        return None
    relu_before = False
    while (s := _bound(e, _MAX)) is not None and s[1] == 0:
        e, relu_before = s[0], True
    if e[0] != "arith.sitofp" or e[1] != "f32":
        return None
    e = e[2]
    while (s := split(e, "arith.maxsi")) and s[1] == 0:
        e, relu_before = s[0], True
    return (relu_before or relu_after, relu_before, gain) if e == ("arg", 0, src_type) else None


@dataclass
class Readout:
    """A scalar body applied to one integer source, before the producer's layout is known."""
    source: object                       # SSA value
    axes: tuple                          # its axes in canonical dimensions
    arg: int
    expr: object
    literals: list                       # [(argument position, numpy values, axes)]
    live: object = None                  # (SSA value, axes) of a run-time gain
    bounds: tuple | None = None          # (low, high) with a run-time gain


def _readout(op, axes, src_type) -> Readout:
    """The i8 readout made by `op`; NotThisForm otherwise."""
    loops, mm = _parallel(op, axes)
    ins, _ = dps(op)
    need(ir.dtype(op.results[0].type) == "i8")
    captured = []
    e = body_expr(op, captured)
    need(e is not None and _rounds(e))
    src, literals, live, gain = [], [], [], None
    for i, (v, m) in enumerate(zip(ins, mm)):
        ax = _axes(m, loops, v)
        lit = tensor_literal(v) if ir.dtype(v.type) in ("f32", "i32") else None
        if lit is not None:
            literals.append((i, np.array(lit).reshape(ir.shape(v.type)), ax))
        elif ir.dtype(v.type) == "f32":
            need(isinstance(v, BlockArgument))
            live.append((v, ax))
            gain = ("arg", i, "f32")
        else:
            src.append((i, v, ax))
    for i, v in enumerate(captured):
        need(ir.dtype(v.type) == "f32")
        live.append((v, (None,) * len(ir.shape(v.type))))
        gain = ("live", i, "f32")
    need(len(src) == 1 and len(live) <= 1 and ir.dtype(src[0][1].type) == src_type)
    i, v, ax = src[0]
    if live:
        need(not literals)
        return Readout(v, ax, i, e, [], live[0], _live_body(e, i, src_type, gain))
    return Readout(v, ax, i, e, literals)


def _rounds(e) -> bool:
    return isinstance(e, tuple) and (e[0] == "math.roundeven" or any(_rounds(x) for x in e[1:]))


def _columns(literals, layout):
    """{argument: [columns, 1] values} of literal operands which vary along output columns only."""
    out = {}
    for i, x, ax in literals:
        extra = [d for d, a in zip(x.shape, ax) if a is not None and a not in layout.q and d > 1]
        need(not extra)
        out[i] = np.broadcast_to(layout.spread(x, ax, layout.q), layout.qshape).reshape(-1, 1)
    return out


def _prove(r: Readout, layout, lo, hi):
    """(gains, relu, shifts, low, high) of a literal readout over accumulators in [lo, hi], or Decline."""
    values, n = _columns(r.literals, layout), layout.n
    if values:
        table = np.concatenate([values[i] for i in sorted(values)], 1)
        distinct, where = np.unique(table, axis=0, return_inverse=True)
        values = {i: distinct[:, [c]] for c, i in enumerate(sorted(values))}
    else:
        where = np.zeros(n, int)
    try:
        fn = Monotone(r.expr, r.arg, values, lo, hi)
    except ValueError as why:
        raise Decline(f"int8 readout has no exactness proof: {why}", "linalg.generic") from None
    form = prove_readout(fn)
    if form is None:
        raise Decline("int8 readout is not one f32 product, half-even rounding and saturation over the reachable "
                      "accumulator range", "linalg.generic")
    scale, relu, shift, low, high = form
    pick = np.zeros(n, int) if len(scale) == 1 else where.reshape(-1)
    return [float(x) for x in scale[pick]], relu, shift[pick], low, high


# ---- layout ----------------------------------------------------------------------------------------
class Layout:
    """Canonical result dimensions grouped as batch, rows and columns (each a contiguous run)."""

    def __init__(self, shape, batch, rows, cols):
        self.shape, self.batch, self.p, self.q = shape, batch, rows, cols
        size = lambda g: prod(shape[d] for d in g)
        self.b, self.m, self.n = size(batch), size(rows), size(cols)
        self.qshape = tuple(shape[d] for d in cols)

    def order(self, axes, *groups):
        """True when the nontrivial axes of an operand are exactly the groups' dimensions in that order."""
        big = lambda ds: [d for d in ds if d is not None and self.extent(d) > 1]
        return big(axes) == big([d for g in groups for d in g])

    def extent(self, d):
        return d[1] if isinstance(d, tuple) else self.shape[d]

    def spread(self, x, axes, dims):
        """numpy x with the given axes as an array over `dims` (extent 1 where it does not vary)."""
        x = x.reshape([d for d, a in zip(x.shape, axes) if a is not None])
        axes = [a for a in axes if a is not None]
        extra = [i for i, a in enumerate(axes) if a not in dims]
        need(all(x.shape[i] == 1 for i in extra))
        x = np.squeeze(x, tuple(extra))
        axes = [a for a in axes if a in dims]
        x = x.transpose([axes.index(d) for d in dims if d in axes])
        return x.reshape([self.shape[d] if d in axes else 1 for d in dims])


# ---- accumulator stages ----------------------------------------------------------------------------
_EXT = lambda i: ("arith.extsi", "i32", ("arg", i, "i8"))


def _coefficient(e, i):
    """Integer c when `e` is exactly c * sext(arg i); Decline for a rounded non-integer product."""
    if e == _EXT(i):
        return 1
    s = split(e, "arith.muli")
    if s and s[0] == _EXT(i):
        return s[1]
    if e[0] != "arith.fptosi" or e[1] != "i32":
        return None
    e = e[2]
    if e[0] == "math.roundeven":
        e = e[2]
    if e == ("arith.sitofp", "f32", ("arg", i, "i8")):
        return 1
    s = split(e, "arith.mulf")
    if not s or s[0] != ("arith.sitofp", "f32", ("arg", i, "i8")):
        return None
    c = s[1]
    if not math.isfinite(c) or c != int(c):
        raise Decline("K-extension coefficient must be an exact integer", "linalg.generic")
    return int(c) if abs(c) * 128 <= F32_EXACT else None


def _stage(op, axes):
    """(accumulator, its axes, [added terms]) of an elementwise accumulator addition.

    A term is ("seed", value, axes, sign), ("constant", c) or ("extension", value, axes, c)."""
    loops, mm = _parallel(op, axes)
    ins, _ = dps(op)
    need(ir.dtype(op.results[0].type) == "i32")
    e = body_expr(op)
    need(e is not None)
    terms, acc = [], []

    def walk(e, sign):
        if e[0] in ("arith.addi", "arith.subi") and e[1] == "i32":
            walk(e[2], sign)
            walk(e[3], sign if e[0] == "arith.addi" else -sign)
        elif e[0] == "lit":
            terms.append(("constant", sign * e[1]))
        elif e[0] == "arg" and e[2] == "i32":
            v, ax = ins[e[1]], _axes(mm[e[1]], loops, ins[e[1]])
            lit = tensor_literal(v)
            if lit is None and not isinstance(v, BlockArgument):
                need(sign == 1)
                acc.append((v, ax))
            else:
                need(sign == 1 or lit is not None)
                terms.append(("seed", v, ax, sign))
        else:
            args = {x for x in _args(e)}
            need(len(args) == 1)
            i = args.pop()
            c = _coefficient(e, i)
            need(c is not None)
            terms.append(("extension", ins[i], _axes(mm[i], loops, ins[i]), sign * c))

    walk(e, 1)
    need(len(acc) == 1)
    return acc[0][0], acc[0][1], terms


def _args(e):
    if e[0] == "arg":
        yield e[1]
    elif e[0] not in ("lit", "live"):
        for x in e[2:]:
            yield from _args(x)


# ---- producers -------------------------------------------------------------------------------------
def _is_contraction(op) -> bool:
    if op is None or ir.op_name(op) != "linalg.generic" or "reduction" not in (iterators(op) or []):
        return False
    ins, outs = dps(op)
    if len(ins) != 2 or len(outs) != 1 or maps(op) is None:
        return False
    mul = tuple(sorted((_EXT(0), _EXT(1)), key=repr))
    e = body_expr(op)
    return e is not None and e[:2] == ("arith.addi", "i32") and {e[2], e[3]} == {("arg", 2, "i32"), ("arith.muli", "i32", *mul)}


def _contraction(op, axes, shape):
    """(layout, A value/axes, W value/axes, reduction dims, init value/axes) with A owning the rows."""
    ins, outs = dps(op)
    its, mm = iterators(op), maps(op)
    par = [i for i, t in enumerate(its) if t == "parallel"]
    need(all(isinstance(r, int) for r in mm[2]) and sorted(mm[2]) == par)
    loops = dict(zip(mm[2], axes))
    for i, t in enumerate(its):
        if t != "parallel":
            sizes = {ir.shape(v.type)[m.index(i)] for v, m in zip(ins, mm) if i in m}
            need(len(sizes) == 1)
            loops[i] = ("k", sizes.pop(), i)
    x, y = (_axes(mm[i], loops, ins[i]) for i in (0, 1))
    red = [loops[i] for i, t in enumerate(its) if t != "parallel"]
    need(all(r[1] == 1 or (r in x and r in y) for r in red))
    dims = [d for d in range(len(shape))]
    need(all(d in axes for d in dims))
    both = [d for d in dims if d in x and d in y]
    rest = dims[len(both):]
    need(both == dims[: len(both)] and all(d in x or d in y or shape[d] == 1 for d in rest))
    own = [0 if d in x else 1 if d in y else None for d in rest]
    for i, o in enumerate(own):                  # a unit dimension of neither operand joins its neighbour
        if o is None:
            own[i] = own[i - 1] if i else next((v for v in own if v is not None), 0)
    turns = [i for i in range(1, len(own)) if own[i] != own[i - 1]]
    if len(turns) == 2 and all(shape[d] == 1 for d in both):
        # Leading dimensions of one operand are batches which replay the other operand.
        t = turns[0]
        both, rest, own = both + rest[:t], rest[t:], own[t:]
    cut = next((i for i in range(1, len(own)) if own[i] != own[i - 1]), None)
    if cut is None:                              # one operand owns every dimension: they are the columns
        rows, cols, w = [], rest, own[0] if own else 1
    else:
        rows, cols, w = rest[:cut], rest[cut:], own[cut]
        need(all(o == w for o in own[cut:]))
    a = 1 - w
    ax = (x, y)
    return Layout(shape, both, rows, cols), (ins[a], ax[a]), (ins[w], ax[w]), red, (outs[0], _axes(mm[2], loops, outs[0]))


def _operand_sum(op, axes):
    """([(value, axes)] * 2, (left, right) load scales) for a two-operand int8 sum widened to i32."""
    loops, mm = _parallel(op, axes)
    ins, _ = dps(op)
    need(len(ins) == 2 and [ir.dtype(v.type) for v in ins] == ["i8", "i8"] and ir.dtype(op.results[0].type) == "i32")
    e = body_expr(op)
    need(e is not None)
    values = [(v, _axes(m, loops, v)) for v, m in zip(ins, mm)]
    if e[0] == "arith.addi" and {e[2], e[3]} == {_EXT(0), _EXT(1)}:
        return values, (1.0, 1.0)
    need(e[0] == "arith.fptosi" and e[2][0] == "math.roundeven" and e[2][2][0] == "arith.addf")
    scales = {}
    for t in e[2][2][2:]:
        x, c = split(t, "arith.mulf") or (t, 1.0)
        need(x[0] == "arith.sitofp" and x[1] == "f32" and x[2][0] == "arg")
        scales[x[2][1]] = c
    need(set(scales) == {0, 1})
    return values, (scales[0], scales[1])


def _screen_sum(kind, pairs, readout, layout):
    """Exhaustive proof over all 65536 int8 pairs for every distinct (left, right, readout) column.

    Returns device load scales per column and the exit's (gains, relu, low, high)."""
    if kind == "per_operand":
        if not all(0 < s <= 1 for p in pairs for s in p):
            raise Decline("operand multiplier must lie in (0, 1]", "linalg.generic")
    elif not all(math.isfinite(s) and s > 0 for p in pairs for s in p):
        raise Decline("operand multiplier must be positive and finite", "linalg.generic")
    peaks = [1.0 if kind == "per_operand" else max(1.0, *p) for p in pairs]
    loads = [(f32(l / t), f32(r / t)) for (l, r), t in zip(pairs, peaks)]
    x = np.arange(-128, 128, dtype=np.int64)
    byte = lambda s: np.clip(np.rint(x.astype(np.float32) * np.float32(s)), -128, 127).astype(np.int64)

    def total(p):
        if kind == "per_operand":
            return byte(p[0])[:, None] + byte(p[1])[None, :]
        with np.errstate(all="ignore"):
            t = np.rint((x.astype(np.float32) * np.float32(p[0]))[:, None] + (x.astype(np.float32) * np.float32(p[1]))[None, :])
        if np.abs(t).max() > F32_EXACT:
            raise Decline("operand multiplier leaves the exact accumulator range", "linalg.generic")
        return t.astype(np.int64)

    if readout is None:
        gains, relu, low, high = None, False, -128, 127
        if any(t != 1.0 for t in peaks):
            raise Decline("a scaled operand sum has no exact full-width accumulator exit", "linalg.generic")
        source = lambda j, v: v
        device = lambda j, v: v
        values = {}
    else:
        reach = max(int(np.abs(total(p)).max()) for p in set(pairs))
        gains, relu, shift, low, high = _prove(readout, layout, -reach, reach)
        if min(gains) <= 0 or shift.any():
            raise Decline("operand-sum readout multiplier must be positive", "linalg.generic")
        values = _columns(readout.literals, layout)
        fn = Monotone(readout.expr, readout.arg, values, -reach, reach)
        gains = [f32(g * t) for g, t in zip(gains, peaks)]
        source = lambda j, v: _column(fn, j, v)
        device = lambda j, v: np.clip(device_readout(v, np.float32(gains[j]), relu, 0), low, high)
    seen = set()
    for j, p in enumerate(pairs):
        key = (p, None if gains is None else gains[j], tuple(float(values[i][j, 0]) for i in sorted(values)))
        if key in seen:
            continue
        seen.add(key)
        got = device(j, byte(loads[j][0])[:, None] + byte(loads[j][1])[None, :])
        bad = np.argwhere(source(j, total(p)) != got)
        if len(bad):
            raise Decline("scaled operand sum: rounding each load differs from the single source rounding "
                          f"(operands {bad[0][0] - 128}, {bad[0][1] - 128}, multipliers {p[0]!r}, {p[1]!r})", "linalg.generic")
    return loads, gains, relu, low, high


def _column(fn, j, v):
    """fn at a [256, 256] table of accumulators in column j."""
    n = max(fn.f(fn.lo).shape[0], 1)
    flat = np.unique(v)
    row = fn.f(np.broadcast_to(flat[None, :], (n, flat.size)))
    return row[min(j, row.shape[0] - 1)][np.searchsorted(flat, v)]


# ---- pooling refusal -------------------------------------------------------------------------------
def _pooled_readout(v) -> str | None:
    """Reason to refuse a max window fused behind an int8 readout, None when `v` is not one."""
    op = _owner(v)
    if op is None or ir.op_name(op) != "linalg.generic":
        return None
    ins, _ = dps(op)
    e = body_expr(op)
    out = ("arg", len(ins), "i8")
    if "reduction" not in (iterators(op) or []) or e is None or e[0] != "arith.maxsi" or out not in e[2:]:
        return None
    src = ins[0]
    while _owner(src) is not None and ir.op_name(src.owner) in ("tensor.pad", "tensor.expand_shape", "tensor.collapse_shape"):
        src = src.owner.operands[0]
    for t in ("i32", "i8"):
        try:
            r = _readout(_owner(src), tuple(range(len(ir.shape(src.type)))), t)
        except (NotThisForm, Decline):
            continue
        # The composition facts bind no window/stride bound of the pooled store, so no window is proven legal.
        why = ("pool_window exceeds or lacks derived register bounds; "
               "pool_stride exceeds or lacks derived register bounds")
        return ("reduction kind is outside the declared chain; " if _is_contraction(_owner(r.source)) else "") + why
    return None


def digits(c: int) -> list[int]:
    """Additive int8 weights: sum(d) == c, |d| <= 127."""
    sign, c, out = (1 if c > 0 else -1), abs(c), []
    while c:
        d = min(c, 127)
        out.append(sign * d)
        c -= d
    return out


def _power_of_two(g: float) -> bool:
    return g > 0 and math.frexp(g)[0] == 0.5


# ---- program construction --------------------------------------------------------------------------
class Builder:
    def __init__(self, func, text):
        self.p, self.func = Program("linalg", source_text=text), func
        self.names, self.units, self.made, self.pre = {}, [], {}, []
        self.results = {}
        for a in func.body.block.args:
            self.names[a] = ir.arg_name(a)
            self.p.add(self.names[a], ir.shape(a.type), ir.dtype(a.type), "input")
        for i, v in enumerate(ir.returned(func)):
            self.results[v] = n = self.fresh(v.name_hint or f"Y{i}")
            self.p.add(n, ir.shape(v.type), ir.dtype(v.type), "output")
            self.p.outputs.append(n)

    def fresh(self, n):
        while n in self.p.tensors:
            n += "_"
        return n

    def scratch(self, shape, dtype) -> str:
        n = self.p.fresh("scratch")
        self.p.add(n, shape, dtype, "scratch")
        return n

    def literal(self, x, dtype, role) -> str:
        n = self.p.fresh("literal")
        self.p.add(n, x.shape, dtype, role, x.astype("<i4" if dtype == "i32" else np.int8).tobytes())
        return n

    def role(self, name, role):
        t = self.p.tensors[name]
        if t.role == "input":
            t.role = role

    def step(self, level, op):
        """An operation which prepares an operand of a unit at `level` + 1."""
        self.pre.append((level, op))

    def operand(self, v):
        """(tensor name, level) of an int8 operand: an argument or the result of an earlier unit."""
        if v in self.names and v not in self.made:
            return self.names[v], 0
        need(_owner(v) is not None)
        u = self.value(v)
        return self.names[v], u.level

    def arranged(self, v, axes, layout, groups, swap=None):
        """Name of int8 operand v stored as `groups` (batch, x, y); (name, level, swapped).

        A stored (batch, y, x) order is reported when `swap` allows it, else transposed on the mesh; any other
        order is permuted by DMA."""
        shape, batch = ir.shape(v.type), groups[0]
        x, y = groups[1], groups[2]
        size = lambda g: prod(layout.extent(d) for d in g)
        want = (size(batch), size(x), size(y))
        need({d for d in axes if d is not None and layout.extent(d) > 1} == {d for g in groups for d in g if layout.extent(d) > 1})
        lit = tensor_literal(v)
        if lit is not None:
            keep = [i for i, a in enumerate(axes) if a is not None]
            arr = np.array(lit, np.int64).reshape([shape[i] for i in keep])
            have = [axes[i] for i in keep]
            arr = arr.transpose([have.index(d) for g in groups for d in g if d in have]).reshape(want)
            return self.literal(arr, "i8", "weight"), 0, False
        name, level = self.operand(v)
        if layout.order(axes, batch, x, y):
            return name, level, False
        if layout.order(axes, batch, y, x):
            if swap:
                return name, level, True
            out = self.scratch(want, "i8")
            self.step(level, Op("transpose_i8", {"src": name, "dst": out}, {"shape": (want[0], want[2], want[1])}, (), []))
            return out, level, False
        order = [d for g in groups for d in g if d in axes]
        perm = [i for i, a in enumerate(axes) if a is None] + [axes.index(d) for d in order]
        out = self.scratch([shape[i] for i in perm], "i8")
        self.step(level, Op("movement", {"src": name, "dst": out}, {"form": "permute", "perm": perm, "output_dtype": "i8"}, (), []))
        return out, level, False

    # ---- one value -----------------------------------------------------------------------------
    def value(self, v) -> Unit:
        """The unit which produces v (int8 readout or int32 accumulator), created or extended by an exit.

        The accumulator is laid out as the result is stored.  When the mesh or the per-column multipliers cannot
        follow that order, it keeps its own order and the finished int8 result is transposed or permuted."""
        if v in self.made:
            return self.made[v]
        why = _pooled_readout(v)
        if why:
            raise Decline(why, "linalg.generic")
        shape, t = ir.shape(v.type), ir.dtype(v.type)
        need(t in ("i8", "i32") and _owner(v) is not None)
        axes = tuple(range(len(shape)))
        if t == "i32":
            return self.made_by(v, None, shape, v, axes)
        saved = dict(self.p.tensors), list(self.pre), list(self.units), dict(self.names), dict(self.made), \
            [len(u.exits) for u in self.units]
        readout = _readout(_owner(v), axes, "i32")
        order = [a for a in readout.axes if a is not None]
        try:
            return self.made_by(v, readout, shape, readout.source, readout.axes)
        except NotThisForm:
            if order == sorted(order) or len(order) != len(shape) or None in readout.axes:
                raise
        self.p.tensors, self.pre, self.units, self.names, self.made, counts = saved
        for u, c in zip(self.units, counts):
            del u.exits[c:]
        new = {d: i for i, d in enumerate(order)}
        rename = lambda ax: tuple(None if a is None else new[a] for a in ax)
        readout.axes, readout.literals = axes, [(i, x, rename(ax)) for i, x, ax in readout.literals]
        if readout.live is not None:
            readout.live = (readout.live[0], rename(readout.live[1]))
        dst, inner = self.results.get(v), tuple(shape[d] for d in order)
        self.made_by(v, readout, inner, readout.source, axes, dst="")
        name = dst or self.scratch(shape, "i8")
        level = self.made[v].level
        self.step(level, self.reorder(self.names[v], inner, name, [new[d] for d in range(len(shape))]))
        self.names[v], self.made[v] = name, Unit(0, 0, 0, level=level + 1)
        return self.made[v]

    @staticmethod
    def reorder(src, shape, dst, perm) -> Op:
        """dst[i] = src with dimension j of dst read from dimension perm[j] of src (int8)."""
        cut = next((c for c in range(1, len(perm)) if perm == [*range(c, len(perm)), *range(c)]), None)
        nb = 1
        if cut is None and perm[:-2] == [*range(len(perm) - 2)]:
            nb, cut = prod(shape[:-2]), len(perm) - 1
        if cut is not None:
            rows = prod(shape[:cut]) // nb
            return Op("transpose_i8", {"src": src, "dst": dst}, {"shape": (nb, rows, prod(shape) // (nb * rows))}, (), [])
        return Op("movement", {"src": src, "dst": dst}, {"form": "permute", "perm": perm, "output_dtype": "i8"}, (), [])

    def made_by(self, v, readout, shape, src, axes, dst=None) -> Unit:
        t = "i8" if readout is not None else "i32"
        terms = []
        while True:
            op = _owner(src)
            if op is None and readout is not None and ir.dtype(src.type) == "i32":
                u, layout, lo, hi = self.loaded(src, axes, shape, terms)
                break
            need(op is not None)
            if _is_contraction(op):
                u, layout, lo, hi = self.contraction(op, axes, shape, terms)
                break
            try:
                src, axes, more = _stage(op, axes)
                terms += more
                continue
            except NotThisForm:
                need(not terms)
            u, layout = self.sum(op, axes, shape, readout)
            break
        dst = self.results.get(v, "") if dst is None else dst
        exit_ = Exit(dst, t)
        low, high = -128, 127
        if u.producer == "operand_sum":
            exit_.gains, exit_.relu, low, high = u.screened
        elif readout is not None and readout.live is not None:
            g, gx = readout.live
            low, high = readout.bounds
            exit_.live = self.names[g]
            exit_.live_columns = prod(ir.shape(g.type)) > 1
            need(not exit_.live_columns or layout.order(gx, layout.q))
        elif readout is not None:
            self.admit(u, readout, layout, shape)
            exit_.gains, exit_.relu, shift, low, high = _prove(readout, layout, lo, hi)
            if exit_.relu and min(exit_.gains) < 0:
                raise Decline("activation before scale requires a nonnegative multiplier", "linalg.generic")
            if shift.any():
                self.shifted(u, shift)
            if u.literal_w is not None:
                self.dataflow(u, exit_.gains, plain=not terms and not shift.any())
        if low == 0 and not exit_.relu and (exit_.live or min(exit_.gains) >= 0):
            exit_.relu, low = True, -128             # saturation and rounding fix 0
        self.finish(v, u, exit_, low, high, shape)
        return self.made[v]

    def finish(self, v, u, e, low, high, shape):
        """Give v its storage; bounds the store cannot apply are exact int8 affine maps after it."""
        bounds = [("max", low)] * (low > -128) + [("min", high)] * (high < 127)
        dst = e.dst
        cur = dst if dst and not bounds else self.scratch(shape, e.dtype)
        e.dst, level = cur, u.level
        same = next((x for x in self.units if x is not u and self.key(x) == self.key(u)), None)
        if same is not None:                         # one accumulator, several exits
            u = same
        elif u not in self.units:
            self.units.append(u)
        u.exits.append(e)
        for i, (kind, c) in enumerate(bounds):
            t, r = cur, self.scratch(shape, "i8")
            cur = dst if dst and i + 1 == len(bounds) else self.scratch(shape, "i8")
            # max(t, c) = c + relu(t - c) for c >= 0 and t + relu(c - t) below; min mirrors it.  relu(...) <= 127.
            up = 1 if c >= 0 else -1
            self.affine(level, r, [t], [up], -up * c, "relu")
            if kind == "max":
                self.affine(level + 1, cur, [r] if up > 0 else [t, r], [1] if up > 0 else [1, 1], c if up > 0 else 0)
            else:
                self.affine(level + 1, cur, [t, r] if up > 0 else [r], [1, -1] if up > 0 else [-1], 0 if up > 0 else c)
            level += 2
        self.names[v] = cur
        self.made[v] = u if not bounds else Unit(u.b, u.m, u.n, level=level)

    def affine(self, level, dst, xs, weights, constant, activation="none"):
        self.step(level, Op("affine_map", {**dict(zip("xy", xs)), "dst": dst},
                            {"weights": weights, "constant": constant, "activation": activation, "readout_scale": 1.0,
                             "output_dtype": "i8"}, (), []))

    @staticmethod
    def key(u):
        return (u.producer, u.a, u.w, u.w_swapped, u.b, u.m, u.n, u.k, str(u.load_scales), str(u.seeds), str(u.extension),
                u.dataflow)

    # ---- producers -----------------------------------------------------------------------------
    def loaded(self, v, axes, shape, terms):
        """An int32 argument read out through the accumulator: the unscaled full-width load is the only producer."""
        need(not any(t[0] == "extension" and t[3] for t in terms) and len(shape) >= 1)
        dims = list(range(len(shape)))
        layout = Layout(shape, [], dims[:-1], dims[-1:])
        u = Unit(1, layout.m, layout.n, producer="load", level=1)
        lo, hi = self.accumulate(u, layout, [("seed", v, axes, 1), *terms], 0, 0)
        return u, layout, lo, hi

    def contraction(self, op, axes, shape, terms):
        """(unit, layout, least and greatest reachable accumulator)."""
        need(all(d in axes or shape[d] == 1 for d in range(len(shape))))
        full = tuple(axes) + tuple(d for d in range(len(shape)) if d not in axes)
        need(None not in axes and full == tuple(axes))
        layout, (a, ax), (w, wx), red, (init, ix) = _contraction(op, axes, shape)
        ks = [r for r in ax if r in red] + [r for r in red if r not in ax]
        need([r for r in wx if r in red and r[1] > 1] == [r for r in ks if r[1] > 1])
        k = prod(r[1] for r in ks)
        need(k >= 1 and layout.b * layout.m * layout.n >= 1)
        lit = tensor_literal(init)
        if lit is None or any(lit):
            need(lit is not None or isinstance(init, BlockArgument))
            terms = terms + [("seed", init, ix, 1)]
        repeat = [all(d not in x or shape[d] == 1 for d in layout.batch) for x in (ax, wx)]
        an, al, _ = self.arranged(a, ax, layout, ([] if repeat[0] else layout.batch, layout.p, ks))
        wn, wl, ws = self.arranged(w, wx, layout, ([] if repeat[1] else layout.batch, ks, layout.q), swap=True)
        self.role(wn, "weight")
        u = Unit(layout.b, layout.m, layout.n, k, a=an, w=wn, w_swapped=ws, level=1 + max(al, wl),
                 repeat_a=repeat[0], repeat_w=repeat[1])
        t = self.p.tensors[wn]
        if t.data is not None:
            if layout.b == 1 or repeat[1]:
                u.literal_w = np.frombuffer(t.data, np.int8).reshape(k, layout.n).astype(np.int64)
        lo, hi = -k * 16256, k * 16384
        if u.literal_w is not None:
            lo, hi = self.intervals(u)
        for term in terms:
            if term[0] == "extension" and term[3]:
                rn, rl, _ = self.arranged(term[1], term[2], layout, (layout.batch, layout.p, layout.q))
                c = term[3]
                u.extension.append((rn, c))
                u.level = max(u.level, 1 + rl)
                lo, hi = lo + min(-128 * c, 127 * c), hi + max(-128 * c, 127 * c)
        if k + layout.n * sum(-(-abs(c) // 127) for _, c in u.extension) > MAX_K:
            raise Decline("K-extension exceeds the derived accumulator bound", "linalg.generic")
        return (u, layout, *self.accumulate(u, layout, terms, lo, hi))

    def accumulate(self, u, layout, terms, lo, hi):
        """Attach constants and int32 seeds to the unit; the reachable accumulator interval around [lo, hi]."""
        const = np.zeros((1, 1, 1), np.int64)
        for term in terms:
            if term[0] == "constant":
                const = const + term[1]
            elif term[0] == "seed":
                lit = tensor_literal(term[1])
                if lit is None:
                    self.live_seed(u, layout, term[1], term[2])
                    lo, hi = I32
                    continue
                dims = [*layout.batch, *layout.p, *layout.q]
                x = layout.spread(np.array(lit, np.int64).reshape(ir.shape(term[1].type)), term[2], dims)
                x = self.grouped(x, layout) * term[3]
                need(max(const.size, x.size, np.broadcast(const, x).size) <= MAX_LITERAL)
                const = const + x
        if const.any():
            lo, hi = lo + int(const.min()), hi + int(const.max())
            self.literal_seed(u, const)
        return I32 if lo < I32[0] or hi > I32[1] else (lo, hi)

    @staticmethod
    def grouped(x, layout):
        """[*batch, *rows, *cols] with unit extents where constant -> the same over [b, m, n]."""
        nb, np_ = len(layout.batch), len(layout.p)
        out = []
        for lo, hi, dims in ((0, nb, layout.batch), (nb, nb + np_, layout.p), (nb + np_, x.ndim, layout.q)):
            part = x.shape[lo:hi]
            full = tuple(layout.shape[d] for d in dims)
            out.append(part if prod(part) == 1 else full)
        x = np.broadcast_to(x, [d for g in out for d in g])
        return x.reshape([prod(g) for g in out])

    def literal_seed(self, u, x):
        """x: int64 [1 or b, 1 or m, 1 or n], wrapped to the accumulator's type."""
        x = (x + (1 << 31)) % (1 << 32) - (1 << 31)
        need(x.shape[0] * x.shape[1] * u.n <= MAX_LITERAL)
        x = np.broadcast_to(x, (*x.shape[:2], u.n))
        name = self.literal(np.ascontiguousarray(x), "i32", "bias")
        row = u.n * 4 if x.shape[1] > 1 else 0
        u.seeds.append(Seed(name, row, u.n * 4 * x.shape[1] if x.shape[0] > 1 else 0))

    def shifted(self, u, shift):
        u.seeds, old = [], u.seeds
        self.literal_seed(u, shift.reshape(1, 1, -1))
        u.seeds = old + u.seeds

    def live_seed(self, u, layout, v, axes):
        name = self.names.get(v)
        need(name is not None)
        self.role(name, "bias")
        big = [d for d in axes if d is not None and layout.shape[d] > 1]
        has = {g: [d for d in dims if d in big] for g, dims in (("b", layout.batch), ("p", layout.p), ("q", layout.q))}
        part = {g: [d for d in dims if layout.shape[d] > 1] for g, dims in (("b", layout.batch), ("p", layout.p), ("q", layout.q))}
        if not all(not has[g] or has[g] == part[g] for g in has) or big != has["b"] + has["p"] + has["q"]:
            # Any other storage or broadcast: written out once as a full seed.
            steps, at = {}, 4
            for d, a in reversed(list(zip(ir.shape(v.type), axes))):
                if a is not None and d > 1:
                    steps[a] = at
                at *= d
            sizes = [layout.shape[d] for d in range(len(layout.shape))]
            out = self.scratch(sizes, "i32")
            self.step(0, Op("expand_i32", {"src": name, "dst": out},
                            {"sizes": sizes, "strides": [steps.get(d, 0) for d in range(len(sizes))]}, (), []))
            u.seeds.append(Seed(out, layout.n * 4, layout.n * 4 * layout.m))
            return
        rows = layout.m if has["p"] else 1
        if not has["q"] and layout.n > 1:            # one word per row: replicated into a column-full tensor
            count = rows * (layout.b if has["b"] else 1)
            out = self.scratch((count, layout.n), "i32")
            self.step(0, Op("spread_i32", {"src": name, "dst": out}, {"shape": (count, layout.n)}, (), []))
            name = out
        u.seeds.append(Seed(name, layout.n * 4 if rows > 1 else 0, layout.n * 4 * rows if has["b"] else 0))

    @staticmethod
    def intervals(u):
        """Smallest and largest prefix sum over every column, all int8 A and the literal W."""
        pos, neg = np.maximum(u.literal_w, 0), np.minimum(u.literal_w, 0)
        # Each product's interval contains 0, so the full-length sums bound every prefix.
        return int((-128 * pos + 127 * neg).sum(0).min()), int((127 * pos - 128 * neg).sum(0).max())

    def admit(self, u, r, layout, shape):
        """Declared refusal: a power-of-two multiplier states the exact rational readout, so the plain
        accumulator must convert to f32 exactly."""
        if u.seeds or u.extension:
            return
        values = _columns(r.literals, layout)
        try:
            slope = Monotone(r.expr, r.arg, values, -1, 1).slope
        except ValueError:
            return
        lo, hi = self.intervals(u) if u.literal_w is not None else (-(u.k << 14), u.k << 14)
        if all(_power_of_two(float(g)) for g in slope.reshape(-1)) and max(-lo, hi) > F32_EXACT:
            why = ["exact rational readout lacks an f32 equality proof"]
            if u.literal_w is None:
                why.append("OS requires literal weights and derived signed widths")
            raise Decline("; ".join(why), "linalg.generic")

    def dataflow(self, u, gains, plain):
        """Literal weights spanning several mesh passes accumulate output-stationary: one retained sum per
        element over the whole K, exact iff the signed 20-bit interval holds.  A window mean (unit weights,
        gain 1/K) is the accumulator's ones-contraction instead."""
        if not plain or u.extension or u.seeds or u.k <= DIM or not all(_power_of_two(g) for g in gains):
            return
        if (u.literal_w == 1).all() and set(gains) == {f32(1.0 / u.k)}:
            return
        lo, hi = self.intervals(u)
        if lo < MESH_MIN or hi > MESH_MAX:
            raise Decline("OS constant-weight partial sum exceeds the mesh bound", "linalg.generic")
        u.dataflow = "OS"

    def sum(self, op, axes, shape, readout):
        need(None not in axes and len(axes) == len(shape))
        values, scales = _operand_sum(op, axes)
        need(readout is None or readout.live is None)
        layout = Layout(shape, [], list(range(len(shape) - 1)), list(range(max(len(shape) - 1, 0), len(shape))))
        pairs, kind, sources = [[s] * layout.n for s in scales], "single", []
        for i, (v, ax) in enumerate(values):
            pre = None
            if _owner(v) is not None and tensor_literal(v) is None:
                try:
                    pre = _readout(_owner(v), ax, "i8")
                except NotThisForm:
                    pre = None
            if pre is not None:                      # one int8 operand scaled, rounded and saturated on its own
                need(scales == (1.0, 1.0) and pre.live is None)
                g, relu, shift, low, high = _prove(pre, layout, -128, 127)
                if relu or shift.any() or (low, high) != (-128, 127):
                    raise Decline("an operand multiplier must be a plain scaled int8 load", "linalg.generic")
                pairs[i], kind, v, ax = g, "per_operand", pre.source, pre.axes
            sources.append((v, ax))
        pairs = list(zip(*pairs))
        loads, *screened = _screen_sum(kind, pairs, readout, layout)
        names = [self.arranged(v, ax, layout, ([], layout.p, layout.q)) for v, ax in sources]
        u = Unit(1, layout.m, layout.n, producer="operand_sum", a=names[0][0], w=names[1][0], load_scales=loads,
                 level=1 + max(names[0][1], names[1][1]))
        u.screened = screened
        return u, layout

    # ---- whole program -------------------------------------------------------------------------
    def build(self):
        for v in self.results:
            self.value(v)
        steps = [(l, 0, i, op) for i, (l, op) in enumerate(self.pre)]
        groups = {}
        for u in self.units:                         # contractions of one level sharing A load it once
            solo = u.producer != "contraction" or u.dataflow == "OS"
            groups.setdefault((u.level, u.a, u.repeat_a, u.b, u.m, u.k, id(u) if solo else 0), []).append(u)
        for i, us in enumerate(groups.values()):
            for u in us:
                if u.w_swapped and not mesh_engine(us):
                    nb = 1 if u.repeat_w else u.b
                    out = self.scratch((nb, u.k, u.n), "i8")
                    steps.append((us[0].level - 1, 1, len(steps),
                                  Op("transpose_i8", {"src": u.w, "dst": out}, {"shape": (nb, u.n, u.k)}, (), [])))
                    u.w, u.w_swapped = out, False
            steps.append((us[0].level - 1, 2, i, Op("composition", {"dst": us[0].exits[0].dst}, {"units": us}, (), [])))
        steps.sort(key=lambda s: s[:3])
        self.p.ops = [s[3] for s in steps]
        return self.spell()

    def spell(self):
        """MATMUL + COMMIT when it states every unit exactly, else the explicit whole-program boundary."""
        p, used = self.p, set()
        for u in self.units:
            used |= {u.a, u.w, *(s.name for s in u.seeds), *(e.live for e in u.exits)}
        exact = all(op.kind == "composition" for op in p.ops) and len({u.level for u in self.units}) == 1 and all(
            _abi_exact(p, u) for u in self.units) and all(n in used for n, t in p.tensors.items() if t.role != "output")
        # The pointer ABI orders results by the commits which publish them.
        if not exact or [e.dst for op in p.ops for u in op.attrs["units"] for e in u.exits] != p.outputs:
            return bind_single_task(p, self.func)
        i = 0
        for op in p.ops:
            for u in op.attrs["units"]:
                op.persist += _commands(u, i)
                i += 1
        return p


def mesh_engine(units) -> bool:
    """One contraction which the shared mesh engine states completely."""
    u = units[0]
    return (len(units) == 1 and u.producer == "contraction" and u.dataflow == "WS" and not u.extension
            and u.literal_w is None and len(u.seeds) <= 1)


def _abi_exact(p, u: Unit) -> bool:
    """No literal operand, full seed, extension, batch, transposed storage or run-time scale."""
    bias = not u.seeds or (len(u.seeds) == 1 and u.seeds[0].row == 0 and p.tensors[u.seeds[0].name].role == "bias"
                           and p.tensors[u.seeds[0].name].shape == (u.n,) and p.tensors[u.seeds[0].name].data is None)
    return (u.producer == "contraction" and u.literal_w is None and bias and not u.extension and u.b == 1
            and not u.w_swapped and u.dataflow == "WS" and all(e.live is None for e in u.exits)
            and p.tensors[u.a].shape == (u.m, u.k) and p.tensors[u.w].shape == (u.k, u.n)
            and all(p.tensors[e.dst].shape == (u.m, u.n) for e in u.exits))


def _commands(u: Unit, i: int) -> list:
    out = [{"opcode": "MATMUL", "operands": {"lhs": u.a, "rhs": u.w, "dst": f"acc{i}"}, "attributes": {}}]
    for e in u.exits:
        at, operands = {"epilogue": [], "output_dtype": e.dtype}, {"src": f"acc{i}", "dst": e.dst}
        if u.seeds:
            at["epilogue"].append("bias_add")
            at["bias"] = operands["bias"] = u.seeds[0].name
        if e.dtype == "i8":
            at["epilogue"] += (["relu"] if e.relu else []) + ["acc_scale"]
            if len(set(e.gains)) == 1:
                at["acc_scale"] = e.gains[0]
            else:
                at["acc_scale_by_column"] = list(e.gains)
        out.append({"opcode": "COMMIT", "operands": operands, "attributes": at})
    return out


def match(func, text: str):
    results = ir.returned(func)
    if not results or len(set(results)) != len(results) or any(isinstance(v, BlockArgument) for v in results):
        return None
    try:
        return Builder(func, text).build()
    except NotThisForm:
        return None
