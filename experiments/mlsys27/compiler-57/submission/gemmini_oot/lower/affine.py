"""Elementwise integer maps: affine_map, residual_add, bias_add.

One engine, `linear`, evaluates  sum(weight * tensor) + constant  in the 32-bit accumulator and reads it out:
unit weights are (accumulating) loads, every other weight is a literal diagonal on the mesh, a constant is one
literal int32 row replayed with stride zero.  The callers choose integer weights and a readout scale and prove
the device readout equal to the source definition on every reachable accumulator value.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..devir import ACC_ROWS, DIM, GARBAGE, acc, aff, sp, tiles
from ..program import Decline, prod
from ..registry import lowers
from ..scaled_sum import Double, Single, byte_digits, solve
from ..spelling import LinearSpelling

LANES = 64                    # widest legal load row
DIAG = 8192                   # scratchpad row of the literal diagonals
MAX_PASSES = 64               # mesh passes admitted for one element


# ---- linear engine ------------------------------------------------------------------------------
@dataclass
class Term:
    buf: object
    weight: int
    dtype: str = "i8"
    broadcast: bool = False   # holds only the innermost `inner` elements, replayed over the leading ones


@dataclass(frozen=True)
class Tiles:
    """`count` tiles of rows x cols; tile i starts at element off + i * step (own storage of each operand)."""
    count: int
    rows: int
    cols: int
    off: int = 0
    step: int = 0

    @property
    def local(self) -> int:
        return (self.cols + DIM - 1) // DIM * DIM


def digits(w: int) -> list[int]:
    """Signed byte weights whose sum is w."""
    out = []
    while w:
        d = max(-128, min(127, w))
        out.append(d)
        w -= d
    return out


def _loads(w: int, narrow: int, wide: int) -> int:
    """Load commands of one tile of w columns: an int8 row is one transfer, an int32 row one per block."""
    return narrow + wide * -(-w // DIM)


def _flat(n: int, narrow: int, wide: int, period=1):
    """Best row width for n contiguous elements, a multiple of `period`: (width, tiles)."""
    best = None
    for w in range(period, LANES + 1, period):
        r, t = divmod(n, w)
        if not r:
            continue
        g = [Tiles(c, m, w, i * w, DIM * w) for i, c, m in tiles(r, DIM)] + ([Tiles(1, 1, t, r * w)] if t else [])
        cost = sum(x.count * (_loads(x.cols, narrow, wide) + (x.cols + DIM - 1) // DIM) for x in g)
        key = (cost, w % DIM != 0, -w)
        if best is None or key < best[0]:
            best = (key, w, g)
    return best[1], best[2]


def linear(cx, dst, dst_dtype, outer: int, inner: int, terms, constant=0, act=0, scale=1.0, pitch=None):
    """dst[o, i] = readout(sum(w * term[o or broadcast, i]) + constant).

    A tuple `constant` repeats along i (its length divides 64 and inner).  `pitch` is the distance in elements
    between consecutive o in dst and in every full operand (default: contiguous)."""
    k = cx.k
    if pitch in (None, inner) and not any(t.broadcast for t in terms):
        outer, inner = 1, outer * inner
    pitch = inner if pitch is None or outer == 1 else pitch
    if outer == 1:
        terms = [Term(t.buf, t.weight, t.dtype) for t in terms]
    terms = [t for t in terms if t.weight]
    unit = [t for t in terms if t.weight == 1]
    mesh = [t for t in terms if t.weight != 1]
    if any(t.dtype != "i8" for t in mesh):
        raise Decline("a non-unit weight on a wide operand has no exact mesh route")
    constant = tuple((c + 2 ** 31) % 2 ** 32 - 2 ** 31 for c in (constant if isinstance(constant, tuple) else (constant,)))
    period = len(constant)
    constant = constant if any(constant) else ()
    wide = sum(t.dtype == "i32" for t in terms) + bool(constant or not terms)
    narrow = sum(t.dtype != "i32" for t in terms)
    out_es = 4 if dst_dtype == "i32" else 1

    # Diagonals, one per distinct digit, resident for the whole operation.
    diag: dict[int, int] = {}
    for t in mesh:
        for d in digits(t.weight):
            diag.setdefault(d, DIAG + DIM * len(diag))
    for d, row in diag.items():
        m = bytearray(DIM * DIM)
        for i in range(DIM):
            m[i * DIM + i] = d & 0xFF
        k.config_ld(DIM, id=2)
        k.mvin(k.const(bytes(m), "diag").at(0), sp(row), DIM, DIM, id=2)

    width, flat = _flat(inner, narrow, wide, period)
    grid_cost = None
    if outer > 1:
        a = sum(c * n * (_loads(w, narrow, wide) + (w + DIM - 1) // DIM) for _, c, w in tiles(inner, LANES) for _, n, _ in tiles(outer, DIM))
        b = outer * sum(x.count * (_loads(x.cols, narrow, wide) + (x.cols + DIM - 1) // DIM) for x in flat)
        grid_cost = a if a <= b else None
    if grid_cost is not None:       # rows follow the leading extent, columns the broadcast vector
        for c0, nc, w in tiles(inner, LANES):
            with k.loop(nc) as c:
                _emit(k, dst, out_es, [Tiles(n, m, w, i * pitch, DIM * pitch) for i, n, m in tiles(outer, DIM)],
                      pitch, c * LANES + c0, c * LANES + c0, True, unit, mesh, diag, constant, act, scale)
    else:                           # rows are chunks of the innermost elements
        with k.loop(outer) as o:
            _emit(k, dst, out_es, flat, width, o * pitch, aff(0), False, unit, mesh, diag, constant, act, scale)


def _emit(k, dst, out_es, groups, pitch, base, bbase, grid, unit, mesh, diag, constant, act, scale):
    es = lambda t: 4 if t.dtype == "i32" else 1
    seed = k.const(struct.pack(f"<{len(constant)}i", *constant) * (LANES // len(constant)), "seed").at(0) if constant else 0   # address 0 loads zeros
    steps = ([("seed", None)] if constant or not (unit or mesh) else []) + [("unit", t) for t in unit] + [("mesh", t) for t in mesh]
    hoist = len(steps) <= 3

    def stride(t):
        return 0 if grid and t.broadcast else pitch * es(t)

    def config(i, kind, t):
        lane = i if hoist else 0
        if kind == "seed":
            k.config_ld(0, id=lane)
        else:
            k.config_ld(stride(t), shrink=kind == "unit" and t.dtype == "i8", id=lane)
        return lane
    if hoist:
        for i, (kind, t) in enumerate(steps):
            config(i, kind, t)
    k.config_st(pitch * out_es, act=act, scale=scale)

    def batch(placed):
        """placed: [(Tiles, element offset, first local row)], all resident at once."""
        started = False
        for i, (kind, t) in enumerate(steps):
            lane = i if hoist else config(i, kind, t)
            if kind != "mesh" and started:
                k.fence()                    # an accumulating load is not ordered after a load of the same rows
            sprow = 0 if kind != "mesh" else ACC_ROWS * (1 + sum(1 for a, _ in steps[:i] if a == "mesh"))
            for g, off, row in placed:
                with k.loop(g.count) as c:
                    at = c * g.step + off
                    if kind == "seed":
                        k.mvin(seed, acc(c * g.local + row), g.cols, g.rows, id=lane)
                        continue
                    if t.broadcast:
                        src = t.buf.at((bbase if grid else at) * es(t))
                    else:
                        src = t.buf.at((base + at) * es(t))
                    if kind == "unit":
                        k.mvin(src, acc(c * g.local + row, accumulate=started), g.cols, g.rows, id=lane)
                        continue
                    k.mvin(src, sp(c * g.local + row + sprow), g.cols, g.rows, id=lane)
                    for n, d in enumerate(digits(t.weight)):
                        for b, nb, w in tiles(g.cols, DIM):
                            with k.loop(nb) as bi:
                                r = bi * DIM + c * g.local + (row + b)
                                k.preload(sp(diag[d]), acc(r, accumulate=started or n > 0), w, w, w, g.rows)
                                k.compute(sp(r + sprow), w, g.rows, GARBAGE, w, g.rows)
            started = True
        for g, off, row in placed:
            with k.loop(g.count) as c:
                for b, nb, w in tiles(g.cols, DIM):
                    with k.loop(nb) as bi:
                        k.mvout(dst.at((base + c * g.step + off + bi * DIM + b) * out_es),
                                acc(bi * DIM + c * g.local + (row + b), full=out_es == 4), w, g.rows)

    rest = []
    for g in groups:
        cap = ACC_ROWS // g.local
        whole = g.count // cap
        if whole:
            with k.loop(whole) as n:
                batch([(Tiles(cap, g.rows, g.cols, 0, g.step), n * (cap * g.step) + g.off, 0)])
        if g.count % cap:
            rest.append(Tiles(g.count % cap, g.rows, g.cols, g.off + whole * cap * g.step, g.step))
    placed, row = [], 0
    for g in rest:
        if row + g.count * g.local > ACC_ROWS:
            batch(placed)
            placed, row = [], 0
        placed.append((g, aff(g.off), row))
        row += g.count * g.local
    if placed:
        batch(placed)


# ---- wide weights and proven readouts -----------------------------------------------------------
@dataclass(frozen=True)
class Shifted:
    """An int32 temporary read `delta` bytes away from its elements."""
    buf: object
    delta: int

    def at(self, off=0):
        return self.buf.at(aff(off) + self.delta)


PAD = 64
LIFT = 1 << 23                # partial sums are stored as nonnegative 24-bit values


def _wide(cx, dst, outer, inner, terms, constant, relu, scale, dtype="i8"):
    """One readout of sum(w * term) + constant with int32 weights.

    Horner's rule over balanced byte digits: a partial sum below 2^24 is stored at full width and loaded again
    from one byte before each element, which multiplies it by 256 (the byte in front is the zero top byte of the
    previous element).  scaled_sum bounds |sum(w * term)|, hence every partial sum, below 2^23."""
    k = cx.k
    if all(len(digits(t.weight)) <= 4 for t in terms):
        return linear(cx, dst, dtype, outer, inner, terms, constant, relu, scale)
    ds = [byte_digits(t.weight) for t in terms]
    top = max(map(len, ds)) - 1
    level = lambda j: [Term(t.buf, d[j], t.dtype, t.broadcast) for t, d in zip(terms, ds) if j < len(d) and d[j]]
    bufs = [k.temp(PAD + 4 * outer * inner, "partial") for _ in range(min(top, 2))]
    k.config_ld(0)
    k.config_st(0)
    k.mvin(0, acc(0), 1, 1)                      # the zero in front of the first element
    for b in bufs:
        k.mvout(b.at(PAD - 4), acc(0, full=True), 1, 1)
    k.fence()
    carry, back = [], 0
    for j in range(top, -1, -1):
        if j == 0:
            return linear(cx, dst, dtype, outer, inner, carry + level(0), constant - back, relu, scale)
        b = bufs[j % len(bufs)]
        k.fence()
        linear(cx, Shifted(b, PAD), "i32", outer, inner, carry + level(j), LIFT - back)
        k.fence()
        carry, back = [Term(Shifted(b, PAD - 1), 1, "i32")], LIFT << 8


def _round_by_sign(cx, dst, outer, inner, terms, constant, log_d):
    """dst = rne(e / D) for the exact int32 e = sum(w * term) + constant, |e / D| small: see scaled_sum."""
    k, n = cx.k, outer * inner
    e, h, half, sign = k.temp(4 * n, "exact"), k.temp(n, "half"), k.temp(PAD + 4 * n, "partial"), k.temp(n, "sign")
    _wide(cx, e, outer, inner, terms, constant, 0, 1.0, "i32")
    k.fence()
    linear(cx, h, "i8", outer, inner, [Term(e, 1, "i32")], 0, 0, 2.0 ** (1 - log_d))
    k.fence()
    k.config_ld(0)
    k.config_st(0)
    k.mvin(0, acc(0), 1, 1)
    k.mvout(half.at(PAD - 4), acc(0, full=True), 1, 1)
    k.fence()
    # -h * D/2 = (128 - h * 2^(log_d - 25)) * 2^24 - 2^31: one byte per element, moved up by three.
    linear(cx, Shifted(half, PAD), "i32", outer, inner, [Term(h, -(1 << (log_d - 25)))], 128)
    k.fence()
    linear(cx, sign, "i8", outer, inner, [Term(e, 1, "i32"), Term(Shifted(half, PAD - 3), 1, "i32")], -(1 << 31))
    k.fence()
    linear(cx, dst, "i8", outer, inner, [Term(h, 512), Term(sign, 1)], 0, 0, 2.0 ** -10)


def _scaled(cx, op, dst, outer, inner, terms, gains, c, zero_point, lo, hi):
    """dst = clamp(rne(sum(gain * term) + c) + zero_point, lo, hi) by a plan proven on every operand code."""
    used = [(t, g) for t, g in zip(terms, gains) if g]
    if not used:
        return linear(cx, dst, "i8", outer, inner, [], max(lo, min(hi, round(c) + zero_point)))
    ts, gs = [t for t, _ in used], tuple(g for _, g in used)
    # A saturation bound of the store path is moved onto a clamp bound by an offset, removed by the next step.
    steps = [] if hi == 127 and lo in (-128, 0) else [hi - lo - 255, 128 + lo] if lo > -128 else [hi - 127]
    first = zero_point + 127 - hi if steps else zero_point
    plan = solve(gs, c, first, -128 if steps else lo, 127)
    if plan is None:
        raise Decline("no readout, single or split, is proven equal to this scaled sum on every operand code", op)
    k, n = cx.k, outer * inner
    at = lambda last: dst if last else k.temp(n, "step")
    out = at(not steps)
    if isinstance(plan, Single):
        _wide(cx, out, outer, inner, [Term(t.buf, w, t.dtype, t.broadcast) for t, w in zip(ts, plan.weights)],
              plan.constant, int(plan.relu), plan.scale)
    else:
        xs, r = list(ts), k.temp(n, "rest")
        over = lambda ws: [Term(t.buf, w, t.dtype, t.broadcast) for t, w in zip(xs, ws)]
        for one in plan.coarse:
            q = k.temp(n, "coarse")
            _wide(cx, q, outer, inner, over(one.weights), one.constant, 0, one.scale)
            k.fence()
            xs.append(Term(q, 1))
        if plan.by_sign:
            _round_by_sign(cx, r, outer, inner, over(plan.weights), plan.constant, plan.log_d)
        else:
            _wide(cx, r, outer, inner, over(plan.weights), plan.constant, 0, 0.5 ** plan.log_d)
        k.fence()
        linear(cx, out, "i8", outer, inner, [Term(q.buf, 1 << p) for q, p in zip(xs[len(ts):], plan.shifts)] + [Term(r, 1)],
               plan.offset, int(not steps and lo == 0))
    for i, d in enumerate(steps):
        k.fence()
        prev, out = out, at(i == len(steps) - 1)
        linear(cx, out, "i8", outer, inner, [Term(prev, 1)], d)


def _ratio(a) -> Fraction:
    if "scale_numerator" in a or "scale_denominator" in a:
        den = int(a["scale_denominator"])
        if den <= 0:
            raise ValueError("scale_denominator must be positive")
        return Fraction(int(a["scale_numerator"]), den)
    return Fraction(float(a.get("readout_scale", 1.0)))


def _operands(cx, names):
    """(outer, inner, broadcast flags) under leading-dimension broadcasting."""
    shapes = [tuple(cx.tensor(n).shape) for n in names]
    full = max(shapes, key=lambda s: (prod(s), len(s)))
    flags = []
    for s in shapes:
        core = s
        while core and core[0] == 1 and prod(core) != prod(full):
            core = core[1:]
        if prod(s) == prod(full) and (s == full or len(s) <= len(full)):
            flags.append(False)
        elif core == full[len(full) - len(core):]:
            flags.append(True)
        else:
            raise Decline(f"operand shape {s} is not a leading-dimension broadcast of {full}")
    inner = min((prod(s) for s, f in zip(shapes, flags) if f), default=prod(full))
    if any(f and prod(s) != inner for s, f in zip(shapes, flags)):
        raise Decline("operands broadcast over different leading extents")
    return prod(full) // inner, inner, flags


@lowers("affine_map")
def _affine_map(cx, op):
    _emit_affine_map(cx, op)
    if op.persist is None:
        a, names = op.attrs, [op.operands[x] for x in ("x", "y") if x in op.operands]
        op.persist = LinearSpelling(cx.p, list(zip(map(int, a["weights"]), names)), int(a["constant"]),
                                    a["activation"] == "relu", op.dst, _ratio(a), int(a.get("zero_point", 0)),
                                    int(a.get("quant_min", -128)), int(a.get("quant_max", 127))).recs


def _emit_affine_map(cx, op):
    a, dst = op.attrs, op.dst
    names = [op.operands[x] for x in ("x", "y") if x in op.operands]
    weights = [int(w) for w in a["weights"]]
    if len(weights) != len(names):
        raise ValueError(f"affine_map has {len(names)} operands and {len(weights)} weights")
    constant, act = int(a["constant"]), a["activation"]
    if act not in ("none", "relu"):
        raise Decline(f"activation {act!r} is not defined for affine_map", "affine_map")
    outer, inner, flags = _operands(cx, names)
    if outer * inner != cx.tensor(dst).size:
        raise Decline("result shape differs from the operand shape", "affine_map")
    dts = [cx.tensor(n).dtype for n in names]
    if any(d not in ("i8", "i32") for d in dts):
        raise Decline(f"affine_map operands of type {dts} are not integer payloads of this unit", "affine_map")
    terms = [Term(cx.buf(n), w, d, f) for n, w, d, f in zip(names, weights, dts, flags)]
    narrow = all(d == "i8" for d, w in zip(dts, weights) if w)
    odt = cx.tensor(dst).dtype
    if odt == "i32" and sum(len(digits(t.weight)) for t in terms if t.weight != 1) > MAX_PASSES:
        raise Decline("weights need too many mesh passes", "affine_map")
    if narrow:
        lo = constant + sum(min(-128 * w, 127 * w) for w in weights)
        hi = constant + sum(max(-128 * w, 127 * w) for w in weights)
        if lo < -(1 << 31) or hi >= 1 << 31:
            raise Decline("the int32 accumulator would overflow", "affine_map")
    if odt == "i32":
        if _ratio(a) != 1 or int(a.get("zero_point", 0)):
            raise Decline("an int32 affine_map has no readout scale", "affine_map")
        if "quant_min" in a or "quant_max" in a:
            raise Decline("clamped int32 readout is not available", "affine_map")
        if act == "relu":
            if not narrow:
                raise Decline("relu on a full-width accumulator exit needs bounded operands", "affine_map")
            return _relu_i32(cx, dst, outer, inner, terms, constant, lo, hi)
        return linear(cx, cx.buf(dst), "i32", outer, inner, terms, constant)
    if odt != "i8":
        raise Decline(f"affine_map result type {odt} has no readout", "affine_map")
    if a.get("rounding", "half_to_even") != "half_to_even":
        raise Decline("only half-even readout rounding is available", "affine_map")
    if not narrow:
        raise Decline("a scaled readout of unbounded int32 operands is not proven exact", "affine_map")
    ratio, zp = _ratio(a), int(a.get("zero_point", 0))
    qlo, qhi = int(a.get("quant_min", -128)), int(a.get("quant_max", 127))
    if act == "relu":           # relu on the accumulator is one clamp bound of the scaled value
        if ratio > 0:
            qlo = min(max(qlo, zp), qhi)
        else:
            qhi = max(min(qhi, zp), qlo)
    _scaled(cx, "affine_map", cx.buf(dst), outer, inner, terms, [ratio * w for w in weights], ratio * constant, zp, qlo, qhi)


@lowers("linear_map")
def _linear_map(cx, op):
    """narrow(act(sum(w * src) + constant) * scale): scale is a power of two, so the readout only rounds once."""
    a, names = op.attrs, [n for k, n in op.operands.items() if k != "dst"]
    outer, inner, flags = _operands(cx, names)
    terms = [Term(cx.buf(n), w, cx.tensor(n).dtype, f) for n, w, f in zip(names, a["weights"], flags)]
    if sum(len(digits(t.weight)) for t in terms if t.weight != 1) > MAX_PASSES:
        raise Decline("weights need too many mesh passes", op.kind)
    c, dt = a["constant"], cx.tensor(op.dst).dtype
    if dt == "i32" and not a["relu"]:
        return linear(cx, cx.buf(op.dst), "i32", outer, inner, terms, c)
    if any(t.dtype != "i8" for t in terms):
        raise Decline("an activation or narrowing of unbounded int32 operands is not proven exact", op.kind)
    lo = c + sum(min(-128 * t.weight, 127 * t.weight) for t in terms)
    hi = c + sum(max(-128 * t.weight, 127 * t.weight) for t in terms)
    if max(-lo, hi) >= 1 << 24:
        raise Decline("accumulator values exceed the exact binary32 integers", op.kind)
    if dt == "i32":
        return _relu_i32(cx, op.dst, outer, inner, terms, c, lo, hi)
    linear(cx, cx.buf(op.dst), "i8", outer, inner, terms, c, int(a["relu"]), a["scale"])


def _relu_i32(cx, dst, outer, inner, terms, constant, lo, hi):
    """max(v, 0) at full width.  The raw readout has no activation, so nonnegative base-2^k digits of v are
    read out through relu and recombined:  h = floor(max(v,0) / 2^k),  max(v,0) = 2^k h + max(v - 2^k h, 0)."""
    if lo >= 0:
        return linear(cx, cx.buf(dst), "i32", outer, inner, terms, constant)
    if hi <= 0:
        return linear(cx, cx.buf(dst), "i32", outer, inner, [])
    n, found, top = outer * inner, [], hi
    while top > 127:
        s = top.bit_length() - 7
        found.append(s)
        top = (1 << s) - 1
    passes = sum(len(digits(-(1 << s))) for s in found) * 2
    if passes > MAX_PASSES:
        raise Decline("this full-width relu needs too many mesh passes", "affine_map")
    parts = []
    for s in found:            # exact floor: rne((2v - 2^s + 1) / 2^(s+1)); negative v stay at zero through relu
        t = cx.k.temp(n, "digit")
        ts = [Term(x.buf, 2 * x.weight, x.dtype, x.broadcast) for x in terms]
        ts += [Term(b, -2 * w) for b, w in parts]
        linear(cx, t, "i8", outer, inner, ts, 2 * constant - (1 << s) + 1, 1, 0.5 ** (s + 1))
        cx.k.fence()
        parts.append((t, 1 << s))
    last = cx.k.temp(n, "digit")
    linear(cx, last, "i8", outer, inner, list(terms) + [Term(b, -w) for b, w in parts], constant, 1, 1.0)
    cx.k.fence()
    linear(cx, cx.buf(dst), "i32", outer, inner, [Term(b, w) for b, w in parts] + [Term(last, 1)])


# ---- residual_add -------------------------------------------------------------------------------
def _f32(x) -> Fraction:
    return Fraction(struct.unpack("<f", struct.pack("<f", float(x)))[0])


@lowers("residual_add")
def _residual_add(cx, op):
    a = op.attrs
    stages = list(a.get("epilogue") or [])
    if [s for s in stages if s != "relu"]:
        raise Decline(f"residual_add carries only relu, found {stages}", "residual_add")
    l, r = op.operands["lhs"], op.operands["rhs"]
    odt = cx.tensor(op.dst).dtype
    if {cx.tensor(l).dtype, cx.tensor(r).dtype} != {"i8"} or odt not in ("i8", "i32"):
        raise Decline("residual_add is realized for int8 operands and an int8 or int32 result", "residual_add")
    outer, inner, flags = _operands(cx, [l, r])
    s1, s2 = _f32(a["lhs_scale"]), _f32(a["rhs_scale"])
    if odt == "i32":
        if s1.denominator != 1 or s2.denominator != 1 or max(abs(s1), abs(s2)) > 127 * 8:
            raise Decline("a scaled int32 residual sum has no exact accumulator form", "residual_add")
        terms = [Term(cx.buf(l), int(s1), "i8", flags[0]), Term(cx.buf(r), int(s2), "i8", flags[1])]
        if stages:
            hi = sum(max(-128 * t.weight, 127 * t.weight) for t in terms)
            lo = sum(min(-128 * t.weight, 127 * t.weight) for t in terms)
            return _relu_i32(cx, op.dst, outer, inner, terms, 0, lo, hi)
        return linear(cx, cx.buf(op.dst), "i32", outer, inner, terms)
    _scaled(cx, "residual_add", cx.buf(op.dst), outer, inner, [Term(cx.buf(l), 1, "i8", flags[0]), Term(cx.buf(r), 1, "i8", flags[1])],
            [s1, s2], Fraction(0), 0, 0 if stages else -128, 127)


@lowers("bias_add")
def _bias_add(cx, op):
    s, b = op.operands["src"], op.operands["bias"]
    if any(cx.tensor(n).dtype != "i32" for n in (s, b, op.dst)):
        raise Decline("bias_add runs in the int32 accumulator type", "bias_add")
    if [e for e in op.attrs.get("epilogue") or [] if e not in ("bias_add", "bias")]:
        raise Decline("bias_add carries no further epilogue", "bias_add")
    if cx.tensor(b).size != cx.tensor(s).shape[-1]:
        raise Decline("the bias is one element per column", "bias_add")
    n = cx.tensor(b).size
    linear(cx, cx.buf(op.dst), "i32", cx.tensor(s).size // n, n,
           [Term(cx.buf(s), 1, "i32"), Term(cx.buf(b), 1, "i32", True)])


@lowers("prefix_sum")
def _prefix_sum(cx, op):
    from .window import emit_prefix_sum
    s = cx.tensor(op.operands["src"])
    emit_prefix_sum(cx, cx.buf(s.name).at(0), s.shape, op.attrs["axis"], cx.buf(op.dst).at(0))
