"""Exact sums and affine maps: WINDOW_SUM, AFFINE_MAP, RESIDUAL_ADD, BIAS_ADD.

Three layers:
  * `plan` / `emit_plan`: an exact rational requantization of an int32 accumulator as a composition of device
    readouts. Every readout is monotone in the accumulator, so a plan is proved at each output threshold.
  * `contract`: one accumulator residency summing A @ B over tap loops; `run_axes` nests it over an N-d separable
    map whose per-axis window patterns are compressed into arithmetic progressions (code follows the geometry).
  * the operations: per-axis window geometry, elementwise sums, running sums.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import gcd, lcm, prod

import numpy as np

from . import isa
from .errors import Decline
from .iface import describe
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW, f32_bits
from .kir import Expr
from .prims import Splat, View, _split_weights

I32 = 2**31


def _tiles(n, d=DIM):
    return -(-n // d)


def _wrap32(v):
    return (int(v) + I32) % 2**32 - I32


# ==== requantization plans ==================================================================================
@dataclass(frozen=True)
class One:
    """readout(m * acc + b)"""
    m: int
    b: int
    scale: float
    act: int = 0


@dataclass(frozen=True)
class Sum:
    """readout(sum(parts) + b): parts are int8 results of other plans"""
    parts: tuple
    b: int
    scale: float
    act: int = 0


@dataclass(frozen=True)
class Wide:
    """clamp8(rne(acc * p / q) + zp) by an estimate and the sign of its exact int32 residual."""
    p: int
    q: int
    zp: int
    ties: bool
    lo: int
    hi: int
    act: int = 0


def _read(x, scale, act):
    x = np.maximum(x, 0) if act else x
    return np.clip(np.rint(np.asarray(x, np.int64).astype(np.float32) * np.float32(scale)), -128, 127).astype(np.int64)


def rne_div(n, d):
    """round_half_even(n / d) for integer arrays, d > 0."""
    f = n // d
    r = 2 * (n - f * d)
    return f + ((r > d) | ((r == d) & (f % 2 != 0)))


def simulate(pl, acc):
    """The device result of a plan on an int64 array."""
    if isinstance(pl, One):
        return _read(pl.m * acc + pl.b, pl.scale, pl.act)
    if isinstance(pl, Sum):
        return _read(sum(simulate(x, acc) for x in pl.parts) + pl.b, pl.scale, pl.act)
    return np.clip(rne_div(acc * pl.p, pl.q) + pl.zp, 0 if pl.act else -128, 127)


def _thresholds(r, zp, levels, kind):
    """Smallest accumulator whose rounded result reaches each level."""
    out = []
    for n in levels:
        k = n - zp
        num, den = (2 * k - 1) * r.denominator, 2 * r.numerator
        f, tie = num // den, num % den == 0
        out.append(f if tie and (kind == "up" or (kind == "rne" and k % 2 == 0)) else f + 1)
    return out


def _fit(levels, th, lo, hi, r, zp, act, mmax):
    """One readout equal to the monotone step function with these thresholds on [lo, hi], or None."""
    lv = np.array(levels, np.int64)
    a = np.array([min(max(t, lo), hi + 1) for t in th], np.int64)
    up, dn = a <= hi, a > lo
    n1, x1, n0, x0 = lv[up], a[up], lv[dn], a[dn] - 1
    for m in range(1, mmax + 1):
        b0 = round(m * zp / r)
        for b in (b0, b0 + 1, b0 - 1, b0 + 2, b0 - 2):
            if max(abs(m * lo + b), abs(m * hi + b)) >= I32:
                continue
            X1, X0 = m * x1 + b, m * x0 + b
            sl, sh = 0.0, np.inf
            with np.errstate(divide="ignore", invalid="ignore"):
                q1, q0 = (n1 - 0.5) / X1, (n0 - 0.5) / X0
            sl = max([sl, *q1[X1 > 0], *q0[X0 < 0]])
            sh = min([sh, *q1[X1 < 0], *q0[X0 > 0]])
            if sl > sh * (1 + 1e-6):
                continue
            mid = (sl + sh) / 2 if np.isfinite(sh) else max(sl * 2, float(r / m))
            near = [np.float32(float(r / m)), np.float32(mid), np.float32(sl), np.float32(sh if np.isfinite(sh) else mid)]
            near += [np.nextafter(near[0], np.float32(v)) for v in (0, np.inf)]
            for s in near:
                if s > 0 and np.isfinite(s) and (_read(X1, s, act) >= n1).all() and (_read(X0, s, act) < n0).all():
                    return One(m, b, float(s), act)
    return None


def _main(lo, hi, r, zp, act, mmax):
    levels = range(1 if act else -127, 128)
    th = _thresholds(r, zp, levels, "rne")
    pl = _fit(levels, th, lo, hi, r, zp, act, mmax if r < 1 else max(mmax, 64))
    if pl:
        return pl
    up, dn = (_thresholds(r, zp, levels, k) for k in ("up", "dn"))
    ties = any(u != d and lo <= u <= hi for u, d in zip(up, dn))
    if ties and zp % 2:  # an even shift keeps round-half-even; the two neighbours average to the result
        return Sum((_main(lo, hi, r, zp - 1, 0, mmax), _main(lo, hi, r, zp + 1, 0, mmax)), 0, 0.501, act)
    if ties:             # halfway cases go both ways, and their mean rounds to even
        pu, pd = (_fit(levels, t, lo, hi, r, zp, act, mmax) for t in (up, dn))
        if pu and pd:
            return Sum((pu, pd), 0, 0.5, act)
    p, q = r.numerator, r.denominator
    if q > 2**29:  # the residual of an output step must fit int32: an equivalent smaller rational
        for bound in (2**29, 2**28, 2**27, 2**24):
            f = r.limit_denominator(bound)
            if f and all(_clipeq(a, b, lo, hi) for a, b in zip(th, _thresholds(f, zp, levels, "rne"))):
                ties = any(u != d for u, d in zip(*(_thresholds(f, zp, levels, x) for x in ("up", "dn"))))
                if not (ties and zp % 2):
                    return Wide(f.numerator, f.denominator, zp, ties, lo, hi, act)
        raise Decline(f"no exact readout of [{lo}, {hi}] * {r} + {zp}")
    return Wide(p, q, zp, ties, lo, hi, act)


def _clipeq(a, b, lo, hi):
    return min(max(a, lo), hi + 1) == min(max(b, lo), hi + 1)


def plan(lo, hi, r, zp=0, qmin=-128, qmax=127, mmax=8):
    """A proved plan for clamp(rne(acc * r) + zp, qmin, qmax), acc any integer of [lo, hi], r > 0."""
    ends = [int(rne_div(v * r.numerator, r.denominator)) + zp for v in (lo, hi)]
    qmin, qmax = (-128 if ends[0] >= qmin else max(qmin, -128)), (127 if ends[1] <= qmax else min(qmax, 127))
    if qmin > qmax:
        raise Decline(f"empty quantization range [{qmin}, {qmax}]")
    c, d = 127 - qmax, qmin + 128
    if qmin == 0:
        pl = Sum((_main(lo, hi, r, zp + c, 0, mmax),), -c, 1.0, 1) if c else _main(lo, hi, r, zp, 1, mmax)
    elif d and c:
        pl = Sum((Sum((_main(lo, hi, r, zp + c, 0, mmax),), -c - d, 1.0),), d, 1.0)
    elif d:
        pl = Sum((_main(lo, hi, r, zp - d, 0, mmax),), d, 1.0)
    elif c:
        pl = Sum((_main(lo, hi, r, zp + c, 0, mmax),), -c, 1.0)
    else:
        pl = _main(lo, hi, r, zp, 0, mmax)
    # Every composition is a step function that can only change at a threshold of one of its readouts.
    v = np.arange(lo, hi + 1) if hi - lo < 1 << 17 else np.unique(np.concatenate(
        [np.linspace(lo, hi, 4096).astype(np.int64)] +
        [np.clip(np.array(_thresholds(r, zp, range(-130, 130), "rne"), np.int64) + j, lo, hi) for j in (-2, -1, 0, 1)]))
    if max(abs(lo), abs(hi)) * r.numerator < 2**62:
        want = np.clip(rne_div(v * r.numerator, r.denominator) + zp, qmin, qmax)
        if (simulate(pl, v) != want).any():
            raise Decline(f"unproved readout of [{lo}, {hi}] * {r} + {zp} in [{qmin}, {qmax}]")
    return pl


# ==== contiguous element-wise passes ========================================================================
class Flat:
    """n contiguous elements at `base`; kernel temporaries are padded to whole 64-element rows."""

    def __init__(self, ctx, n, dtype, base=None):
        self.ctx, self.n, self.dtype, self.pad = ctx, n, dtype, base is None
        self.es = 1 if dtype == "i8" else 4
        self.base = ctx.k.temp(_tiles(n, 64) * 64 * self.es) if base is None else base

    def parts(self, cols):
        """(first element, rows, cols) rectangles covering the elements (temporaries: whole rows)."""
        if self.pad:
            return [(0, _tiles(self.n, 64) * 64 // cols, cols)]
        full, tail = divmod(self.n, cols)
        return [(o, r, c) for o, r, c in ((0, full, cols), (full * cols, 1, tail)) if r and c]

    def view(self, part):
        o, r, c = part
        return View(self.base + o * self.es, r, c, c * self.es, self.dtype)


def add_flat(dst: Flat, terms, const=0, act=0, scale=1.0):
    p = dst.ctx.p
    for i, part in enumerate(dst.parts(64)):
        ts = [t.view(part) for t in terms] + ([p.splat(const, *part[1:])] if const else [])
        p.accumulate(dst.view(part), ts, act, f32_bits(scale))


def byte_map(dst: Flat, src: Flat, W, bias=None, scale=1.0, act=0):
    """dst = readout(bytes(src) @ W + bias) per 16 elements; intermediate storage only."""
    part = dst.parts(DIM)
    for q in part:
        dst.ctx.p.linear(dst.view(q), src.view(q).bytes(), W, None if bias is None else np.full(DIM, bias), act,
                         f32_bits(scale))


def _select(step, off, w=1):
    W = np.zeros((DIM * step, DIM), np.int64)
    W[np.arange(DIM) * step + off, np.arange(DIM)] = w
    return W


def times(a: Flat, m):
    t = a
    for bit in bin(m)[3:]:
        u = Flat(a.ctx, a.n, "i32")
        add_flat(u, [t, t] + ([a] if bit == "1" else []))
        t = u
    return t


def shl8(ctx, src: Flat):
    out = Flat(ctx, src.n, "i32")
    rows = _tiles(src.n, 64) * 16
    ctx.p.remap(View(out.base, rows, 16, 16), View(src.base, rows, 16, 16),
                [None if j % 4 == 0 else j - 1 for j in range(16)])
    return out


def _digits(c):
    """Balanced base-256 digits of c modulo 2**32."""
    out = []
    for _ in range(4):
        d = (c + 128) % 256 - 128
        out.append(d)
        c = (c - d) // 256
    return out


def wide_linear(ctx, n, terms, const):
    """sum(coef * element) + const modulo 2**32; terms are (int8 source Flat, element step, byte offset, coef)."""
    acc = None
    for d in (3, 2, 1, 0):
        ws = [(s, step, off, _digits(c)[d]) for s, step, off, c in terms]
        if acc is None and d and not any(w for *_, w in ws):
            continue
        t = Flat(ctx, n, "i32")
        part = t.parts(DIM)[0]
        seeds = [shl8(ctx, acc).view(part)] if acc is not None else []
        if d == 0 or not seeds:
            seeds.append(ctx.p.splat(const if d == 0 else 0, *part[1:]))
        prods = [(View(s.base, part[1], DIM * step, DIM * step), ctx.p.const(_select(step, off, w).astype(np.int8)))
                 for s, step, off, w in ws if w]
        ctx.p.matmul(t.view(part), prods, seeds)
        acc = t
    return acc


def negative(ctx, a: Flat):
    """-1 where the int32 element is negative, else 0."""
    t = Flat(ctx, a.n, "i8")
    byte_map(t, a, _select(4, 3, 2), -127, 1 / 256)
    return t


def residual_round(ctx, n, est: Flat, r, terms, const, q, zp, ties, lo, hi):
    """Sources of rne(value) + zp where value = (sum(coef * element) + const) / q and value ~ est * r.

    Returns (int8 terms, constant, scale): an estimate is within one of the result, and the sign of its exact
    residual, which fits int32 whenever the result is not saturated, corrects it.
    """
    m = 1
    while r / m > 1:
        m += 1
    est, r, lo, hi = times(est, m), r / m, lo * m, hi * m
    z, c = round(zp / r), round(255 / r)
    us, off = [], 0
    for shift, used, idle in ((0, True, 0), (-c, hi * r + zp > 126, -128), (c, lo * r + zp < -127, 127)):
        if used:
            u = Flat(ctx, n, "i8")
            if max(abs(lo + z + shift), abs(hi + z + shift)) >= I32:
                raise Decline(f"estimate of [{lo}, {hi}] * {r} + {zp} leaves int32")
            add_flat(u, [est], z + shift, 0, float(r))
            us.append(u)
            off -= idle
    # estimate of value + zp is sum(us) + off; residual = value * q - q * (estimate - zp)
    res = wide_linear(ctx, n, [*terms, *((u, 1, 0, -q) for u in us)], _wrap32(const - q * (off - zp)))
    cuts = [-(q // 2), -(-q // 2)]                                    # rounds up at a half
    if ties:
        cuts += [(-q) // 2 + 1, q // 2 + 1]                           # rounds down at a half
    signs = []
    for cut in cuts:
        t = Flat(ctx, n, "i32")
        add_flat(t, [res], -cut)
        signs.append(negative(ctx, t))
    k = 2 if ties else 1
    return us * k + signs, k * (off + 1), 1 / k


def emit_plan(ctx, pl, acc: Flat, dst: Flat):
    n = acc.n
    if isinstance(pl, One):
        src = [acc] * pl.m if pl.m <= 3 else [times(acc, pl.m)]
        add_flat(dst, src, pl.b, pl.act, pl.scale)
    elif isinstance(pl, Sum):
        parts = []
        for x in pl.parts:
            t = Flat(ctx, n, "i8")
            emit_plan(ctx, x, acc, t)
            parts.append(t)
        add_flat(dst, parts, pl.b, pl.act, pl.scale)
    else:
        terms, bias, j = [], 0, 0
        while True:  # balanced byte digits of the accumulator
            t = acc
            if bias:
                t = Flat(ctx, n, "i32")
                add_flat(t, [acc], bias)
            terms.append((_bytes(t), 4, j, pl.p * 256**j % 2**32))
            bias, j = bias + (128 << (8 * j)), j + 1
            if j == 4 or (pl.hi < 1 << (8 * j - 1) and pl.lo >= -(1 << (8 * j - 1))):
                break
        ts, c, s = residual_round(ctx, n, acc, Fraction(pl.p, pl.q), terms, 0, pl.q, pl.zp, pl.ties, pl.lo, pl.hi)
        add_flat(dst, ts, c, pl.act, s)


def _bytes(f: Flat):
    return Flat(f.ctx, f.n * 4, "i8", f.base)


def relu32(ctx, dst: Flat, src: Flat):
    """max(src, 0) on int32 storage: every byte is forced to 127 and then cleared where the sign byte is negative."""
    n = src.n * 4
    W = np.zeros((16, 16), np.int64)
    for i in range(16):
        W[i // 4 * 4 + 3, i] = -127
    rows = _tiles(src.n, 64) * 16
    b, mask, t = Flat(ctx, n, "i8", src.base), Flat(ctx, rows * 16, "i8"), Flat(ctx, rows * 16, "i8")
    v = lambda f: View(f.base, rows, 16, 16)
    ctx.p.linear(v(mask), v(b), W, None, 1)
    ctx.p.accumulate(v(t), [v(b), v(mask), v(mask), v(mask)])
    out = Flat(ctx, n, "i8", dst.base)
    eye = np.eye(DIM, dtype=np.int64)
    for part in out.parts(DIM):
        c = part[2]
        ctx.p.matmul(out.view(part), [(t.view(part), ctx.p.const(eye[:c, :c].astype(np.int8))),
                                      (mask.view(part), ctx.p.const(-eye[:c, :c].astype(np.int8)))])


# ==== tapped contraction ====================================================================================
@dataclass(frozen=True)
class Term:
    """sum over the tap loops of A @ B, where a loop (count, da, db) advances the operands by da / db bytes."""
    A: View
    B: View
    loops: tuple = ()


def contract(k, dst: View, terms, seeds, act=0, scale=1.0):
    """dst = readout(seeds + terms) with every tap of an output block summed in one accumulator residency.

    The caller synchronizes. Each compute reduces at most 16 int8 products, below the mesh limit.
    """
    M, N, full = dst.rows, dst.cols, dst.dtype == "i32"
    KB, MB, NB, bbase = 128, 64, 64, isa.SPAD_ROWS // 2
    k.config_st(dst.stride, scale_bits=f32_bits(scale), act=act)

    def acc(r, c, nm, flags):
        return Expr(ACC | flags) + r + c * _tiles(nm)

    def load_a(t, m0, nm, k0, nk, d):
        for r, nr in k.tiles(nm, DIM):
            for kk, n1 in k.tiles(nk, 64):
                k.mvin(t.A.at(m0 + r, k0 + kk) + d, Expr(0) + r * (KB // DIM) + kk, nr, n1, 0)

    def load_b(t, n0, nn, k0, nk, d):
        for kk, n1 in k.tiles(nk, DIM):
            k.mvin(t.B.at(k0 + kk, n0) + d, Expr(bbase) + kk, n1, nn, 1)

    def compute(nm, nn, nk):
        for c, nc in k.tiles(nn, DIM):
            for kk, n1 in k.tiles(nk, DIM):
                for r, nr in k.tiles(nm, DIM):
                    k.preload(Expr(bbase) + c * (KB // DIM) + kk, acc(r, c, nm, ACCUMULATE), n1, nc, nr, nc)
                    k.compute(Expr(0) + r * (KB // DIM) + kk, nr, n1)

    for n0, nn in k.tiles(N, NB):
        for m0, nm in k.tiles(M, MB):
            for i, s in enumerate(seeds):
                if i:
                    k.fence()
                k.config_ld(s.stride, state=2)
                for r, nr in k.tiles(nm, DIM):
                    for c, nc in k.tiles(nn, DIM):
                        k.mvin(s.at(m0 + r, n0 + c), acc(r, c, nm, ACCUMULATE if i else 0), nr, nc, 2)
            for t in terms:
                k.config_ld(t.A.stride, state=0)
                k.config_ld(t.B.stride, state=1, block_stride=KB)
                move_a, move_b = any(l[1] for l in t.loops), any(l[2] for l in t.loops)
                for k0, nk in k.tiles(t.A.cols, KB):
                    if not move_a and move_b:
                        load_a(t, m0, nm, k0, nk, 0)
                    if not move_b:
                        load_b(t, n0, nn, k0, nk, 0)

                    def taps(loops, da, db):
                        if loops:
                            with k.loop(loops[0][0]) as i:
                                taps(loops[1:], da + i * loops[0][1], db + i * loops[0][2])
                            return
                        if move_a or not move_b:
                            load_a(t, m0, nm, k0, nk, da)
                        if move_b:
                            load_b(t, n0, nn, k0, nk, db)
                        compute(nm, nn, nk)
                    taps(t.loops, Expr(0), Expr(0))
            for r, nr in k.tiles(nm, DIM):
                for c, nc in k.tiles(nn, DIM):
                    k.mvout(dst.at(m0 + r, n0 + c), acc(r, c, nm, FULL_ROW if full else 0), nr, nc)


# ==== separable maps ========================================================================================
@dataclass
class Axis:
    """n outputs spaced ds elements apart. runs[o]: ((offset, step, count, weight), ...) source elements summed
    into output o; cnt[o]: its divisor. An identity axis has one unit run per output."""
    n: int
    ds: int
    runs: list
    cnt: list
    ident: bool = False

    def totals(self):
        return [sum(c * w for _, _, c, w in rs) for rs in self.runs]

    def maxw(self):
        return max((w for rs in self.runs for *_, w in rs), default=0)


def identity(n, ss, ds):
    return Axis(n, ds, [((o * ss, 0, 1, 1),) for o in range(n)], [1] * n, True)


@dataclass(frozen=True)
class Cls:
    """count output chunks at o0 + j * do whose pattern starts at source offset f0 + j * df."""
    o0: int
    do: int
    count: int
    f0: int
    df: int
    pat: tuple  # per output of the chunk: runs relative to the chunk's lowest offset
    cnt: int
    total: int


def classes(ax: Axis, b):
    groups, o = {}, 0
    tot = ax.totals()
    while o < ax.n:
        e = o + 1
        while e < min(ax.n, o + b) and ax.cnt[e] == ax.cnt[o]:
            e += 1
        f = min((r[0] for x in ax.runs[o:e] for r in x), default=0)
        pat = tuple(tuple((r[0] - f, *r[1:]) for r in x) for x in ax.runs[o:e])
        groups.setdefault((pat, ax.cnt[o], max(tot[o:e])), []).append((o, f))
        o = e
    out = []
    for (pat, cnt, total), at in groups.items():
        i = 0
        while i < len(at):
            j = i + 1
            if j < len(at):
                d = (at[j][0] - at[i][0], at[j][1] - at[i][1])
                if d[1] >= 0:
                    while j < len(at) and (at[j][0] - at[j - 1][0], at[j][1] - at[j - 1][1]) == d:
                        j += 1
            do, df = d if j > i + 1 else (0, 0)
            out.append(Cls(at[i][0], do, j - i, at[i][1], df, pat, cnt, total))
            i = j
    return out


def flatten(axes, limit=60000):
    """One axis over the row-major product of destination-contiguous axes, or None."""
    a = axes[-1]
    for b in reversed(axes[:-1]):
        if b.ds != a.ds * a.n or b.n * a.n * max(sum(r[2] for r in x) for x in b.runs) * max(map(len, a.runs)) > limit:
            return None
        runs = [tuple((o1 + t * s1 + o2, s2, c2, w1 * w2) for o1, s1, c1, w1 in x for t in range(c1)
                      for o2, s2, c2, w2 in y) for x in b.runs for y in a.runs]
        a = Axis(b.n * a.n, a.ds, runs, [p * q for p in b.cnt for q in a.cnt], a.ident and b.ident)
    return a


def segments(pat, unit):
    """The chunk's weights as dense blocks: [(offset, W[length x outputs])], source elements `unit` apart."""
    offs = sorted({o + t * s for rs in pat for o, s, c, _ in rs for t in range(c)})
    if not offs:
        return []
    cuts, out = [0], []
    for i in range(1, len(offs)):
        if offs[i] - offs[i - 1] > 8 * unit:
            cuts.append(i)
    where = {}
    for a, b in zip(cuts, cuts[1:] + [len(offs)]):
        lo = offs[a]
        W = np.zeros(((offs[b - 1] - lo) // unit + 1, len(pat)), np.int64)
        for i in range(a, b):
            where[offs[i]] = (W, (offs[i] - lo) // unit)
        out.append((lo, W))
    for j, rs in enumerate(pat):
        for o, s, c, w in rs:
            for t in range(c):
                W, i = where[o + t * s]
                W[i, j] += w
    return out


@dataclass
class Shape:
    """How a separable map is tiled: literal weights on the right (contiguous source columns) or on the left."""
    left: bool
    mapped: list    # classes of the literal axis
    rows: list      # classes of the row axis (right form)
    outer: list     # class lists of the looped axes
    mds: int
    rds: int
    ods: list
    ncols: int = 0  # channels (left form)
    cost: float = 0


def _unit(c: Cls):
    g = 0
    for rs in c.pat:
        for o, s, n, _ in rs:
            g = gcd(g, gcd(o, s if n > 1 else 0))
    return g or 1


def _estimate(sh: Shape):
    """Commands issued, plus the weight of emitted code and literals."""
    lit, total, code = 0, 0.0, 0
    outs = [(prod(c.count for c in combo), prod(sum(r[2] for r in c.pat[0]) for c in combo),
             prod(len(c.pat[0]) for c in combo)) for combo in product(*sh.outer)]
    for c in sh.mapped:
        segs = segments(c.pat, _unit(c) if sh.left else 1)
        size = sum(0 if (W == W[:1]).all() else W.size for _, W in segs)
        lit += size
        for rc in sh.rows:
            M, N = (len(c.pat), sh.ncols) if sh.left else (rc.count, len(c.pat))
            rt, rr = sum(r[2] for r in rc.pat[0]), len(rc.pat[0])
            for it, taps, runs in outs:
                work = 0
                for _, W in segs:
                    kt = _tiles(W.shape[0])
                    a, b = _tiles(M) * _tiles(W.shape[0], 64), kt * _tiles(N, 64)
                    n = taps * rt
                    work += n * 2 * kt * _tiles(M) * _tiles(N) + (a + n * b if sh.left else n * a + b)
                total += it * c.count * (work + 2 * _tiles(M) * _tiles(N) + 3)
                code += len(segs) * runs * rr
    return total + 20 * code + lit / 32 + (1e12 if lit > 150_000 else 0) + (1e12 if code > 600 else 0)


def tile_map(axes):
    """The cheapest tiling of a normalized separable map."""
    best, cache = None, {}

    def cls(i, b):
        if (i, b) not in cache:
            cache[i, b] = classes(axes[i], b)
        return cache[i, b]
    unit = [Cls(0, 0, 1, 0, 0, (((0, 0, 1, 1),),), 1, 1)]

    def consider(sh):
        nonlocal best
        if prod(map(len, sh.outer)) * len(sh.mapped) * len(sh.rows) > 400:
            return
        sh.cost = _estimate(sh)
        if best is None or sh.cost < best.cost:
            best = sh
    for g in range(1, len(axes) + 1):
        f = flatten(axes[-g:])
        if f is None or f.ds != 1:
            break
        rest = list(range(len(axes) - g))
        for b in sorted({min(f.n, x) for x in (1, 16, 64, 256, f.n)}):
            if f.ident and b > 256:
                continue
            m = classes(f, b)
            if len(m) > 64 or sum(sum(r[2] for x in c.pat for r in x) for c in m) > 2_000_000:
                continue
            for row in [None, *rest]:
                consider(Shape(False, m, unit if row is None else cls(row, 1), [cls(i, 1) for i in rest if i != row], 1,
                               0 if row is None else axes[row].ds, [axes[i].ds for i in rest if i != row]))
    last = axes[-1]
    if last.ident and last.ds == 1 and (last.n == 1 or last.runs[1][0][0] == 1):
        for i in range(len(axes) - 1):
            if axes[i].ident:
                continue
            rest = [j for j in range(len(axes) - 1) if j != i]
            for b in sorted({min(axes[i].n, x) for x in (1, 16, 64, axes[i].n)}):
                m = cls(i, b)
                if len(m) <= 64:
                    consider(Shape(True, m, unit, [cls(j, 1) for j in rest], axes[i].ds, 0, [axes[j].ds for j in rest],
                                   last.n))
    if best is None or best.cost >= 1e12:
        raise Decline(f"window geometry without a bounded schedule: {[(a.n, a.ds) for a in axes]}")
    return best


def literal(p, W):
    """An int8 weight view; constant matrices and repeated rows are stored once."""
    if (W == W.flat[0]).all():
        return p.splat(int(W.flat[0]), W.shape[0], W.shape[1], "i8")
    if (W == W[:1]).all():
        return View(p.const(W[:1].astype(np.int8)).base, W.shape[0], W.shape[1], 0)
    return p.const(W.astype(np.int8))


def run_axes(ctx, sh: Shape, src, dst, dtype, readout, digit=None, seed=None):
    """dst[o] = readout(sum of weighted taps); `readout(cnt, total)` gives the plan of a divisor class.

    digit selects one balanced base-256 digit of every weight; seed is an int32 tensor laid out like dst.
    """
    k, p, es = ctx.k, ctx.p, 1 if dtype == "i8" else 4
    p.sync()
    k.config_ex()

    def planes(W):
        if digit is None:
            return [x.astype(np.int64) for x in _split_weights(W)]
        for _ in range(digit):
            W = (W - ((W + 128) % 256 - 128)) // 256
        W = (W + 128) % 256 - 128
        return [W] if W.any() else []

    def leaf(so, do, taps, cnt, total):
        for rc in sh.rows:
            for mc in sh.mapped:
                pl = readout(cnt * rc.cnt * mc.cnt, total * rc.total * mc.total)
                unit = _unit(mc) if sh.left else 1
                with k.loop(mc.count) as j:
                    s0 = so + rc.f0 + mc.f0 + j * mc.df
                    d0 = do + rc.o0 * sh.rds + (Expr(mc.o0) + j * mc.do) * sh.mds
                    terms = []
                    for combo in product(*taps, rc.pat[0]):
                        w, off = prod(r[3] for r in combo), sum(r[0] for r in combo)
                        loops = [(r[2], r[1]) for r in combo if r[2] > 1]
                        for o, W in segments(mc.pat, unit):
                            for P in planes(W * w * pl.m):
                                at, K = src + s0 + (o + off), W.shape[0]
                                if sh.left:
                                    terms.append(Term(literal(p, P.T), View(at, K, sh.ncols, unit),
                                                      tuple((c, 0, s) for c, s in loops)))
                                else:
                                    terms.append(Term(View(at, rc.count, K, rc.df), literal(p, P),
                                                      tuple((c, s, 0) for c, s in loops)))
                    M, N, stride = ((len(mc.pat), sh.ncols, sh.mds) if sh.left
                                    else (rc.count, len(mc.pat), rc.do * sh.rds))
                    seeds = [View(seed + d0 * 4, M, N, stride * 4, "i32")] if seed is not None else []
                    if pl.b or not seeds:
                        seeds.append(p.splat(pl.b, M, N))
                    contract(k, View(dst + d0 * es, M, N, stride * es, dtype), terms, seeds, pl.act, pl.scale)

    def nest(i, so, do, taps, cnt, total):
        if i == len(sh.outer):
            leaf(so, do, taps, cnt, total)
            return
        for c in sh.outer[i]:
            with k.loop(c.count) as j:
                nest(i + 1, so + c.f0 + j * c.df, do + (Expr(c.o0) + j * c.do) * sh.ods[i], [*taps, c.pat[0]],
                     cnt * c.cnt, total * c.total)
    nest(0, Expr(0), Expr(0), [], 1, 1)
    p._dirty = True


RAW = One(1, 0, 1.0)


def sum_axes32(ctx, axes, src, dst):
    """Exact int32 weighted sums (modulo 2**32) into dense storage at `dst`."""
    sh, top = tile_map(axes), prod(a.maxw() for a in axes)
    if top <= 4 * 127:
        run_axes(ctx, sh, src, dst, "i32", lambda c, t: RAW)
        return
    n, nd = prod(a.n for a in axes), 1
    while top > 127 * sum(256**i for i in range(nd)) and nd < 4:
        nd += 1
    prev = None
    for d in reversed(range(nd)):
        t = Flat(ctx, n, "i32", dst if d == 0 else None)
        run_axes(ctx, sh, src, t.base, "i32", lambda c, x: RAW, d,
                 None if prev is None else shl8(ctx, prev).base)
        prev = t


def normalize(axes):
    """Drop unit axes and merge neighbours that are jointly an identity or jointly a full reduction."""
    base = 0
    out = []
    for a in axes:
        if a.n == 1 and len(a.runs[0]) == 1 and a.runs[0][0][2:] == (1, 1) and a.cnt[0] == 1:
            base += a.runs[0][0][0]
            continue
        if out:
            b = out[-1]
            if a.ident and b.ident and b.ds == a.ds * a.n and b.n > 1 and a.n > 1 and \
                    b.runs[1][0][0] == a.n * a.runs[1][0][0]:
                out[-1] = identity(b.n * a.n, a.runs[1][0][0], a.ds)
                continue
            ra, rb = a.runs[0], b.runs[0]
            if a.n == b.n == 1 and len(ra) == len(rb) == 1 and ra[0][3] == rb[0][3] == 1 and ra[0][2] > 1 and \
                    rb[0][1] == ra[0][1] * ra[0][2]:
                out[-1] = Axis(1, a.ds, [((ra[0][0] + rb[0][0], ra[0][1], ra[0][2] * rb[0][2], 1),)], [a.cnt[0] * b.cnt[0]])
                continue
        out.append(a)
    return out, base


# ==== attributes ============================================================================================
def exact_scale(a, key="readout_scale"):
    if "scale_numerator" in a or "scale_denominator" in a:
        r = Fraction(int(a["scale_numerator"]), int(a["scale_denominator"]))
    else:
        v = float(np.float32(a.get(key, 1.0)))
        if not np.isfinite(v):
            raise Decline(f"non-finite {key}")
        r = Fraction(v)
    if a.get("rounding", "half_to_even") != "half_to_even":
        raise Decline(f"no lowering for rounding {a['rounding']!r}")
    return r


def _bounds(a):
    return max(int(a.get("quant_min", -128)), -128), min(int(a.get("quant_max", 127)), 127)


def _check_i32(a, lo, hi):
    if exact_scale(a) != 1 or a.get("zero_point", 0):
        raise Decline("an i32 result has no readout: scale 1 and zero point 0 required")
    if lo < a.get("quant_min", -I32) or hi > a.get("quant_max", I32 - 1):
        raise Decline("no lowering for a binding clamp on an i32 result")


# ==== WINDOW_SUM ============================================================================================
def _pool_axis(n, o, k, s, p, ceil_mode, include_pad):
    """Forward pool windows of one axis: [(start, end, divisor)] (torch geometry)."""
    span = n + 2 * p - k
    out = (span + (s - 1 if ceil_mode else 0)) // s + 1
    if ceil_mode and (out - 1) * s >= n + p:
        out -= 1
    if out != o:
        raise Decline(f"pool extent {n} -> {o} disagrees with kernel {k} stride {s} padding {p} (expected {out})")
    win = []
    for i in range(o):
        a = i * s - p
        b = min(a + k, n + p)
        size, a, b = b - a, max(a, 0), min(b, n)
        win.append((a, max(a, b), size if include_pad else max(b - a, 1)))
    return win


def _adaptive_axis(n, o):
    return [(i * n // o, -(-(i + 1) * n // o), -(-(i + 1) * n // o) - i * n // o) for i in range(o)]


def _forward(win, ss, ds, unit):
    return Axis(len(win), ds, [((a * ss, ss, b - a, 1),) if b > a else () for a, b, _ in win],
                [1 if unit else c for *_, c in win])


def _backward(win, n, ss, ds, unit):
    """Position i collects every window covering it, weighted L / divisor."""
    L = 1 if unit else lcm(*(c for *_, c in win))
    runs = []
    for i in range(n):
        rs = []
        for w, (a, b, c) in enumerate(win):
            if a <= i < b:
                v = L // c if not unit else 1
                if rs and rs[-1][3] == v and rs[-1][0] // ss + rs[-1][2] == w:
                    rs[-1] = (rs[-1][0], ss, rs[-1][2] + 1, v)
                else:
                    rs.append((w * ss, ss, 1, v))
        runs.append(tuple(rs))
    return Axis(n, ds, runs, [1] * n), L


def _strides(shape):
    return [prod(shape[i + 1:]) for i in range(len(shape))]


def window_axes(a, src_shape, dst_shape):
    """(axes, constant divisor) of a window_sum."""
    mode, S, D = a["mode"], tuple(src_shape), tuple(dst_shape)
    ss, ds, rank = _strides(S), _strides(D), len(S)
    nchw = a.get("layout", "nhwc") == "nchw"
    override = a.get("divisor_override") or 0
    if mode in ("window", "window_transpose"):
        ker = list(a["kernel"])
        d = len(ker)
        sp = list(range(rank - d, rank)) if nchw else list(range(rank - 1 - d, rank - 1))
        if len(D) != rank or sp[0] < 0:
            raise Decline(f"rank of {S} -> {D} does not hold kernel {ker}")
        st, pd = list(a.get("stride") or ker), list(a.get("padding") or [0] * d)
        st, pd = st * d if len(st) == 1 else st, pd * d if len(pd) == 1 else pd
    elif mode in ("adaptive", "adaptive_transpose"):
        if len(D) != rank:
            raise Decline(f"adaptive ranks {S} -> {D}")
        sp = [i for i in range(rank) if S[i] != D[i]]
    elif mode == "reduce":
        dims = {x % rank for x in a["dims"]}
        kept = [1 if i in dims else S[i] for i in range(rank)]
        if prod(kept) != prod(D):
            raise Decline(f"reduction of {S} over {sorted(dims)} does not give {D}")
        ds = _strides(kept)
        avg = a.get("average", False)
        return [Axis(1, ds[i], [((0, ss[i], S[i], 1),)], [S[i] if avg else 1]) if i in dims
                else identity(S[i], ss[i], ds[i]) for i in range(rank)], 1
    elif mode == "fold":
        ker = list(a["kernel"])
        d = len(ker)
        get = lambda key, v: (lambda x: x * d if len(x) == 1 else x)(list(a.get(key) or [v]))
        st, pd, dl = get("stride", 1), get("padding", 0), get("dilation", 1)
        out = D[-d:]
        lens = [(o + 2 * p - dd * (k - 1) - 1) // s + 1 for o, p, dd, k, s in zip(out, pd, dl, ker, st)]
        lead = D[:-d]
        if S[-1] != prod(lens) or prod(S[:-1]) != prod(lead) * prod(ker):
            raise Decline(f"fold {S} -> {D} disagrees with kernel {ker} stride {st} padding {pd} dilation {dl}")
        full = (*lead, *ker, *lens)
        fs = _strides(full)
        axes = [identity(n, fs[i], ds[i]) for i, n in enumerate(lead)]
        for j in range(d):
            ks, ls = fs[len(lead) + j], fs[len(lead) + d + j]
            runs = [[] for _ in range(out[j])]
            for t in range(ker[j]):
                for l in range(lens[j]):
                    o = l * st[j] + t * dl[j] - pd[j]
                    if 0 <= o < out[j]:
                        runs[o].append((t * ks + l * ls, 0, 1, 1))
            axes.append(Axis(out[j], ds[len(lead) + j], [tuple(r) for r in runs], [1] * out[j]))
        return axes, 1
    else:
        raise Decline(f"unknown window mode {mode!r}")
    back, axes, div = mode.endswith("transpose"), [], override or 1
    for i in range(rank):
        if i not in sp:
            if S[i] != D[i]:
                raise Decline(f"extent {i} differs: {S} -> {D}")
            axes.append(identity(S[i], ss[i], ds[i]))
            continue
        n, o = (D[i], S[i]) if back else (S[i], D[i])
        win = (_adaptive_axis(n, o) if mode.startswith("adaptive") else
               _pool_axis(n, o, ker[sp.index(i)], st[sp.index(i)], pd[sp.index(i)], a.get("ceil_mode", False),
                          a.get("count_include_pad", True)))
        if back:
            ax, L = _backward(win, n, ss[i], ds[i], bool(override))
            div *= L
        else:
            ax = _forward(win, ss[i], ds[i], bool(override))
        axes.append(ax)
    return axes, div


def folded(axes):
    """Every divisor turned into integer weights: (axes, common divisor)."""
    out, L = [], 1
    for x in axes:
        l = lcm(*x.cnt)
        out.append(x if l == 1 else replace(x, runs=[tuple((*r[:3], r[3] * (l // c)) for r in rs)
                                                     for rs, c in zip(x.runs, x.cnt)], cnt=[1] * x.n))
        L *= l
    return out, L


def window_sum(ctx, op, src, out):
    a = op.attrs
    if src.dtype != "i8" or out.dtype not in ("i8", "i32"):
        raise Decline("no lowering for " + describe(op))
    r, zp, (qmin, qmax) = exact_scale(a), int(a.get("zero_point", 0)), _bounds(a)
    if r <= 0:
        raise Decline(f"window_sum scale {r} is not positive")
    if a["mode"] == "prefix":
        prefix(ctx, a, src, out, r, zp, qmin, qmax)
        return
    axes, div = window_axes(a, src.shape, out.shape)
    axes, base = normalize(axes)
    at = src.base + base
    r /= div
    plain = not axes or (len(axes) == 1 and axes[0].ident and axes[0].runs[1][0][0] == 1)
    x = replace(src, base=at, shape=out.shape)
    big = prod(max(t.totals()) for t in axes)
    if out.dtype == "i32":
        _check_i32(a, -128 * big, 127 * big)
        if plain:
            elementwise(ctx, out, [(x, 1)], RAW)
        else:
            sum_axes32(ctx, axes, at, out.base)
        return
    if plain:
        affine(ctx, out, [(x, 1)], 0, r, zp, qmin, qmax)
        return
    # one readout with the divisors folded into integer weights, or one readout scale per divisor class
    fold_axes, L = folded(axes)
    plans = {}

    def direct(xs, scale):
        w = max(1, prod(x.maxw() for x in xs))
        if w > 254:
            return None
        for combo in set(product(*({(c, t) for c, t in zip(x.cnt, x.totals())} for x in xs))):
            cnt, tot = prod(c for c, _ in combo), prod(t for _, t in combo)
            if (cnt, tot) not in plans:
                plans[cnt, tot] = plan(-128 * tot, 127 * tot, scale / cnt, zp, qmin, qmax, max(1, min(64, 254 // w)))
            if not isinstance(plans[cnt, tot], One):
                return None
        return lambda c, t: plans[c, t]
    for xs, scale in ((fold_axes, r / L), (axes, r)):
        plans.clear()
        ro = direct(xs, scale)
        if ro:
            run_axes(ctx, tile_map(xs), at, out.base, "i8", ro)
            return
    big = prod(max(x.totals()) for x in fold_axes)
    if big >= 2**24:
        raise Decline(f"window divisors with common multiple {L} leave the int32 accumulator")
    acc = Flat(ctx, out.size, "i32")
    sum_axes32(ctx, fold_axes, at, acc.base)
    emit_plan(ctx, plan(-128 * big, 127 * big, r / L, zp, qmin, qmax), acc, Flat(ctx, out.size, "i8", out.base))


def prefix(ctx, a, src, out, r, zp, qmin, qmax):
    """Inclusive running sums: 64-element blocks, each seeded with the last sum of the block before it."""
    if len(a["dims"]) != 1 or src.shape != out.shape:
        raise Decline(f"prefix over dims {a['dims']} of {src.shape} -> {out.shape}")
    d = a["dims"][0] % len(src.shape)
    P, n, Q = prod(src.shape[:d]), src.shape[d], prod(src.shape[d + 1:])
    k, p = ctx.k, ctx.p
    if out.dtype == "i32":
        _check_i32(a, -128 * n, 127 * n)
        pl, acc = RAW, Flat(ctx, out.size, "i32", out.base)
    else:
        pl = plan(-128 * n, 127 * n, r, zp, qmin, qmax)
        acc = None if n <= 64 and isinstance(pl, One) and pl.m == 1 else Flat(ctx, out.size, "i32")
    dst, dt, es = (out.base, "i8", 1) if acc is None else (acc.base, "i32", 4)
    ro = pl if acc is None else RAW
    p.sync()
    k.config_ex()

    def block(j0, nb, seed):
        tri = np.triu(np.ones((nb, nb), np.int64))
        if Q == 1:
            contract(k, View(dst + j0 * es, P, nb, n * es, dt), [Term(View(src.base + j0, P, nb, n), literal(p, tri))],
                     [seed(0)], ro.act, ro.scale)
            return
        with k.loop(P) as i:
            at = i * (n * Q) + j0 * Q
            contract(k, View(dst + at * es, nb, Q, Q * es, dt),
                     [Term(literal(p, tri.T), View(src.base + at, nb, Q, Q))],
                     [seed(i)], ro.act, ro.scale)

    def later(j0, nb):
        k.fence()
        if Q > 1:
            block(j0, nb, lambda i: View(dst + (i * (n * Q) + (j0 - 1) * Q) * 4, nb, Q, 0, "i32"))
            return
        t = p.temp(P, nb, "i32")
        p._dirty = False
        p.remap(t, View(dst + (j0 - 1) * 4, P, 1, n * 4, "i32"), [b for _ in range(nb) for b in range(4)])
        k.fence()
        k.config_ex()
        block(j0, nb, lambda i: t)
    B = 64
    if n <= B:
        block(Expr(0), n, lambda i: p.splat(ro.b, max(P, n), max(n, Q)))
    else:
        block(Expr(0), B, lambda i: p.splat(0, max(P, B), max(B, Q)))
        full, tail = divmod(n, B)
        if full > 1:
            with k.loop(full - 1) as j:
                later((j + 1) * B, B)
        if tail:
            later(Expr(full * B), tail)
    p._dirty = True
    if acc is not None and out.dtype == "i8":
        emit_plan(ctx, pl, acc, Flat(ctx, out.size, "i8", out.base))


# ==== element-wise maps =====================================================================================
def elementwise(ctx, out, terms, pl, dtype=None):
    """out = readout(m * sum(w * x) + b): each x is an int8 tensor of out's size, or its trailing block."""
    k, p = ctx.k, ctx.p
    n, base = (out.size, out.base) if hasattr(out, "size") else (out.n, out.base)
    dt = dtype or out.dtype
    es = 1 if dt == "i8" else 4
    terms = [(x, w * pl.m) for x, w in terms if w]
    ny = min([x.size for x, _ in terms] or [n])
    if ny < min(n, 33):  # widen a short broadcast block by repeating it
        g = max(g for g in range(1, 64 // ny + 1) if n // ny % g == 0)
        if g > 1:
            wide = {}
            for x, _ in terms:
                if x.size == ny and x.name not in wide:
                    wide[x.name] = t = ctx.temp((ny * g,), "i8")
                    p.linear(t.view(), x.view(ny), np.tile(np.eye(ny, dtype=np.int8), (1, g)))
            terms, ny = [(wide.get(x.name, x), w) for x, w in terms], ny * g
    reps = n // ny
    unit = all(w == 1 for _, w in terms)
    p.sync()

    def rect(at, rows, cols, stride):
        """rows x cols outputs; a broadcast operand is read from its own block."""
        dst = View(base + at[0] * es, rows, cols, stride * es, dt)
        views = [(View(x.base + (at[0] if x.size == n else at[1]), rows, cols, stride if x.size == n or not at[2] else 0), w)
                 for x, w in terms]
        if unit:
            p._dirty = False
            p.accumulate(dst, [v for v, _ in views] + ([p.splat(pl.b, rows, cols)] if pl.b or not views else []), pl.act,
                         f32_bits(pl.scale))
        else:
            k.config_ex()
            contract(k, dst, [Term(v, literal(p, q.astype(np.int64))) for v, w in views
                              for q in _split_weights(np.eye(cols, dtype=np.int64) * w)], [p.splat(pl.b, rows, cols)],
                     pl.act, pl.scale)
    C = 64 if unit else DIM

    def flat(o, m):
        full, tail = divmod(m, C)
        if full:
            rect((o, Expr(0), False), full, C, C)
        if tail:
            rect((o + full * C, Expr(full * C), False), 1, tail, C)
    if reps == 1:
        flat(Expr(0), n)
    elif reps >= ny // C:  # the broadcast operand repeats down the rows
        for c, nc in k.tiles(ny, C):
            rect((c, c, True), reps, nc, ny)
    else:
        with k.loop(reps) as i:
            flat(i * ny, ny)
    p._dirty = True


def affine(ctx, out, terms, const, r, zp, qmin, qmax):
    """out (int8) = clamp(rne((sum(w * x) + const) * r) + zp, qmin, qmax)."""
    if r < 0:
        terms, const, r = [(x, -w) for x, w in terms], -const, -r
    lo = const + sum(min(-128 * w, 127 * w) for _, w in terms)
    hi = const + sum(max(-128 * w, 127 * w) for _, w in terms)
    if lo < -I32 or hi >= I32:
        raise Decline(f"affine accumulator range [{lo}, {hi}] overflows int32")
    if r == 0 or lo == hi:
        v = min(max(int(rne_div(lo * r.numerator, r.denominator)) + zp, qmin), qmax)
        for part in Flat(ctx, out.size, "i8", out.base).parts(64):
            ctx.p.fill(Flat(ctx, out.size, "i8", out.base).view(part), v)
        return
    top = max(abs(w) for _, w in terms)
    # the constant moves the reachable range, not the multiplier: plan on the shifted accumulator
    pl = plan(lo, hi, r, zp, qmin, qmax, max(1, min(64, 381 // top)))
    if isinstance(pl, One) and abs(pl.m * const + pl.b) < I32:
        elementwise(ctx, out, terms, replace(pl, b=pl.m * const + pl.b))
        return
    acc = Flat(ctx, out.size, "i32")
    elementwise(ctx, acc, terms, One(1, const, 1.0), "i32")
    emit_plan(ctx, pl, acc, Flat(ctx, out.size, "i8", out.base))


def _broadcast(x_shape, y_shape):
    y = list(y_shape)
    while y and y[0] == 1:
        y.pop(0)
    return not y or tuple(y) == tuple(x_shape[len(x_shape) - len(y):])


def affine_map(ctx, op, xs, out):
    a = op.attrs
    w, c, act = [int(v) for v in a["weights"]], int(a["constant"]), a["activation"]
    if len(w) != len(xs) or act not in ("none", "relu") or any(x.dtype != "i8" for x in xs) or \
            out.dtype not in ("i8", "i32") or xs[0].size != out.size or \
            any(not _broadcast(xs[0].shape, y.shape) for y in xs[1:]):
        raise Decline("no lowering for " + describe(op))
    terms = list(zip(xs, w))
    if out.dtype == "i32":
        lo = c + sum(min(-128 * v, 127 * v) for v in w)
        hi = c + sum(max(-128 * v, 127 * v) for v in w)
        if lo < -I32 or hi >= I32:
            raise Decline(f"affine accumulator range [{lo}, {hi}] overflows int32")
        relu = act == "relu" and lo < 0
        _check_i32(a, max(lo, 0) if relu else lo, max(hi, 0) if relu else hi)
        dst = Flat(ctx, out.size, "i32") if relu else out
        elementwise(ctx, dst, terms, One(1, c, 1.0), "i32")
        if relu:
            relu32(ctx, Flat(ctx, out.size, "i32", out.base), dst)
        return
    r, zp, (qmin, qmax) = exact_scale(a), int(a.get("zero_point", 0)), _bounds(a)
    if act == "relu":  # max(acc, 0) * r is a one-sided clamp of the result at the zero point
        if r >= 0:
            qmin = min(max(qmin, zp), max(qmax, qmin))
        else:
            qmax = max(min(qmax, zp), min(qmin, qmax))
    affine(ctx, out, terms, c, r, zp, qmin, qmax)


# ==== RESIDUAL_ADD ==========================================================================================
def _pairs(ls, rs, q=None):
    """(numerators over all int8 pairs, denominator) of x * ls + y * rs, coefficients rounded to 1/q if given."""
    q = q or lcm(ls.denominator, rs.denominator)
    a, b = round(ls * q), round(rs * q)
    dt = np.int64 if (abs(a) + abs(b)) * 256 + q < 2**61 else object
    x = np.arange(-128, 128).astype(dt)
    return (x[:, None] * a + x[None, :] * b).ravel(), q, a, b


def small_weights(ls, rs, top=1016):
    """(w0, w1, scale) with sat8(rne(x * ls + y * rs)) == readout(w0 * x + w1 * y) for every int8 pair, or None."""
    num, q, _, _ = _pairs(ls, rs)
    want = np.clip(rne_div(num, q), -128, 127).astype(np.int64)
    margin = np.abs((2 * num) % (2 * q) - q)
    if margin.dtype == object:
        margin = np.array([float(Fraction(int(v), q)) for v in margin])
    margin = np.where(np.abs(rne_div(num, q)).astype(np.float64) > 130, np.inf, margin.astype(np.float64))
    crit = np.argsort(margin, kind="stable")[:96]
    big = max(abs(ls), abs(rs))
    if not big:
        return 0, 0, 1.0
    D = np.arange(1, max(2, min(20000, int(top / big) + 1)), dtype=np.int64)
    w0 = np.rint(D * float(ls)).astype(np.int64)
    w1 = np.rint(D * float(rs)).astype(np.int64)
    s = (1.0 / D).astype(np.float32)
    x, y = crit // 256 - 128, crit % 256 - 128
    ok = np.ones(len(D), bool)
    for i in range(0, 96, 16):
        v = (w0[:, None] * x[i:i + 16] + w1[:, None] * y[i:i + 16]).astype(np.float32) * s[:, None]
        ok &= (np.clip(np.rint(v), -128, 127) == want[crit[i:i + 16]]).all(1)
    g = np.arange(-128, 128)
    for i in np.flatnonzero(ok)[:64]:
        if (_read((g[:, None] * w0[i] + g[None, :] * w1[i]).ravel(), s[i], 0) == want).all():
            return int(w0[i]), int(w1[i]), float(s[i])
    return None


def store_int(ctx, src: Flat, out):
    """Sign-extend or truncate int32 elements (known to fit) into i16 / i64 storage."""
    rows, n = _tiles(src.n, 64) * 4, src.n
    if out.dtype == "i16":
        t = Flat(ctx, 2 * n, "i8", ctx.k.temp(rows * 32))
        ctx.p.remap(View(t.base, rows, 32, 32), View(src.base, rows, 64, 64), [4 * i + b for i in range(16) for b in (0, 1)])
    else:
        t, sign = Flat(ctx, 8 * n, "i8", ctx.k.temp(rows * 128)), negative(ctx, src)
        lo, hi = np.zeros((64, 128), np.int8), np.zeros((16, 128), np.int8)
        for i in range(16):
            for b in range(4):
                lo[4 * i + b, 8 * i + b] = hi[i, 8 * i + 4 + b] = 1
        ctx.p.matmul(View(t.base, rows, 128, 128), [(View(src.base, rows, 64, 64), ctx.p.const(lo)),
                                                   (View(sign.base, rows, 16, 16), ctx.p.const(hi))])
    d = Flat(ctx, t.n, "i8", out.base)
    for part in d.parts(64):
        ctx.p.copy(d.view(part), t.view(part))


def halves(ctx, dst: Flat, acc: Flat, q):
    """dst (int32) = rne(acc / q), |acc / q| < 8000: acc = 64 * q * h + l, and the even multiple 64 * h of the
    output step does not disturb round-half-even."""
    n = acc.n
    h, l, f = Flat(ctx, n, "i8"), Flat(ctx, n, "i32"), Flat(ctx, n, "i8")
    add_flat(h, [acc], 0, 0, 1 / (64 * q))
    add_flat(l, [acc, wide_linear(ctx, n, [(h, 1, 0, -64 * q)], 0)])
    add_flat(f, [l], 0, 0, 1 / q)
    for part in dst.parts(DIM):
        eye = np.eye(part[2], dtype=np.int8)
        ctx.p.matmul(dst.view(part), [(h.view(part), ctx.p.const(64 * eye)), (f.view(part), ctx.p.const(eye))])


def residual_add(ctx, op, x, y, out):
    a = op.attrs
    ep = list(a.get("epilogue", []))
    if x.dtype != "i8" or y.dtype != "i8" or ep not in ([], ["relu"]) or not (x.size == y.size == out.size) or \
            out.dtype not in ("i8", "i16", "i32", "i64"):
        raise Decline("no lowering for " + describe(op))
    ls, rs = (exact_scale({k: a[k]}, k) for k in ("lhs_scale", "rhs_scale"))
    n, act = out.size, int(bool(ep))
    if out.dtype == "i8":
        w = small_weights(ls, rs)
        if w:
            elementwise(ctx, out, [(x, w[0]), (y, w[1])], One(1, 0, w[2], act))
            return
        parts, c, s = _wide_pair(ctx, x, y, n, ls, rs, True)
        add_flat(Flat(ctx, n, "i8", out.base), parts, c, act, s)
        return
    top = 128 * (abs(ls) + abs(rs))
    if top >= (32767 if out.dtype == "i16" else 2**31 - 1):
        raise Decline("no lowering for a saturating wide " + describe(op))
    wide = Flat(ctx, n, "i32", out.base if out.dtype == "i32" and not act else None)
    q = lcm(ls.denominator, rs.denominator)
    if q == 1:
        elementwise(ctx, wide, [(x, int(ls)), (y, int(rs))], RAW, "i32")
    elif max(abs(ls), abs(rs)) * q <= 1016 and top < 8000:
        acc = Flat(ctx, n, "i32")
        elementwise(ctx, acc, [(x, int(ls * q)), (y, int(rs * q))], RAW, "i32")
        halves(ctx, wide, acc, q)
    else:
        i0, i1 = 2 * round(ls / 2), 2 * round(rs / 2)  # even integer parts keep the parity of the rounded rest
        parts, c, s = _wide_pair(ctx, x, y, n, ls - i0, rs - i1, False)
        t = Flat(ctx, n, "i32")
        add_flat(t, parts, c)
        if s != 1:
            u, t = t, Flat(ctx, n, "i32")
            halves(ctx, t, u, round(1 / s))
        g = wide_linear(ctx, n, [(_padded(ctx, v, n), 1, 0, i) for v, i in ((x, i0), (y, i1)) if i], 0) \
            if i0 or i1 else None
        add_flat(wide, [t] + ([g] if g else []))
    if act:
        r = Flat(ctx, n, "i32", out.base if out.dtype == "i32" else None)
        relu32(ctx, r, wide)
        wide = r
    if out.dtype in ("i16", "i64"):
        store_int(ctx, wide, out)


def _wide_pair(ctx, x, y, n, ls, rs, clip):
    """Result terms of rne(x * ls + y * rs) from an estimate and its exact residual."""
    num, q, _, _ = _pairs(ls, rs)
    lim = (lambda v: np.clip(v, -128, 127)) if clip else (lambda v: v)
    want = lim(rne_div(num, q))
    # a common denominator at which both coefficients are nearly integers; an output step must fit int32
    d = np.random.default_rng(0).integers(2**28, 2**30, 1 << 18)
    err = sum(np.abs(d * float(c) - np.rint(d * float(c))) for c in (ls, rs))
    for q in [2**k for k in range(4, 31)] + [int(v) for v in d[np.argsort(err, kind="stable")[:16]]]:
        v, q, a, b = _pairs(ls, rs, q)
        got = rne_div(v, q)
        if (lim(got) == want).all():
            break
    else:
        raise Decline(f"no fixed-point form of scales {float(ls)} {float(rs)}")
    ties = bool(((2 * v - q) % (2 * q) == 0).any())
    top = max(abs(ls), abs(rs))
    if top > 16:
        raise Decline(f"no exact form of scales {float(ls)} {float(rs)}")
    D = 256
    while top * D * 2 <= 381 and D < 2**20:
        D *= 2
    w0, w1 = round(ls * D), round(rs * D)
    est = Flat(ctx, n, "i32")
    elementwise(ctx, est, [(x, w0), (y, w1)], RAW, "i32")
    e = 128 * (abs(w0) + abs(w1))
    pad = [_padded(ctx, t, n) for t in (x, y)]
    return residual_round(ctx, n, est, Fraction(1, D), [(pad[0], 1, 0, a), (pad[1], 1, 0, b)], 0, q, 0, ties, -e, e)


def _padded(ctx, t, n):
    """A copy in padded storage, so whole-row passes stay in bounds."""
    if n % 64 == 0:
        return Flat(ctx, n, "i8", t.base)
    f, s = Flat(ctx, n, "i8"), Flat(ctx, n, "i8", t.base)
    for part in s.parts(64):
        ctx.p.copy(f.view(part), s.view(part))
    return f


# ==== BIAS_ADD ==============================================================================================
def bias_add(ctx, op, src, bias, out):
    N = src.shape[-1] if src.shape else 1
    if {src.dtype, bias.dtype, out.dtype} != {"i32"} or bias.size not in (1, N) or src.size != out.size or \
            [e for e in op.attrs.get("epilogue", []) if e not in ("bias_add", "bias")]:
        raise Decline("no lowering for " + describe(op))
    if bias.size != N:
        raise Decline(f"bias of {bias.size} elements for rows of {N}")
    ctx.p.accumulate(out.view(N), [src.view(N), View(bias.base, src.size // N, N, 0, "i32")])


def lower(ctx, op, operands, out):
    if 0 in out.shape:
        return
    if op.name == "window_sum":
        window_sum(ctx, op, operands[0], out)
    elif op.name == "affine_map":
        affine_map(ctx, op, operands, out)
    elif op.name == "residual_add":
        residual_add(ctx, op, *operands, out)
    elif op.name == "bias_add":
        bias_add(ctx, op, *operands, out)
    else:
        raise Decline("no lowering for " + describe(op))
