"""Integer sums over windows: pools, means, sums, pool transposes, col2im, prefix sums.

Every mode is a separable linear map of int8 sources into int32 accumulators,

    Y[o0, o1, ..] = sum over s0 in window0(o0), s1 in window1(o1), ..  weight * X[s0, s1, ..]

An `Axis` holds one factor: its output extent and destination stride plus, per output, the source offsets
and positive integer weights it sums. One identity axis (each output reads one source element) becomes the
"vector" dimension of the mesh; all the other axes together form a literal integer matrix M:

  left   the vector axis is contiguous in memory:  C[out, lane] = M[out, k] @ B[k = source row, lane]
  right  the summed axis is contiguous in memory:  C[v, out]    = A[v, k = source lane] @ M[k, out]

Outputs are tiled in boxes. Runs of boxes with the same relative windows become one loop, so padding,
clipping, unequal windows and dilation only add literal matrices, never host work. Unequal divisors inside a
store are folded into M (L / count, L = lcm) so that every output still has one exact readout.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from math import gcd

import numpy as np

from ..devir import DIM, GARBAGE, Aff, Cmd, Loop, acc, aff, sp, tiles
from ..exact_scale import find_readout
from ..program import Decline, prod, row_major
from ..registry import lowers

LIT_ROW = 8192               # scratchpad: sources below, literal matrices above
MAX_LITS = 448               # 16x16 literal matrices resident at once
SRC_ROWS = LIT_ROW
MAX_STATIC = 24000           # emitted commands of one operation
MAX_FLAT = 4096              # commands of a fully unrolled operation
MAX_GAIN = 16


class _NotExact(Exception):
    pass


@dataclass
class Axis:
    n: int                   # outputs along this axis
    ds: int                  # destination stride, elements
    ss: int | None = None    # identity axis: source stride (elements)
    win: list | None = None  # otherwise per output (offsets, weights, divisor)
    red: tuple | None = None  # n == 1 and one arithmetic progression of sources: (count, stride)

    def out(self, o):
        return ((o * self.ss,), (1,), 1) if self.win is None else self.win[o]


def _unique_step(offs):
    if len(offs) == 1:
        return 1
    d = offs[1] - offs[0]
    return d if d > 0 and all(b - a == d for a, b in zip(offs, offs[1:])) else None


def normalize(axes):
    """-> (axes, source offset, common divisor): unit axes dropped, compatible neighbours merged."""
    base, den, ident, wins, reds = 0, 1, [], [], []
    for a in axes:
        if a.win is not None:
            counts = {c for _, _, c in a.win}
            if len(counts) == 1:
                den *= counts.pop()
                a = Axis(a.n, a.ds, win=[(o, w, 1) for o, w, _ in a.win])
            first = a.win[0]
            if all(c == 1 and w == (1,) for _, w, c in a.win):
                step = a.win[1][0][0] - first[0][0] if a.n > 1 else 0
                if step >= 0 and all(o[0] == first[0][0] + i * step for i, (o, _, _) in enumerate(a.win)):
                    base += first[0][0]
                    a = Axis(a.n, a.ds, ss=step)
            elif a.n == 1 and first[2] == 1 and first[0] and set(first[1]) == {1} and _unique_step(first[0]):
                base += first[0][0]
                a = Axis(1, 0, win=a.win, red=(len(first[0]), _unique_step(first[0])))
        if a.win is None:
            if a.n > 1:
                ident.append(a)
        else:
            (reds if a.red else wins).append(a)
    ident.sort(key=lambda a: (a.ds, a.ss))
    merged = []
    for a in ident:
        b = merged[-1] if merged else None
        if b and a.ss == b.n * b.ss and a.ds == b.n * b.ds:
            merged[-1] = Axis(a.n * b.n, b.ds, ss=b.ss)
        else:
            merged.append(a)
    summed = []
    for a in sorted(reds, key=lambda a: a.red[1]):
        n, s = a.red
        if summed and s == summed[-1][0] * summed[-1][1]:
            summed[-1] = (summed[-1][0] * n, summed[-1][1])
        else:
            summed.append((n, s))
    return merged + wins + [Axis(1, 0, win=[], red=r) for r in summed], base, den


@dataclass
class Seg:
    """`count` boxes of `size` outputs, `ostep` outputs apart, reading the same offsets relative to `src`."""
    o0: int
    count: int
    size: int
    src: int
    step: int
    outs: list               # per output (relative offsets, weights, divisor)
    ostep: int = 0


def _segments(a: Axis, box: int) -> list[Seg]:
    if a.win is None:
        return [Seg(o0, c, size, o0 * a.ss, box * a.ss, [((i * a.ss,), (1,), 1) for i in range(size)], box)
                for o0, c, size in tiles(a.n, box)]
    boxes, kinds = [], {}
    for o0 in range(0, a.n, box):
        w = a.win[o0:o0 + box]
        lo = min((min(o) for o, _, _ in w if o), default=0)
        rel = [(tuple(x - lo for x in o), wt, c) for o, wt, c in w]
        boxes.append((o0, lo, rel, kinds.setdefault(tuple(rel), len(kinds))))

    def runs(q):
        """Loops over every q-th box, one family per phase."""
        out = []
        for phase in range(q):
            s = kind = None
            for o0, lo, rel, kd in boxes[phase::q]:
                if s and kd == kind and lo >= s.src and (s.count == 1 or lo - s.src == s.count * s.step):
                    s.step = lo - s.src if s.count == 1 else s.step
                    s.count += 1
                else:
                    s, kind = Seg(o0, 1, len(rel), lo, 0, rel, q * box), kd
                    out.append(s)
        return out
    return min((runs(q) for q in range(1, max(1, min(32, len(boxes) // 2)) + 1)), key=len)


def _period(a: Axis) -> int:
    """Smallest number of outputs after which the windows repeat (interior), 1 when unknown."""
    if a.win is None or a.n < 4:
        return 1
    starts = [o[0] if o else None for o, _, _ in a.win]
    lens = [len(o) for o, _, _ in a.win]
    for p in range(1, DIM + 1):
        if a.n >= 2 * p and None not in starts:
            d = {starts[i + p] - starts[i] for i in range(a.n - p)}
            if len(d) == 1 and lens[p:] == lens[:-p]:
                return p
    return 1


@dataclass
class Part:
    """One slice of the summed sources of a box: loops over source chunks, loads, matrix passes."""
    loops: list              # (count, source step)
    src: int
    units: list              # sources in scratchpad order: offsets of 16-lane segments (right) or rows (left)
    lens: list               # right: used lanes of every segment
    passes: list             # per store block: [(first unit, k, literal id)]
    stride: int = 0          # left: DRAM stride between loaded rows
    direct: bool = False     # left: sources are the outputs, load them straight into the accumulator
    rows: int | None = None  # vector rows of this slice when fewer than the box has


@dataclass
class Box:
    segs: tuple
    blocks: list             # (destination offset, outputs)
    reads: list              # per block (scale, relu, bias) or None (raw int32)
    parts: list = field(default_factory=list)
    lits: set = field(default_factory=set)


class _Linear:
    """Plan and emit one linear map. `quant` = None (int32 sums) or (num, den, zero_point, qmin, qmax)."""

    def __init__(self, k, src, axes, dst, quant, max_block):
        self.k, self.src, self.dst, self.quant = k, src, dst, quant
        self.elem = 4 if quant is None else 1
        self.max_block = max_block
        ident = [a for a in axes if a.win is None]
        lanes = [a for a in ident if a.ss == 1 and a.ds == 1]
        self.left = bool(lanes)
        if lanes:
            self.v = lanes[0]
        else:
            self.v = max(ident, key=lambda a: a.n) if ident else Axis(1, 1, ss=1)
        self.sums = sorted((a.red for a in axes if a.red), key=lambda r: r[1])
        self.terms = prod(n for n, _ in self.sums)
        self.spread = None
        longest = max(self.sums, default=(0, 0))
        if longest[0] >= 512 and prod(a.n for a in axes) <= DIM:
            # Few outputs: sum 16 stretches of the longest axis side by side, then add the 16 partial rows.
            n, s = longest
            m = n // (DIM * DIM) * DIM
            self.left, self.v, self.spread = False, Axis(DIM, 0, ss=m * s), self.sums.index(longest)
            self.sums[self.spread] = (m, s)
            self.rest = n - m * DIM
        rest = [a for a in axes if a is not self.v]
        self.axes = sorted((a for a in rest if not a.red), key=lambda a: -a.ds)
        self.lits, self.lit_ids = [], {}
        self.store_step()

    def store_step(self):
        """Outputs of one store block: a uniform destination run of at most 16."""
        self.box, chain = [1] * len(self.axes), 1
        self.ds0 = 1 if not self.left else next((a.ds for a in reversed(self.axes) if a.n > 1), 1)
        self.block = 1
        for i in reversed(range(len(self.axes))):
            a = self.axes[i]
            if a.n == 1:
                continue
            if a.ds != self.block * self.ds0:
                break
            if self.block * a.n <= self.max_block:
                self.box[i] = a.n
                self.block *= a.n
                continue
            b = self.max_block // self.block
            p = _period(a)
            b = max(1, b // p * p if p <= b else b)
            self.box[i] = b * (1 if self.left else min(4, -(-a.n // b)))
            self.block *= b
            break

    # ---- planning --------------------------------------------------------------------------------
    def literal(self, m) -> int:
        full = np.zeros((DIM, DIM), np.int8)
        full[:m.shape[0], :m.shape[1]] = m
        key = full.tobytes()
        if key not in self.lit_ids:
            self.lit_ids[key] = len(self.lits)
            self.lits.append(full)
        return self.lit_ids[key]

    def readout(self, outs, weight):
        """Multiplier of every output and the shared (scale, relu, bias) of a store block."""
        if self.quant is None:
            if any(c != 1 for _, _, c in outs):
                raise Decline("a raw int32 window sum has no divisor", "window_sum")
            return [1] * len(outs), None
        if self.quant[0] == "f32":
            if any(c != 1 for _, _, c in outs):
                raise Decline("a binary32 readout applies one multiplier without divisors", "window_sum")
            return [1] * len(outs), self.quant[1:]
        num, den, zp, qmin, qmax = self.quant
        dens, domains = [], set()
        for _, w, c in outs:
            total, d = int(w.sum()) * weight, den * c
            dens.append(d)
            domains.add((-128 * total, 127 * total, d))
        r = find_readout(tuple(sorted(domains)), num, zp, qmin, qmax, MAX_GAIN)
        if r is None:
            raise _NotExact
        L, scale, bias, relu = r
        mult = [L // d for d in dens]
        if max(m * int(w.max(initial=0)) for m, (_, w, _) in zip(mult, outs)) > 127 * 8:
            raise _NotExact
        return mult, (scale, relu, bias)

    def plan(self) -> list[Box]:
        plans = [_segments(a, b) for a, b in zip(self.axes, self.box)]
        boxes = []
        for segs in product(*plans):
            outs = []
            for combo in product(*(s.outs for s in segs)):
                offs, wts, cnt = np.zeros(1, np.int64), np.ones(1, np.int64), 1
                for o, w, c in combo:
                    offs = np.add.outer(offs, np.array(o, np.int64)).ravel()
                    wts = np.multiply.outer(wts, np.array(w, np.int64)).ravel()
                    cnt *= c
                outs.append((offs, wts, cnt))
            groups = [outs[i:i + self.block] for i in range(0, len(outs), self.block)]
            box = Box(segs, [(i * self.block * self.ds0, len(g)) for i, g in enumerate(groups)], [])
            mults = []
            for g in groups:
                m, r = self.readout(g, self.terms)
                mults.append(m)
                box.reads.append(r)
            needed = [o for o, _, _ in outs if len(o)]
            rows = len(np.unique(np.concatenate(needed))) if needed else 1
            chunks = list(product(*self.chunks(rows)))
            once = len(chunks) == 1 and all(c == 1 for _, c, _ in chunks[0])
            for chunk in chunks:
                box.parts.append(self.part(groups, mults, chunk, box, once and self.spread is None))
            if self.spread is not None and self.rest:
                pieces = self.chunks(rows)
                pieces[self.spread] = [(self.sums[self.spread][0] * DIM, 1, self.rest)]
                for chunk in product(*pieces):
                    box.parts.append(self.part(groups, mults, chunk, box, False))
                    box.parts[-1].rows = 1
            boxes.append(box)
        return boxes

    def chunks(self, rows):
        """Bounded pieces of the completely summed axes: per axis [(start, count, size)]."""
        budget = max(1, (256 if self.left else 64) // rows)
        out = []
        for n, s in self.sums:
            unit = DIM if (s == 1 and not self.left) else 1
            q = budget * unit
            q = min(n, q // DIM * DIM if q >= DIM else q)
            budget = max(1, budget // -(-q // unit))
            out.append(tiles(n, q))
        return out

    def part(self, groups, mults, chunk, box, once) -> Part:
        extra, src, loops = np.zeros(1, np.int64), 0, []
        for (start, count, size), (_, s) in zip(chunk, self.sums):
            extra = np.add.outer(extra, np.arange(size, dtype=np.int64) * s).ravel()
            src += start * s
            loops.append((count, size * s))
        full = [[(np.add.outer(o, extra).ravel(), np.repeat(w * m, len(extra))) for (o, w, _), m in zip(g, ms)]
                for g, ms in zip(groups, mults)]
        needed = [o for g in full for o, _ in g if len(o)]
        need = np.unique(np.concatenate(needed)) if needed else np.zeros(0, np.int64)
        p = Part(loops, src, [], [], [])
        if self.left:
            p.units = need.tolist()
            if len(need) > 1:
                p.stride = Counter(np.diff(need).tolist()).most_common(1)[0][0]
        else:
            i = 0
            while i < len(need):
                j = int(np.searchsorted(need, need[i] + DIM))
                p.units.append(int(need[i]))
                p.lens.append(int(need[j - 1] - need[i]) + 1)
                i = j
        lanes = 1 if not self.left else -(-min(self.v.n, 64) // DIM)
        if len(p.units) * (lanes if self.left else DIM) > SRC_ROWS:
            raise Decline("window too large for the scratchpad", "window_sum")
        units = np.array(p.units, np.int64)
        for g in full:
            nout = len(g)
            u = np.concatenate([np.searchsorted(units, o, "right") - 1 for o, _ in g])
            w = np.concatenate([w for _, w in g])
            j = np.concatenate([np.full(len(o), i) for i, (o, _) in enumerate(g)])
            todo = []
            if self.left:
                first, rows = 0, np.unique(u)
                while first < len(rows):
                    r0 = int(rows[first])
                    last = int(np.searchsorted(rows, r0 + DIM))
                    sel = (u >= r0) & (u < r0 + DIM)
                    m = np.zeros((nout, DIM), np.int64)
                    np.add.at(m, (j[sel], u[sel] - r0), w[sel])
                    todo.append((r0, int(rows[last - 1]) - r0 + 1, m))
                    first = last
            else:
                o = np.concatenate([o for o, _ in g]) - units[u] if len(u) else u
                for s in np.unique(u).tolist():
                    sel = u == s
                    m = np.zeros((DIM, nout), np.int64)
                    np.add.at(m, (o[sel], j[sel]), w[sel])
                    todo.append((s, p.lens[s], m))
            passes = []
            if (self.left and once and len(groups) == 1 and len(todo) == 1 and len(p.units) == nout
                    and np.array_equal(todo[0][2], np.eye(nout, DIM, dtype=np.int64))
                    and not (box.reads[0] and box.reads[0][2])):
                p.direct = True
            else:
                for s, kn, m in todo:
                    while m.any():
                        d = np.minimum(m, 127)
                        lit = self.literal(d)
                        box.lits.add(lit)
                        passes.append((s, kn, lit))
                        m = m - d
            p.passes.append(passes)
        return p

    # ---- emission --------------------------------------------------------------------------------
    def load_literals(self, ids):
        order = {lit: i for i, lit in enumerate(sorted(ids))}
        if not order:
            return order
        lits = [self.lits[i] for i in order]
        blob = np.zeros((-(-len(lits) // 4), DIM, 4, DIM), np.int8)
        for i, m in enumerate(lits):
            blob[i // 4, :, i % 4] = m
        buf = self.k.const(blob.tobytes(), "weights")
        self.k.config_ld(4 * DIM, id=1)
        for g in range(len(blob)):
            self.k.mvin(buf.at(g * 4 * DIM * DIM), sp(LIT_ROW + g * 4 * DIM), DIM * min(4, len(lits) - 4 * g), DIM, id=1)
        return order

    def emit(self, boxes, reload):
        """reload: literal rows may already have been loaded (and partly unread) by an earlier pass."""
        bank, banks = set(), []
        for b in boxes:
            if len(b.lits) > MAX_LITS:
                raise Decline("window needs too many distinct weight matrices", "window_sum")
            if not banks or len(bank | b.lits) > MAX_LITS:
                bank = set()
                banks.append((bank, []))
            bank |= b.lits
            banks[-1][1].append(b)
        for i, (lits, members) in enumerate(banks):
            if lits and (i or reload):
                self.k.fence()
            where = self.load_literals(lits)
            for b in members:
                self.emit_box(b, where)

    def nest(self, counts, body, got=()):
        if not counts:
            return body(got)
        with self.k.loop(counts[0]) as v:
            self.nest(counts[1:], body, got + (v,))

    def emit_box(self, b: Box, where):
        k, v, e = self.k, self.v, self.elem
        width = 4 * DIM if self.left else DIM
        nblk = len(b.blocks)
        stores = {None if r is None else r[:2] for r in b.reads}
        loads = {p.stride if self.left else v.ss for p in b.parts}
        fill = (len(b.parts) > 1 or any(c > 1 for c, _ in b.parts[0].loops)
                or any(r and r[2] for r in b.reads) or any(not x for x in b.parts[0].passes))
        fill = (fill or self.spread is not None) and not b.parts[0].direct

        def config_store(r):
            stride = (self.ds0 if self.left else v.ds) * e
            k.config_st(stride, act=int(bool(r and r[1])), scale=r[0] if r else 1.0)

        def config_load(p):
            if p.direct:
                k.config_ld(p.stride, shrink=True)
            else:
                k.config_ld(p.stride if self.left else v.ss, block_stride=len(p.units) if self.left else DIM)

        for v0, vcount, vn in tiles(v.n, width):
            if len(stores) == 1:
                config_store(next(iter(stores)))
            if len(b.parts) == 1:
                config_load(b.parts[0])
            nv = -(-vn // DIM)  # 16-lane slices of the vector axis (left)

            def body(it):
                src, dst = self.src + v0 * v.ss, self.dst + v0 * v.ds * e
                for s, a, i in zip(b.segs, self.axes, it):
                    src = src + s.src + aff(i) * s.step
                    dst = dst + (s.o0 * a.ds + aff(i) * (s.ostep * a.ds)) * e
                src, dst = src + aff(it[-1]) * (width * v.ss), dst + aff(it[-1]) * (width * v.ds * e)
                if fill:
                    self.fill(b, vn)
                for p in b.parts:
                    if len(b.parts) > 1:
                        config_load(p)
                    self.nest([c for c, _ in p.loops], lambda c, p=p: self.emit_part(
                        p, sum((aff(x) * s for x, (_, s) in zip(c, p.loops)), src + p.src), b, vn, where, fill))
                if self.spread is not None:
                    self.gather(b)
                for i, (off, n) in enumerate(b.blocks):
                    if len(stores) > 1 or self.spread is not None:
                        config_store(b.reads[i] and b.reads[i][:2])
                    full = b.reads[i] is None
                    if self.left:
                        for j in range(nv):
                            k.mvout(dst + (off + j * DIM) * e, acc((i * nv + j) * DIM, full=full), min(DIM, vn - j * DIM), n)
                    else:
                        k.mvout(dst + off * e, acc(i * DIM, full=full), n, vn if self.spread is None else 1)
            self.nest([s.count for s in b.segs] + [vcount], body)
        assert nblk * (4 if self.left else 1) * DIM <= 1024

    def fill(self, b, vn):
        """Initial accumulator contents: zero, or the integer image of the output zero point."""
        k = self.k
        k.config_ld(0, id=2)
        for i, (_, n) in enumerate(b.blocks):
            bias = b.reads[i][2] if b.reads[i] else 0
            cols, rows = (vn, n) if self.left else (n, vn)
            data = k.const(np.full(4 * DIM, bias, "<i4").tobytes(), "init").at(0) if bias else 0
            at = i * -(-cols // DIM) * DIM
            if bias and self.spread is not None:  # the partial rows are added up: seed one of them
                k.mvin(0, acc(at + 1), cols, rows - 1, id=2)
                rows = 1
            k.mvin(data, acc(at), cols, rows, id=2)

    def gather(self, b):
        """Add the 16 partial rows of every block into its first row by int32 round trips."""
        k = self.k
        tmp = k.temp(len(b.blocks) * DIM * 4 * DIM, "partial")
        k.config_st(4 * DIM)
        k.config_ld(4 * DIM, id=2)
        half = DIM // 2
        while half:
            for i, (_, n) in enumerate(b.blocks):
                k.mvout(tmp.at(i * DIM * 4 * DIM), acc(i * DIM + half, full=True), n, half)
            k.fence()
            for i, (_, n) in enumerate(b.blocks):
                k.mvin(tmp.at(i * DIM * 4 * DIM), acc(i * DIM, accumulate=True), n, half, id=2)
            k.fence()   # the next round stores over the bytes these loads read
            half //= 2

    def emit_part(self, p, src, b, vn, where, accumulate):
        k, vn = self.k, p.rows or vn
        if self.left:
            nv, i, u = -(-vn // DIM), 0, p.units
            while i < len(u):
                n = 1
                while n < DIM and i + n < len(u) and u[i + n] - u[i + n - 1] == p.stride:
                    n += 1
                k.mvin(src + u[i], acc(i) if p.direct else sp(i), vn, n)
                i += n
            for i, passes in enumerate(p.passes):
                for q, (s, kn, lit) in enumerate(passes):
                    for j in range(nv):
                        lanes, rows = min(DIM, vn - j * DIM), b.blocks[i][1]
                        k.preload(sp(j * len(u) + s), acc((i * nv + j) * DIM, accumulate or q > 0), lanes, kn, lanes, rows)
                        k.compute(sp(LIT_ROW + where[lit] * DIM), kn, rows, GARBAGE, lanes, rows)
            return
        i, u = 0, p.units
        while i < len(u):
            n = 1
            while n < 4 and i + n < len(u) and u[i + n] == u[i + n - 1] + DIM:
                n += 1
            k.mvin(src + u[i], sp(i * DIM), (n - 1) * DIM + p.lens[i + n - 1], vn)
            i += n
        for i, passes in enumerate(p.passes):
            n = b.blocks[i][1]
            for q, (s, kn, lit) in enumerate(passes):
                k.preload(sp(LIT_ROW + where[lit] * DIM), acc(i * DIM, accumulate or q > 0), n, kn, n, vn)
                k.compute(sp(s * DIM), kn, vn, GARBAGE, n, vn)


def _host_ops(nodes, limit=256) -> int:
    """Upper estimate of loop and address arithmetic of an emitted nest."""
    def count(ns):
        return sum(n.var.count * count(n.body) if isinstance(n, Loop) else 1 for n in ns)
    total = 0
    for n in nodes:
        if isinstance(n, Loop) and count([n]) > limit:
            total += n.var.count * (2 + _host_ops(n.body, limit) + 2 * sum(
                isinstance(c, Cmd) and bool(c.rs1.terms) for c in n.body))
    return total


def _flatten(nodes, env):
    def sub(a):
        if not isinstance(a, Aff):
            return a
        return Aff(a.const + sum(env[v.id] * c for v, c in a.terms), (), a.base)
    for n in nodes:
        if isinstance(n, Loop):
            for i in range(n.var.count):
                yield from _flatten(n.body, {**env, n.var.id: i})
        elif isinstance(n, Cmd):
            yield Cmd(n.funct, sub(n.rs1), sub(n.rs2), n.note)
        else:
            yield n


def _bounded(k, start, outputs):
    """Few outputs cannot pay for loop control: unroll such a nest while it stays small."""
    cur = k._stack[-1]
    new = cur[start:]
    static = sum(1 for _ in k.walk(new))
    if static > MAX_STATIC:
        raise Decline("window geometry needs too many distinct commands", "window_sum")
    if len(k._stack) == 1 and _host_ops(new) > outputs // 2 and k.dynamic_count(new) <= MAX_FLAT:
        cur[start:] = _flatten(new, {})


def emit_linear(k, src, axes, dst, quant=None):
    """Emit Y = quant(linear map of int8 X). quant: None for int32 sums, (num, den, zp, qmin, qmax) for the exact
    rational requantization, or ("f32", scale, relu, seed) for the declared binary32 readout itself."""
    outputs = prod(a.n for a in axes)
    axes, base, den = normalize(axes)
    src, dst = aff(src) + base, aff(dst)
    if quant is None or quant[0] == "f32":
        if den != 1:
            raise Decline("a raw int32 window sum has no divisor", "window_sum")
    else:
        g = gcd(quant[0], quant[1] * den)
        quant = (quant[0] // g, quant[1] * den // g) + tuple(quant[2:])
    start = len(k._stack[-1])
    for i, (piece_src, piece_axes, piece_dst) in enumerate(_slices(src, axes, dst, 4 if quant is None else 1)):
        for max_block in (DIM, 1):
            try:
                m = _Linear(k, piece_src, piece_axes, piece_dst, quant, max_block)
                boxes = m.plan()
                break
            except _NotExact:
                continue
        else:
            raise Decline("no binary32 readout multiplier equals the exact rational requantization", "window_sum")
        m.emit(boxes, i > 0 or len(k._stack) > 1)
    _bounded(k, start, outputs)


def _slices(src, axes, dst, elem):
    """Fold a long contiguous vector axis into rows when no other axis fills the store rows."""
    lanes = [a for a in axes if a.win is None and a.ss == 1 and a.ds == 1]
    rest = [a for a in axes if not (lanes and a is lanes[0])]
    inner = min((a for a in rest if a.n > 1), key=lambda a: a.ds, default=None)
    if not lanes or lanes[0].n <= DIM or (inner and inner.n >= 8):
        return [(src, axes, dst)]
    n = lanes[0].n
    terms = prod(a.red[0] if a.red else max(len(o) for o, _, _ in a.win) for a in rest if a.win is not None)
    steps = [a.red[1] if a.red else a.ss for a in rest if a.red or a.win is None]
    up = lambda x, y: -(-x // y)

    def cost(w):
        """Commands of whole rows of w lanes plus the remaining lanes; w == 0 keeps one row."""
        if not w:
            return up(terms, DIM) * (up(n, 64) + 2 * up(n, DIM)) + up(n, DIM)
        rows, seamless = n // w, n % w == 0 and steps and min(steps) == n
        loads = up(terms * rows, DIM) if seamless else terms * up(rows, DIM)
        c = loads + 2 * up(terms * rows, DIM) * (w // DIM) * (terms > 1) + up(rows, DIM) * (w // DIM)
        return c + (up(terms, DIM) * (1 + 2 * up(n % w, DIM)) + up(n % w, DIM) if n % w else 0)
    w = min((w for w in (0, 64, 32, 16) if n // max(w, 1) > 1), key=cost)
    if not w:
        return [(src, axes, dst)]
    out = [(src, rest + [Axis(n // w, w, ss=w), Axis(w, 1, ss=1)], dst)]
    if n % w:
        cut = n - n % w
        out.append((src + cut, rest + ([Axis(n % w, 1, ss=1)] if n % w > 1 else []), dst + cut * elem))
    return out


# ---- reusable sums ---------------------------------------------------------------------------------
def _reduce_axes(shape, src_strides, dims, dst_strides):
    axes = []
    for d, n in enumerate(shape):
        if d in dims:
            axes.append(Axis(1, 0, win=[(tuple(i * src_strides[d] for i in range(n)), (1,) * n, 1)]))
        else:
            axes.append(Axis(n, dst_strides[d], ss=src_strides[d]))
    return axes


def emit_reduce_sum(cx, src, shape, src_strides, dims, dst, dst_strides=None):
    """int8 -> int32 sum over `dims`. Strides are bytes, one per source dimension; `dst_strides` entries of
    reduced dimensions are ignored (default: row-major over the kept ones). `src`/`dst` may be loop affine."""
    dims = {d % len(shape) for d in dims}
    if dst_strides is None:
        dst_strides = [4 * s for s in row_major([1 if d in dims else n for d, n in enumerate(shape)])]
    if any(s % 4 for d, s in enumerate(dst_strides) if d not in dims):
        raise ValueError("int32 destination strides must be multiples of four bytes")
    emit_linear(cx.k, src, _reduce_axes(shape, src_strides, dims, [s // 4 for s in dst_strides]), dst)


def emit_prefix_sum(cx, src, shape, axis, dst):
    """int8 -> int32 inclusive prefix sum along `axis` of a row-major array.

    The accumulator block holds the running sum: it is completed to the prefixes of 16 positions by a
    triangular matrix, stored, then topped up by the complementary triangle."""
    k, axis = cx.k, axis % len(shape)
    src, dst = aff(src), aff(dst)
    pre, n, post = prod(shape[:axis]), shape[axis], prod(shape[axis + 1:])
    if n <= DIM:  # short: one literal triangle, merged with the neighbouring axes
        win = [(tuple(i * post for i in range(o + 1)), (1,) * (o + 1), 1) for o in range(n)]
        emit_linear(k, src, [Axis(pre, n * post, ss=n * post), Axis(n, post, win=win), Axis(post, 1, ss=1)], dst)
        return
    left = post > 1
    start = len(k._stack[-1])
    tri = np.tril(np.ones((DIM, DIM), np.int8))
    m = tri if left else tri.T
    lits = k.const(np.hstack([m, 1 - m]).tobytes(), "prefix")
    k.config_ld(2 * DIM, id=1)
    k.mvin(lits.at(0), sp(LIT_ROW), 2 * DIM, DIM, id=1)
    whole, tail = divmod(n, DIM)

    def step(at, out, rows, lanes, first, last):
        """at/out: byte addresses of this 16-position block. rows x lanes: the vector axis tile."""
        nv = -(-lanes // DIM)
        k.mvin(at, sp(0), lanes, rows)
        for half in range(1 if last else 2):
            for j in range(nv):
                c = min(DIM, lanes - j * DIM)
                where = acc(j * DIM, half > 0 or not first)
                if left:
                    k.preload(sp(j * DIM), where, c, rows, c, rows)
                    k.compute(sp(LIT_ROW + half * DIM), rows, rows, GARBAGE, c, rows)
                else:
                    k.preload(sp(LIT_ROW + half * DIM), where, c, c, c, rows)
                    k.compute(sp(0), c, rows, GARBAGE, c, rows)
            if half == 0:
                for j in range(nv):
                    c = min(DIM, lanes - j * DIM)
                    k.mvout(out + j * DIM * 4, acc(j * DIM, full=True), c, rows)

    row = post if left else n
    k.config_ld(row)
    k.config_st(row * 4)
    outer, vec, width = (pre, post, 4 * DIM) if left else (1, pre, DIM)
    with k.loop(outer) as o:
        for v0, vc, vn in tiles(vec, width):
            with k.loop(vc) as v:
                off = aff(o) * (n * post) + (aff(v) * width + v0) * (1 if left else n)
                move = DIM * (post if left else 1)

                def block(i, size, first, last):
                    at = off + aff(i) * move
                    r, c = (size, vn) if left else (vn, size)
                    step(src + at, dst + at * 4, r, c, first, last)
                # A shorter last block uses only the first rows (lanes) of the running block.
                block(0, DIM, True, whole == 1 and not tail)
                middle = whole - 1 if tail else whole - 2
                if middle > 0:
                    with k.loop(middle) as i:
                        block(aff(i) + 1, DIM, False, False)
                if whole > 1 and not tail:
                    block(whole - 1, DIM, False, True)
                if tail:
                    block(whole, tail, False, True)
    _bounded(k, start, prod(shape))


# ---- WINDOW_SUM ------------------------------------------------------------------------------------
def _pool_windows(size, kernel, stride, pad, ceil_mode, dilation=1):
    """torch average-pool windows of one axis: [(first, last + 1, padded size)]."""
    if kernel < 1 or stride < 1 or pad < 0 or 2 * pad > kernel:
        raise Decline("window geometry outside the pooling definition", "window_sum")
    kernel = dilation * (kernel - 1) + 1
    room = size + 2 * pad - kernel
    n = (room + (stride - 1 if ceil_mode else 0)) // stride + 1
    if ceil_mode and (n - 1) * stride >= size + pad:
        n -= 1
    if room < 0 and not ceil_mode or n < 1:
        raise Decline("window larger than its padded input", "window_sum")
    out = []
    for o in range(n):
        lo = o * stride - pad
        hi = min(lo + kernel, size + pad)
        out.append((max(lo, 0), min(hi, size), hi - lo))
    return out


def _adaptive_windows(size, n):
    return [(o * size // n, -(-(o + 1) * size // n), 0) for o in range(n)]


def _forward(windows, ss, ds, divisor):
    return Axis(len(windows), ds, win=[(tuple(i * ss for i in range(a, b)), (1,) * max(0, b - a), divisor(a, b, p))
                                       for a, b, p in windows])


def _dilated(size, n, kernel, stride, pad, dilation, ss, ds):
    """Internal form (attribute `dilation`): plain sums, no divisor."""
    win = [[o * stride - pad + t * dilation for t in range(kernel)] for o in range(n)]
    win = [tuple(i * ss for i in w if 0 <= i < size) for w in win]
    return Axis(n, ds, win=[(w, (1,) * len(w), 1) for w in win])


def _transpose(windows, size, ss, ds, divisor):
    """Each window spreads value / count; weights L / count over the common divisor L."""
    counts = [divisor(*w) for w in windows]
    L = 1
    for c in counts:
        L = L * c // gcd(L, c)
    win = []
    for i in range(size):
        hit = [w for w, (a, b, _) in enumerate(windows) if a <= i < b]
        win.append((tuple(w * ss for w in hit), tuple(L // counts[w] for w in hit), L))
    return Axis(size, ds, win=win)


def _ints(attrs, key, rank, default=None):
    v = attrs.get(key, default)
    if v is None:
        raise Decline(f"window_sum without {key}", "window_sum")
    v = [int(v)] * rank if isinstance(v, int) else [int(x) for x in v]
    if len(v) == 1:
        v = v * rank
    if len(v) != rank:
        raise Decline(f"window_sum {key} rank mismatch", "window_sum")
    return v


def window_axes(attrs, src_shape, dst_shape):
    """ABI attributes -> (axes, constant divisor)."""
    mode, S, D = attrs["mode"], list(src_shape), list(dst_shape)
    ss, ds = row_major(S), row_major(D)
    bad = lambda why: Decline(f"window_sum {mode}: {why}", "window_sum")
    if 0 in S or 0 in D:
        raise bad("empty tensor")
    if mode == "reduce":
        dims = attrs.get("dims")
        dims = [dims] if isinstance(dims, int) else dims
        if not dims:
            raise bad("no reduced dimension")
        dims = {int(d) % len(S) for d in dims} if S else set()
        kept = [1 if d in dims else n for d, n in enumerate(S)]
        if [n for n in D if n != 1] != [n for n in kept if n != 1]:
            raise bad("result shape does not match the kept dimensions")
        return (_reduce_axes(S, ss, dims, row_major(kept)),
                prod(S[d] for d in dims) if attrs.get("average", False) else 1)
    if mode == "prefix":
        dims = _ints(attrs, "dims", 1)
        if S != D or not -len(S) <= dims[0] < len(S):
            raise bad("a running sum keeps the source shape and has one dimension")
        steps = [(0, i + 1, 1) for i in range(S[dims[0]])]
        return [_forward(steps, ss[d], ds[d], lambda a, b, p: p) if d == dims[0] % len(S) else Axis(n, ds[d], ss=ss[d])
                for d, n in enumerate(S)], 1
    if mode == "fold":
        r = len(attrs["kernel"])
        K, st = _ints(attrs, "kernel", r), _ints(attrs, "stride", r, 1)
        pad, dil = _ints(attrs, "padding", r, 0), _ints(attrs, "dilation", r, 1)
        lead, C, img = D[:-r - 1], D[-r - 1], D[-r:]
        if min(K + st + dil) < 1 or min(pad) < 0:
            raise bad("invalid geometry")
        blocks = [(n + 2 * p - d * (k - 1) - 1) // s + 1 for n, p, d, k, s in zip(img, pad, dil, K, st)]
        if min(blocks) < 1 or S != lead + [C * prod(K), prod(blocks)]:
            raise bad("source shape does not match the patches")
        axes = [Axis(n, ds[d], ss=ss[d]) for d, n in enumerate(lead)]
        axes.append(Axis(C, ds[-r - 1], ss=prod(K) * prod(blocks)))
        ks, bs = row_major(K), row_major(blocks)
        for d in range(r):
            win = [[] for _ in range(img[d])]
            for t in range(K[d]):
                for b in range(blocks[d]):
                    o = b * st[d] + t * dil[d] - pad[d]
                    if 0 <= o < img[d]:
                        win[o].append(t * ks[d] * prod(blocks) + b * bs[d])
            axes.append(Axis(img[d], ds[len(D) - r + d], win=[(tuple(w), (1,) * len(w), 1) for w in win]))
        return axes, 1
    if len(S) != len(D):
        raise bad("rank change")
    back = mode.endswith("_transpose")
    if mode.startswith("adaptive"):
        axes = []
        for d in range(len(S)):
            big, small = (D[d], S[d]) if back else (S[d], D[d])
            w = _adaptive_windows(big, small)
            size = lambda a, b, p: b - a
            axes.append(_transpose(w, big, ss[d], ds[d], size) if back else _forward(w, ss[d], ds[d], size))
        return axes, 1
    if not mode.startswith("window"):
        raise bad("unknown mode")
    r = len(attrs["kernel"])
    K = _ints(attrs, "kernel", r)
    st, pad = _ints(attrs, "stride", r, K), _ints(attrs, "padding", r, 0)
    dil = _ints(attrs, "dilation", r, 1)
    if max(dil) > 1 and (back or attrs.get("divisor_override") != 1):
        raise bad("a dilated window is a plain sum")
    first = len(S) - r - (attrs.get("layout", "nhwc") == "nhwc")
    if first < 0:
        raise bad("rank below the kernel rank")
    override, padded = attrs.get("divisor_override"), attrs.get("count_include_pad", True)
    if override is not None and int(override) < 1:
        raise bad("divisor_override must be positive")
    if override is not None:
        divisor = lambda a, b, p: 1
    else:
        divisor = (lambda a, b, p: p) if padded else (lambda a, b, p: b - a)
    axes = []
    for d in range(len(S)):
        i = d - first
        if not 0 <= i < r:
            if S[d] != D[d]:
                raise bad("extent change outside the spatial dimensions")
            axes.append(Axis(D[d], ds[d], ss=ss[d]))
            continue
        big, small = (D[d], S[d]) if back else (S[d], D[d])
        w = _pool_windows(big, K[i], st[i], pad[i], bool(attrs.get("ceil_mode", False)), dil[i])
        if len(w) != small:
            raise bad("result extent does not match the geometry")
        if dil[i] > 1:
            axes.append(_dilated(big, small, K[i], st[i], pad[i], dil[i], ss[d], ds[d]))
            continue
        axes.append(_transpose(w, big, ss[d], ds[d], divisor) if back else _forward(w, ss[d], ds[d], divisor))
    return axes, int(override or 1)


def _scale(attrs) -> Fraction:
    if attrs.get("scale_numerator") is not None:
        return Fraction(int(attrs["scale_numerator"]), int(attrs["scale_denominator"]))
    return Fraction(float(attrs.get("readout_scale", 1.0)))


@lowers("window_sum")
def _window_sum(cx, op):
    s, d, a = cx.tensor(op.operands["src"]), cx.tensor(op.dst), op.attrs
    if s.dtype != "i8":
        raise Decline(f"window_sum over {s.dtype}", "window_sum")
    if a.get("rounding", "half_to_even") != "half_to_even":
        raise Decline("window_sum rounding mode", "window_sum")
    scale = _scale(a)
    axes, div = window_axes(a, s.shape, d.shape)
    if a["output_dtype"] == "i32":
        if d.dtype != "i32" or scale != 1 or div != 1 or a.get("zero_point", 0) or "quant_min" in a or "quant_max" in a:
            raise Decline("a raw int32 window sum has no readout", "window_sum")
        quant = None
    elif a["output_dtype"] == "i8" and d.dtype == "i8" and ("f32_scale" in a or "live_scale" in a):     # internal: binary32 source readout
        if div != 1:
            raise Decline("a binary32 readout applies one multiplier without divisors", "window_sum")
        live = a.get("live_scale")                   # a run-time f32[1], delivered as a configuration word
        quant = ("f32", cx.buf(live).at(0) if live else float(a["f32_scale"]), bool(a.get("relu", False)), int(a.get("seed", 0)))
    elif a["output_dtype"] == "i8" and d.dtype == "i8":
        if scale <= 0:
            raise Decline("window_sum scale must be positive", "window_sum")
        quant = (scale.numerator, scale.denominator * div, int(a.get("zero_point", 0)),
                 int(a.get("quant_min", -128)), int(a.get("quant_max", 127)))
    else:
        raise Decline(f"window_sum output {a['output_dtype']}", "window_sum")
    emit_linear(cx.k, cx.buf(s.name).at(0), axes, cx.buf(d.name).at(0), quant)
