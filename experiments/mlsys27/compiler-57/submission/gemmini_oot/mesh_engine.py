"""The contraction engine: Y[point, j] = seed + sum_k A[point, k] * W[k, j] on the weight-stationary mesh.

Output points form a [batch, H, W] raster; a matrix multiplication is the raster [1, 1, M]. The contracted
index K is a sequence of `Tap`s: `lanes` consecutive K positions whose operand bytes are contiguous in DRAM
for every point, starting at `off + oh*row + ow*px`. A tap states the rectangle of points it is in bounds for,
so padding needs no payload: an out-of-bounds tap is not computed, or its scratchpad rows are zero filled.

Three loop orders, chosen by estimated time and load traffic: column blocks outside with the operand reloaded per
column block; the same with the whole operand resident ("a"); point blocks outside with all weights and one
block of the operand resident ("w"). The last two load every operand byte once.

Local memory. Accumulator: `aslots` blocks, column tile major, rows in raster order. Scratchpad: a ring of
operand pieces (up to 64 lanes of one block of points) and the weights, resident for one block of columns when
they fit and streamed next to each operand piece otherwise. Weight rows are contiguous in K per column tile, so
a tap may start at any K.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from .devir import ACC_ROWS, DIM, GARBAGE, SP_ROWS, Aff, acc, aff, scale_bits, sp, tiles
from .llvm_emit import HOST_LIMIT, plan_region
from .program import Decline
from .readout import Exit, Seed

LANES = 4 * DIM
BANK = ACC_ROWS // 2
DEEP = 8                # K tiles from which one zero fill per accumulator tile replaces a separate first pass
TRIAL_OUTPUTS = 1 << 15  # up to here a command-heavy convolution is built both ways and measured
LITERAL_COLUMNS = 256   # non-uniform per-column gains are immediates up to here, a constant table beyond


@dataclass(frozen=True)
class Tap:
    k0: int
    lanes: int
    off: int            # bytes from Job.a to this tap of point (0, 0); may be negative where out of bounds
    h: tuple            # [lo, hi) of oh in bounds
    w: tuple            # [lo, hi) of ow in bounds


@dataclass
class Job:
    """One operand contracted with the shared weights."""
    a: Aff
    taps: list          # list of kernel rows, each a list of Tap; the taps of a row share `h`
    H: int
    W: int
    row: int            # bytes between the operands of (oh, ow) and (oh+1, ow)
    px: int             # bytes between (oh, ow) and (oh, ow+1)
    seed: Seed | tuple | None     # one seed, or several which are summed
    exits: list
    batch: int = 1
    a_batch: int = 0    # bytes between batches of the operand
    zeroed: bool = False  # start every unseeded block from a zeroed accumulator, so that each pass accumulates

    @property
    def regular(self):
        return all(t.h == (0, self.H) and t.w == (0, self.W) for r in self.taps for t in r)

    @property
    def seeds(self) -> tuple:
        return self.seed if isinstance(self.seed, tuple) else () if self.seed is None else (self.seed,)

    @property
    def pool(self):
        return self.exits[0].pool


def _clip(iv, lo, n):
    a, b = max(iv[0], lo) - lo, min(iv[1], lo + n) - lo
    return (a, b) if a < b else None


def _runs(items):
    """[(sig, pos)] -> [(sig, pos0, delta, count)]: equal signatures at a constant distance."""
    out = []
    for sig, pos in items:
        if out and out[-1][0] == sig:
            s, p0, d, c = out[-1]
            step = tuple(x - y - (c - 1) * z for x, y, z in zip(pos, p0, d)) if c > 1 else tuple(x - y for x, y in zip(pos, p0))
            if c == 1 or step == d:
                out[-1] = (s, p0, step, c + 1)
                continue
        out.append((sig, tuple(pos), (0,) * len(pos), 1))
    return out


def _each(k, runs, copies=1, peel=False):
    """Emit loops over runs. Yields (sig, pos as Affs, is_first, slot); slot cycles through `copies` ring-buffer
    slots. The cycle is an inner loop of its own, so the emitter may write it out and make slots constants."""
    first, turn = peel, 0
    for sig, p0, d, count in runs:
        at = lambda i: tuple(aff(i) * dd + pp for pp, dd in zip(p0, d))
        done = 0
        if first:
            yield sig, at(0), True, aff(0)
            first, done, turn = False, 1, 1
        trips = (count - done) // copies
        if trips and (trips > 1 or copies > 1):
            with k.loop(trips) as i:
                with k.loop(copies) as c:
                    yield sig, at(aff(i) * copies + c + done), False, aff(c)
            done, turn = done + trips * copies, 0
        for c in range(done, count):
            yield sig, at(c), False, aff(turn % copies)
            turn += 1


def _tile_runs(n, t):
    """Runs over [0, n) in steps of t: sig = tile size, pos = (start,)."""
    return [(size, (start,), (t,), count) for start, count, size in tiles(n, t)]


class Engine:
    def __init__(self, cx, W, w_stride, K, N, jobs, w_transposed=False):
        self.k, self.wd, self.ws, self.K, self.N = cx.k, W, w_stride, K, N
        self.jobs, self.wt = jobs, w_transposed
        self.load_a = True
        self.cslot = aff(0)             # accumulator block in use
        if w_transposed and any(t.k0 % DIM for j in jobs for r in j.taps for t in r):
            raise Decline("transposed weights need tile-aligned taps", "matmul")
        # Kernel columns which are separate taps of equal width are staged together and multiplied by one loop.
        self.staged = max((len(r) for j in jobs for r in j.taps), default=1)
        if any(len({(t.lanes, t.w[1] > t.w[0]) for t in r}) > 1 or len(r) != self.staged or
               any(b.k0 - a.k0 != a.lanes for a, b in zip(r, r[1:])) for j in jobs for r in j.taps):
            self.staged = 1
        try:
            self.plan()
        except Decline:
            if self.staged == 1:
                raise
            self.staged = 1
            self.plan()

    # ---- schedule --------------------------------------------------------------------------------
    def _blocks(self, job, cap):
        """(point rows, point columns, pooled rows, pooled columns) of one accumulator block holding <= cap rows."""
        if job.pool is None:
            if job.W <= cap:
                r = DIM // job.W if job.W < DIM else 1
                h = cap // job.W
                h = max(1, h - h % r) if h < job.H else job.H
                return h, job.W, 0, 0
            return (1, cap // DIM * DIM, 0, 0) if cap >= DIM else None
        p, best = job.pool, None
        ho, wo = p.out
        for pw in {wo, *range(1, min(wo, 256))}:
            w = min((pw - 1) * p.stride + p.size, job.W)
            if w > min(cap, 255) or pw > 255:
                continue
            h = min(cap // w, 255)
            if h < min(p.size, job.H):
                continue
            ph = ho if h >= job.H else min(ho, (h - p.size) // p.stride + 1)
            if ph < 1:
                continue
            if wo > 255:
                ph = 1          # the pooled row distance register ends at 255
            h = min((ph - 1) * p.stride + p.size, job.H)
            cost = -(-ho // ph) * h * -(-wo // pw) * (-(-w // DIM) * DIM + 1)
            if best is None or cost < best[0]:
                best = (cost, (h, w, ph, pw))
        return best and best[1]

    def _h_blocks(self, job, blk):
        nh, _, ph, _ = blk
        if job.pool is None:
            return [(min(nh, job.H - o), o, o) for o in range(0, job.H, nh)]
        return self._pooled(job.H, job.pool, 0, ph)

    def _w_blocks(self, job, blk):
        _, nw, _, pw = blk
        if job.pool is None:
            return [(min(nw, job.W - o), o, o) for o in range(0, job.W, nw)]
        return self._pooled(job.W, job.pool, 1, pw)

    @staticmethod
    def _pooled(n, pool, axis, step):
        """[((extent, front pad, pooled extent), first point, first pooled point)]"""
        out, res, pad = pool.out[axis], [], pool.pad[axis]
        for o in range(0, out, step):
            cnt = min(step, out - o)
            lo = o * pool.stride - pad
            hi = min(n, lo + (cnt - 1) * pool.stride + pool.size)
            start = min(max(lo, 0), n - 1)
            res.append(((max(hi - start, 1), start - lo, cnt), start, o))
        return res

    def plan(self):
        nt, best = -(-self.N // DIM), None
        maxlanes = max(t.lanes for j in self.jobs for r in j.taps for t in r)
        la = min(4, -(-maxlanes // DIM))
        kp = -(-self.K // DIM) * DIM if self.wt else self.K
        ktiles = [sum(-(-t.lanes // DIM) for r in j.taps for t in r) for j in self.jobs]
        kbeats = [sum(t.lanes / DIM for r in j.taps for t in r) for j in self.jobs]
        pooled = any(j.pool for j in self.jobs)
        for j, kt in zip(self.jobs, ktiles):
            j.zeroed |= kt >= DEEP
        points = sum(j.H * j.W * j.batch for j in self.jobs)
        # Mesh commands per output. When they are many, local addresses must not move with an accumulator slot (each
        # would cost a host add), and the store is a small part of the block's time anyway: use one slot.
        self.dense = dense = 2 * sum(kt * j.H * -(-j.W // DIM) * j.batch for j, kt in zip(self.jobs, ktiles)) * nt > 0.2 * points * self.N
        plain = len(self.jobs) == 1 and self.jobs[0].batch == 1 and self.jobs[0].H == 1 and self.jobs[0].regular \
            and len(self.jobs[0].taps) == len(self.jobs[0].taps[0]) == 1 and not pooled and not self.wt
        w_mvins = lambda n: -(-self.K // DIM) * (n // LANES + (n % LANES > 0))
        for NT in sorted({min(x, nt) for x in (1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32)}):
            nb = -(-nt // NT)
            width = NT * DIM
            wcmds = self.N // width * w_mvins(width) + (w_mvins(self.N % width) if self.N % width else 0)
            if dense and points <= DIM and NT > 16:
                continue        # few outputs: the products are written out, keep their number small
            for cap, aslots in ((BANK, 1), (ACC_ROWS, 1)) if dense else ((BANK, 2), (ACC_ROWS, 1)):
                if pooled and cap > BANK:
                    continue    # the reservation station tracks a pooled store only to the end of its bank
                blks = [self._blocks(j, cap // NT) for j in self.jobs]
                if None in blks:
                    continue
                pts = max(b[0] * b[1] for b in blks)
                counts = [len(self._h_blocks(j, b)) * len(self._w_blocks(j, b)) * j.batch for j, b in zip(self.jobs, blks)]
                mbs, store, comp, once, acmds = sum(counts), 0.0, 0.0, 0.0, 0.0     # once: load beats of one pass over A
                for j, b, c, kt, kb in zip(self.jobs, blks, counts, ktiles, kbeats):
                    mt = -(-b[0] // (DIM // b[1])) if b[1] <= DIM // 2 else b[0] * -(-b[1] // DIM)
                    comp += c * mt * kt * nt * (DIM + 1)
                    once += c * b[0] * b[1] * kb
                    acmds += c * mt * kt / 4
                    store += c * b[0] * b[1] * nt * sum(4 if e.dtype == "i32" else 1 for e in j.exits)
                wbeats, apts = self.K * self.N / DIM, -(-self.jobs[0].W // DIM) * DIM
                whole = -(-self.K // DIM)
                options = [("n", True), ("n", False)]
                if plain and nb > 1 and mbs > 1:
                    options += [("a", True), ("w", True)]
                for order, resident in options:
                    wslots, aturns, wturns, ring = 1, nb, 1, 2
                    if order == "a":
                        aturns, room, piece = 1, SP_ROWS - kp * NT, whole * apts
                        ring = 1
                    elif order == "w":
                        aturns, room, piece = 1, SP_ROWS - kp * nt, whole * pts
                        ring = 1
                    elif resident:
                        wslots = 2 if mbs == 1 and nb > 1 and SP_ROWS - 2 * kp * NT >= 2 * la * pts else 1
                        room, piece = SP_ROWS - wslots * kp * NT, la * pts * self.staged
                    else:
                        wslots, room, piece, wturns = 0, SP_ROWS, (la * pts + LANES * NT) * self.staged, mbs
                    ring = min(ring, room // piece) if room > 0 else 0
                    if ring < 1:
                        continue
                    load = once * aturns + wbeats * wturns + acmds * aturns + wcmds * wturns * 2
                    total = max(comp, load, store) + 0.15 * (comp + store) + 0.4 * load + 30 * nb * mbs
                    if nb * mbs > 1 and aslots == 1:
                        total += 0.7 * store
                    if resident and (order != "n" or maxlanes > LANES * ring) and self.K > LANES:
                        total += (0.15 if order == "n" else 0.1) * comp     # local addresses move with loops: host work
                    if dense:       # the products of one ring turn are written out: prefer a block that stays small
                        passes = NT * max(-(-b[0] * b[1] // DIM) for b in blks) * la * ring * (self.staged if order == "n" else 1)
                        total *= 1 + 0.1 * max(0, math.log2(passes / 128))
                    if ring == 1 and order == "n":
                        total += 0.5 * load
                    if best is None or total < best[0]:
                        best = (total, NT, cap, aslots, blks, pts, resident, wslots, ring, la, kp, nb, mbs, order, apts)
        if best is None:
            raise Decline("no block of this contraction fits the local memories", "matmul")
        (_, self.NT, self.cap, self.aslots, self.blks, self.pts, self.resident, self.wslots, self.ring, self.la,
         self.kp, self.nb, self.mbs, self.order, apts) = best
        self.apts = apts if self.order == "a" else self.pts     # rows of one K tile of the operand
        self.wbase = 0
        self.kstep = self.kp if self.resident else LANES * self.staged
        self.abase = self.ring * self.kstep * self.NT if not self.resident else \
            self.kp * (nt if self.order == "w" else self.NT * self.wslots)

    # ---- emission --------------------------------------------------------------------------------
    def run(self):
        """Emit. Staging a kernel row at once shares code between taps, one tap at a time shares it between turns of
        the ring; which one meets the host budget with less code depends on the shape, so small command-heavy
        kernels are built both ways and the better one is kept."""
        outputs = self.N * sum(j.H * j.W * j.batch for j in self.jobs)
        if self.staged == 1 or not self.dense or outputs > TRIAL_OUTPUTS or len(self.k._stack) > 1:
            return self.emit()
        body, start, tried = self.k.body, len(self.k.body), []
        for staged in (self.staged, 1):
            self.staged = staged
            try:
                self.plan()
            except Decline:
                continue
            self.emit()
            nodes = body[start:]
            del body[start:]
            _, sites, host = plan_region(self.k, nodes, outputs)
            tried.append((max(host / outputs, HOST_LIMIT), sites, len(tried), nodes))
        body.extend(min(tried, key=lambda t: t[:3])[3])

    def emit(self):
        k = self.k
        k.config_ld(self.ws, id=1, block_stride=DIM if self.wt else self.kstep)
        if self.wt:
            k.config_ex(b_transpose=1)
        if len(self.jobs) == 1:
            self.configure(self.jobs[0])
        width, pieces = self.NT * DIM, []
        split = any(self.columnwise(e) for j in self.jobs for e in j.exits)
        for i, o in enumerate(range(0, self.N, width)):
            nn = min(width, self.N - o)
            # Immediate per-column gains name concrete columns: write those column blocks out.
            pieces.append(((nn, i if split and self.N <= LITERAL_COLUMNS else 0), (o,)))
        self.columns = _runs(pieces)
        if self.order == "w":
            self.nn, self.j0, self.wslot = self.N, aff(0), self.wbase
            self.load_weights(self.wbase, 0, self.K)
            self.job_blocks(self.jobs[0], self.blks[0], 1)
            return
        over_n = self.mbs == 1 and self.nb > 1
        for (nn, _), (j0,), first, slot in _each(k, self.columns, max(self.aslots, self.wslots, 1) if over_n else 1,
                                                 peel=self.order == "a"):
            self.nn, self.j0 = nn, j0
            self.load_a = self.order != "a" or first
            nslot = slot if self.aslots > 1 else aff(0)
            if not all(j.regular for j in self.jobs):
                k.fence()       # a tap that no point uses leaves its weights unread
            if self.resident:
                self.wslot = self.wbase + (slot * (self.kp * self.NT) if self.wslots > 1 else aff(0))
                self.load_weights(self.wslot, 0, self.K)
            for job, blk in zip(self.jobs, self.blks):
                if len(self.jobs) > 1:
                    self.configure(job)
                self.job_blocks(job, blk, 1 if over_n else self.aslots, nslot)
        if self.wt:
            k.config_ex()

    def configure(self, job):
        k = self.k
        k.config_ld(job.px, id=0, block_stride=self.apts)
        if job.seeds:
            k.config_ld(job.seeds[0].stride, id=2)
        elif self.zeroed(job):
            k.config_ld(0, id=2)
        self.hoisted = len(job.exits) == 1 and job.pool is None and not self.columnwise(job.exits[0])
        if self.hoisted:
            self.store_config(job.exits[0], job.exits[0].scale)

    def store_config(self, e: Exit, scale):
        self.k.config_st(e.stride, act=int(e.relu), scale=scale)

    @staticmethod
    def zeroed(job):
        return not job.seeds and (job.zeroed or not job.regular)

    @staticmethod
    def columnwise(e: Exit):
        return isinstance(e.gains, Aff) or (e.gains is not None and len(set(e.gains)) > 1)

    def load_weights(self, base, k0, nk):
        """Weights [k0, k0+nk) x [j0, j0+nn) at local `base`; nk is a constant, k0 may be affine."""
        k = self.k
        if self.wt:
            # A transposed preload reads whole 16x16 tiles, so a partial tile is zeroed before its valid window lands.
            if self.nn % DIM or nk % DIM:
                for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                    for kn, (kk,), _, _ in _each(k, _tile_runs(nk, LANES)):
                        if jn < DIM or kn % DIM:
                            k.mvin(0, sp(base + _per(j, self.kstep) + kk), -(-kn // DIM) * DIM, DIM, id=1)
                k.fence()
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                for kn, (kk,), _, _ in _each(k, _tile_runs(nk, LANES)):
                    k.mvin(self.wd + (self.j0 + j) * self.ws + k0 + kk, sp(base + _per(j, self.kstep) + kk), kn, jn, id=1)
            return
        for kn, (kk,), _, _ in _each(k, _tile_runs(nk, DIM)):
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, LANES)):
                k.mvin(self.wd + (k0 + kk) * self.ws + self.j0 + j, sp(base + _per(j, self.kstep) + kk), jn, kn, id=1)

    def job_blocks(self, job, blk, slots, nslot=aff(0)):
        k = self.k
        hs, ws = [], []
        for ext, o, p in self._h_blocks(job, blk):
            n = ext[0] if job.pool else ext
            hs.append(((ext, tuple(_clip(r[0].h, o, n) for r in job.taps)), (o, p)))
        for ext, o, p in self._w_blocks(job, blk):
            n = ext[0] if job.pool else ext
            ws.append(((ext, tuple(tuple(_clip(t.w, o, n) for t in r) for r in job.taps)), (o, p)))
        hs, ws = _runs(hs), _runs(ws)
        nh, nw = sum(r[3] for r in hs), sum(r[3] for r in ws)
        ring_w, ring_h = (slots if nw > 1 else 1), (slots if nw == 1 and nh > 1 else 1)
        ring_b = slots if nw == nh == 1 else 1
        for _, (b,), _, sb in _each(k, [(0, (0,), (1,), job.batch)], ring_b):
            for (hext, hv), (oh, ph), _, sh in _each(k, hs, ring_h):
                for (wext, wv), (ow, pw), _, sw in _each(k, ws, ring_w):
                    self.cslot = nslot + sb + sh + sw      # at most one level cycles
                    if self.order != "w":
                        self.block(job, b, oh, ow, hext, wext, hv, wv, ph, pw)
                        continue
                    for (nn, _), (j0,), first, self.cslot in _each(k, self.columns, self.aslots, peel=True):
                        self.nn, self.j0, self.load_a = nn, j0, first
                        self.block(job, b, oh, ow, hext, wext, hv, wv, ph, pw)

    def block(self, job, b, oh, ow, hext, wext, hv, wv, ph, pw):
        k = self.k
        self.job, self.oh, self.ow = job, oh, ow
        self.h, self.w = (hext[0], wext[0]) if job.pool else (hext, wext)
        self.a0 = job.a + b * job.a_batch + oh * job.row + ow * job.px
        self.cbase = self.cslot * self.cap
        if job.pool and job.pool.stride > job.pool.size and not job.regular:
            k.fence()           # points between pooling windows may be seeded and never read
        point = b * (job.H * job.W) + oh * job.W + ow       # raster index of the block's first point
        if job.seeds:
            switch = len({s.stride for s in job.seeds}) > 1
            for i, s in enumerate(job.seeds):
                if switch:
                    k.config_ld(s.stride, id=2)
                for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                    lane = aff(0) if s.spread else (self.j0 + j) * 4
                    for n, r, d in self.raster_rows(job):
                        k.mvin(s.at + (point + d) * s.stride + lane,
                               acc(self.cbase + _per(j, self.pts) + r, accumulate=i > 0), jn, n, id=2)
                if i + 1 < len(job.seeds):
                    k.fence()       # the reservation station does not order two loads into the same accumulator rows
        elif self.zeroed(job):
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                for n, (r,), _, _ in _each(k, _tile_runs(self.h * self.w, DIM)):
                    k.mvin(0, acc(self.cbase + _per(j, self.pts) + r), jn, n, id=2)
        self.accumulate = bool(job.seeds) or self.zeroed(job)
        self.pieces(job, hv, wv)
        for e in job.exits:
            if e.pool:
                self.store_pooled(job, e, b, hext, wext, ph, pw)
            else:
                self.store(job, e, point)

    def raster_rows(self, job):
        """The block's points as groups contiguous in the raster: (rows, local row, raster distance)."""
        k = self.k
        if self.w == job.W:
            for n, (r,), _, _ in _each(k, _tile_runs(self.h * self.w, DIM)):
                yield n, r, r
        else:
            for _, (h,), _, _ in _each(k, _tile_runs(self.h, 1)):
                for n, (c,), _, _ in _each(k, _tile_runs(self.w, DIM)):
                    yield n, h * self.w + c, h * job.W + c

    # ---- products --------------------------------------------------------------------------------
    def pieces(self, job, hv, wv):
        k = self.k
        rows = []
        for taps, h, ws in zip(job.taps, hv, wv):
            use = [(t, w) for t, w in zip(taps, ws) if h and w]
            if not use:
                continue
            t0 = use[0][0]
            if self.staged > 1:
                rows.append(((h, t0.lanes, tuple((t.k0 - t0.k0, t.off - t0.off, w) for t, w in use)), (t0.k0, t0.off)))
                continue
            inner = _runs([((t.lanes, w), (t.k0 - t0.k0, t.off - t0.off)) for t, w in use])
            rows.append(((h, tuple(inner)), (t0.k0, t0.off)))
        rows = _runs(rows)
        if self.staged > 1:
            chunky = any(sig[1] > LANES for sig, *_ in rows)
            for (h, lanes, taps), (k0, off), f0, sr in _each(k, rows, 1 if chunky else self.ring, peel=not self.accumulate):
                for ln, (c,), f1, sc in _each(k, _tile_runs(lanes, LANES), self.ring if chunky else 1, peel=f0):
                    self.staged_piece(job, k0 + c, off + c, ln, h, taps, f1, sr + sc)
            return
        # The innermost level with several pieces carries the ring of scratchpad slots.
        chunky = any(sig[0] > LANES for (_, inner), *_ in rows for sig, *_ in inner)
        several = any(r[3] > 1 for (_, inner), *_ in rows for r in inner)
        rc = self.ring if chunky else 1
        rt = self.ring if several and not chunky else 1
        rr = self.ring if not several and not chunky else 1
        for (h, inner), (k0, off), f0, sr in _each(k, rows, rr, peel=not self.accumulate):
            for (lanes, w), (dk, doff), f1, st in _each(k, list(inner), rt, peel=f0):
                for ln, (c,), f2, sc in _each(k, _tile_runs(lanes, LANES), rc, peel=f1):
                    self.piece(job, k0 + dk + c, off + doff + c, ln, h, w, f2, sr + st + sc)

    def mesh_tiles(self, h, w):
        """Runs of mesh passes: rows (h run) x columns (w run). A pass covers up to 16 consecutive raster rows."""
        R = DIM // self.w if self.w <= DIM // 2 else 1
        hs = [((min(R, self.h - r), v), (r,)) for r in range(0, self.h, R) if (v := _clip(h, r, min(R, self.h - r)))]
        ws = [((min(DIM, self.w - c), v), (c,)) for c in range(0, self.w, DIM) if (v := _clip(w, c, min(DIM, self.w - c)))]
        return _runs(hs), _runs(ws)

    def piece(self, job, k0, off, ln, h, w, first, slot):
        k = self.k
        if self.order == "n":
            abase = self.abase + slot * (self.la * self.pts)
        else:                   # one resident copy, addressed by K (and by the block's first point when whole)
            abase = self.abase + _per(k0, self.apts) + (self.ow if self.order == "a" else 0)
        hs, ws = self.mesh_tiles(h, w)
        if self.resident:
            wrow = self.wslot + k0 + (_per(self.j0, self.kstep) if self.order == "w" else 0)
        else:
            wrow = self.wbase + slot * (LANES * self.NT)
            self.load_weights(wrow, k0, ln)
        for (_, (h0, h1)), (r,), _, _ in _each(k, hs if self.load_a else []):
            for (_, (w0, w1)), (c,), _, _ in _each(k, ws):
                gap = self.w - (w1 - w0)
                merge = gap == 0 and job.row == self.w * job.px
                if merge:
                    k.mvin(self.a0 + off + (r + h0) * job.row, sp(abase + (r + h0) * self.w), ln, (h1 - h0) * self.w, id=0)
                    continue
                for i in range(h0, h1):
                    k.mvin(self.a0 + off + (r + i) * job.row + (c + w0) * job.px, sp(abase + (r + i) * self.w + c + w0), ln, w1 - w0, id=0)
                    if i + 1 < h1 and gap:
                        k.mvin(0, sp(abase + (r + i) * self.w + c + w1), ln, gap, id=0)
        self.products(wrow, abase, ln, hs, ws, first)

    def staged_piece(self, job, k0, off, ln, h, taps, first, slot):
        """One run of `ln` lanes of every tap of a kernel row. Out-of-bounds columns are zero rows of the operand,
        so all taps have the same passes."""
        k, size = self.k, self.la * self.pts
        abase = self.abase + slot * (size * self.staged)
        hs, ws = self.mesh_tiles(h, (0, self.w))
        wrow = self.wslot + k0 if self.resident else self.wbase + slot * (self.kstep * self.NT)
        for i, (dk, doff, (w0, w1)) in enumerate(taps):
            if not self.resident:
                self.load_weights(wrow + i * LANES, k0 + dk, ln)
            clipped = _runs([((min(DIM, self.w - c), _clip((w0, w1), c, min(DIM, self.w - c))), (c,)) for c in range(0, self.w, DIM)])
            for (_, (h0, h1)), (r,), _, _ in _each(k, hs):
                for (n, v), (c,), _, _ in _each(k, clipped):
                    zero = (0, 0)       # pending zero rows [from, to) relative to the pass
                    for y in range(h0, h1):
                        lo, hi = v or (n, n)
                        at = (y - h0) * self.w      # n == self.w whenever a pass spans several rows
                        zero = (zero[0] if zero[0] < zero[1] else at, at + lo)
                        base = abase + i * size + (r + h0) * self.w + c
                        if lo < hi:
                            if zero[0] < zero[1]:
                                k.mvin(0, sp(base + zero[0]), ln, zero[1] - zero[0], id=0)
                            k.mvin(self.a0 + off + doff + (r + y) * job.row + (c + lo) * job.px, sp(base + at + lo), ln, hi - lo, id=0)
                            zero = (at + hi, at + n)
                        else:
                            zero = (zero[0], at + n)
                    if zero[0] < zero[1]:
                        k.mvin(0, sp(base + zero[0]), ln, zero[1] - zero[0], id=0)
        steps = _runs([(0, (i, dk)) for i, (dk, _, _) in enumerate(taps)])
        for _, (i, dk), f, _ in _each(k, steps, peel=first):
            self.products(wrow + (dk if self.resident else i * LANES), abase + i * size, ln, hs, ws, f)

    def products(self, wrow, abase, ln, hs, ws, first):
        k = self.k
        for kn, (kk,), f, _ in _each(k, _tile_runs(ln, DIM), peel=first):
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                fresh = True
                for sigh, ph, dh, nh in hs:
                    for sigw, pw, dw, nw in ws:
                        hrun, wrun = (sigh, ph, dh, nh), (sigw, pw, dw, nw)
                        for _, (r,), top, _ in _each(k, [hrun], peel=fresh):
                            for _, (c,), corner, _ in _each(k, [wrun], peel=top):
                                self.multiply(k, wrow, kk, kn, j, jn, abase, sigh[1], sigw[1], r, c, corner, not f)
                        fresh = False

    def multiply(self, k, wrow, kk, kn, j, jn, abase, hv, wv, r, c, fresh, accumulate):
        rows = (hv[1] - hv[0] - 1) * self.w + wv[1] - wv[0]
        m = (r + hv[0]) * self.w + c + wv[0]
        shape = (DIM, DIM) if self.wt else (jn, kn)
        b = sp(wrow + _per(j, self.kstep) + kk) if fresh else GARBAGE
        k.preload(b, acc(self.cbase + _per(j, self.pts) + m, accumulate=accumulate), *(shape if fresh else (DIM, DIM)), jn, rows)
        k.compute(sp(abase + _per(kk, self.apts) + m), kn, rows,
                  GARBAGE, jn, rows, reuse=not fresh)

    # ---- readout ---------------------------------------------------------------------------------
    def store(self, job, e, point):
        """Column tiles x raster rows. Gains that change inside a 16-lane tile are stored right to left: each store
        rewrites the lanes left of it, and a fence orders the overlapping passes."""
        k = self.k
        rows = lambda j, cols: [k.mvout(e.at + (point + d) * e.stride + (self.j0 + j) * e.width,
                                        acc(self.cbase + _per(j, self.pts) + r, full=e.dtype == "i32"), cols, n)
                                for n, r, d in self.raster_rows(job)]
        if not self.columnwise(e):
            if not self.hoisted:
                self.store_config(e, e.gains[0] if e.gains else e.scale)
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                rows(j, jn)
            return
        if not isinstance(e.gains, Aff) and self.N <= LITERAL_COLUMNS:
            passes = {}
            for j in range(0, self.nn, DIM):
                g = e.gains[self.j0.const + j: self.j0.const + min(j + DIM, self.nn)]
                ends = [i + 1 for i in range(len(g)) if i + 1 == len(g) or g[i] != g[i + 1]]
                for p, end in enumerate(reversed(ends)):
                    passes.setdefault(p, []).append((j, end, g[end - 1]))
            for p in sorted(passes):
                if p:
                    k.fence()
                last = None
                for j, end, g in passes[p]:
                    if g != last:
                        self.store_config(e, g)
                    last = g
                    rows(aff(j), end)
            return
        # Gains from memory (live, or a constant table when there are too many for immediates).
        if isinstance(e.gains, Aff):
            table, cut = e.gains, {i: set(range(1, i + 1)) for i in (DIM, self.nn % DIM)}
        else:
            table, cut = k.const(struct.pack(f"<{self.N}I", *map(scale_bits, e.gains)), "gain").at(0), {}
            for lo in range(0, self.N, DIM):
                g = e.gains[lo: lo + DIM]
                cut.setdefault(len(g), {len(g)}).update(i + 1 for i in range(len(g) - 1) if g[i] != g[i + 1])
        started = False
        for jn, start, step, count in _tile_runs(self.nn, DIM):
            for end in sorted(cut[jn], reverse=True):
                if started:
                    k.fence()
                started = True
                for _, (j,), _, _ in _each(k, [(jn, start, step, count)]):
                    self.store_config(e, table + (self.j0 + j + end - 1) * 4)
                    rows(j, end)

    def store_pooled(self, job, e, b, hext, wext, ph, pw):
        k, p = self.k, e.pool
        (nh, up, oh), (nw, lp, ow) = hext, wext
        HO, WO = p.out
        conf = lambda scale: k.config_st(e.stride, act=int(e.relu), scale=scale, pool_stride=p.stride, pool_size=p.size,
                                         pool_out_dim=WO if WO <= 255 else 1, porows=oh, pocols=ow, orows=nh, ocols=nw,
                                         upad=up, lpad=lp)
        at = e.at + (b * (HO * WO) + ph * WO + pw) * e.stride + self.j0
        out = lambda j, cols: k.mvout(at + j, acc(self.cbase + _per(j, self.pts)), cols, 0)
        if not self.columnwise(e):
            conf(e.gains[0] if e.gains else e.scale)
            for jn, (j,), _, _ in _each(k, _tile_runs(self.nn, DIM)):
                out(j, jn)
        elif isinstance(e.gains, Aff) or self.N > LITERAL_COLUMNS:
            raise Decline("pooled readout with too many distinct column gains", "maxpool")
        else:
            for j in range(0, self.nn, DIM):
                g = e.gains[self.j0.const + j: self.j0.const + min(j + DIM, self.nn)]
                ends = [i + 1 for i in range(len(g)) if i + 1 == len(g) or g[i] != g[i + 1]]
                for i, end in enumerate(reversed(ends)):
                    if i:
                        k.fence()
                    conf(g[end - 1])
                    out(aff(j), end)


def _per(j, rows):
    """Local offset of the column (or K) tile starting at lane j: j/16 tiles of `rows` rows each."""
    j = aff(j)
    if j.const % DIM or any(c % DIM for _, c in j.terms):
        raise ValueError("lane offset is not tile aligned")
    return Aff(j.const // DIM * rows, tuple((v, c // DIM * rows) for v, c in j.terms))


def matmul_job(a, a_stride, m, k, seed, exits, batch=1, a_batch=0) -> Job:
    pool = next((e.pool for e in exits if e.pool), None)
    if pool and len(exits) > 1:
        raise ValueError("a pooled exit must be the only one")
    H, W = pool.dims if pool else (1, m)
    if pool:
        batch, a_batch = batch * (m // (H * W)), H * W * a_stride
    return Job(a, [[Tap(0, k, 0, (0, H), (0, W))]], H, W, W * a_stride, a_stride, seed, list(exits), batch, a_batch)
