"""Contractions: resident matmul, convolution, batched and attention products with their readouts.

One engine lowers every form. The left operand is a `Source`: result rows are a nest of strided positions, and
the reduction is a nest of strided tap groups of contiguous bytes, so a convolution streams its windows straight
from the (padded) feature map. The mesh is weight stationary: a 16x16 weight tile is preloaded once and every
left tile streams against it, at most 16 products per compute, so partial sums stay below 2**18.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from . import isa
from .errors import Decline
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW, GARBAGE, f32_bits
from .kir import Expr, Loop, Rocc
from .prims import SIZE, View, _split_weights

HALF = isa.SPAD_ROWS // 2       # left operand below, weights above
BANK = isa.ACC_ROWS // 2        # a pooling store is only ordered against the accumulator bank it starts in
WIDE = isa.MAX_LOAD_BYTES


def _up(x, m=DIM):
    return -(-x // m) * m


def _div(e, d):
    """Exact quotient of an affine index whose every coefficient is a multiple of d."""
    e = Expr.of(e)
    assert e.const % d == 0 and all(v % d == 0 for v in e.terms.values()), (e.const, e.terms, d)
    return Expr(e.const // d, {k: v // d for k, v in e.terms.items()})


def _merge(dims):
    """Canonical (extent, stride) nest: unit extents dropped, contiguous neighbours joined."""
    out = []
    for n, s in dims:
        if n == 1:
            continue
        if out and out[-1][1] == n * s:
            out[-1] = (out[-1][0] * n, s)
        else:
            out.append((n, s))
    return out


@dataclass(frozen=True)
class Source:
    """Left operand [prod(rows), prod(taps) * width]; dims are (extent, byte stride), outermost first."""
    base: Expr
    rows: tuple
    taps: tuple
    width: int
    split: bool = False         # reduce a single short tap group in two accumulating passes
    grid: tuple = ()            # rows as given, before merging

    @staticmethod
    def of(base, rows, taps, split=False):
        grid, rows, taps = tuple(rows), _merge(rows) or [(1, 0)], _merge([*taps, (1, 1)] if not taps else taps)
        width = taps.pop()[0] if taps and taps[-1][1] == 1 else 1
        return Source(base, tuple(rows), tuple(taps), width,
                      split and not taps and 1 < width <= DIM, grid)

    @property
    def M(self):
        return prod(n for n, _ in self.rows)

    def image(self, H, W):
        """The rows as a [batch, H, W] nest."""
        if len(self.grid) == 3:
            assert (self.grid[1][0], self.grid[2][0]) == (H, W)
            return self.grid
        (M, s), = self.grid
        return (M // (H * W), H * W * s), (H, W * s), (W, s)

    @property
    def groups(self):
        return prod(n for n, _ in self.taps)

    @property
    def step(self):
        """Columns reduced by one compute."""
        return (self.width + 1) // 2 if self.split else DIM

    @property
    def chunks(self):
        return self.groups * -(-self.width // self.step)


def matrix(base, M, K, stride=None):
    return Source.of(base, [(M, stride or K)], [(K, 1)])


@dataclass(frozen=True)
class Pool:
    """Max pooling of [batch, H, W] rows; pad = (top, left, bottom, right) cells of `value`."""
    H: int
    W: int
    size: tuple
    stride: tuple
    pad: tuple
    value: int

    @property
    def out(self):
        (t, l, b, r), (ph, pw), (sh, sw) = self.pad, self.size, self.stride
        return (self.H + t + b - ph) // sh + 1, (self.W + l + r - pw) // sw + 1

    def fusible(self, nonnegative):
        """Whether pooling stores compute it: small square windows whose padded cells may read 0."""
        square = self.size[0] == self.size[1] <= 3 and self.stride[0] == self.stride[1] <= 3
        zero = not any(self.pad) or self.value == 0 or (nonnegative and self.value < 0)
        return square and max(self.pad) < self.size[0] and zero


def _spans(total, step, size, stride, lead, extent):
    """Tiles of `total` windows as runs (count, (first window, windows, first cell, cells, padded lead), cell step).

    A tile reads the real cells its windows cover; tiles of one run differ only in their offsets.
    """
    runs = []
    for o in range(0, total, step):
        n = min(step, total - o)
        lo, hi = o * stride - lead, (o + n - 1) * stride - lead + size
        t = (o, n, max(lo, 0), min(hi, extent) - max(lo, 0), max(-lo, 0))
        if runs:
            count, f, d = runs[-1]
            delta = t[2] - (f[2] + (count - 1) * (d or 0))
            if (f[1], *f[3:]) == (n, *t[3:]) and d in (None, delta):
                runs[-1] = (count + 1, f, delta)
                continue
        runs.append((1, t, None))
    return runs


# ---- tiling -------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    shape: tuple        # (outer, inner) positions per tile, or the (row, column) spans of pooled tiles
    rows: int           # local row stride of a left tile
    acc: int            # accumulator row stride of a pooled 16-column tile
    nb: int             # 16-column tiles per block
    order: str          # outer loop: "m" (left tiles) or "n" (column tiles)
    whole_a: bool
    whole_b: bool
    kstep: int          # reduction columns per block; 0: the whole reduction
    m_tiles: int
    n_tiles: int


def _tilings(src: Source, pool):
    """Candidate left tilings: (shape, rows of the largest tile, accumulator rows, tiles, positions, mesh rows / 16,
    whether the tiles are a regular partition of the positions)."""
    if pool:
        (Hp, Wp), size, stride = pool.out, pool.size[0], pool.stride[0]
        batch = src.M // (pool.H * pool.W)
        for nc in sorted({-(-Wp // j) for j in range(1, 17)} | {1 << j for j in range(9) if 1 << j < Wp}):
            wi = min((nc - 1) * stride + size, pool.W)
            for cap in (BANK, BANK // 2, BANK // 4, BANK // 8, DIM):    # a power of two never straddles a bank
                nr = min(Hp, (min(cap // wi, 255) - size) // stride + 1) if min(cap // wi, 255) >= size else \
                    Hp if pool.H * wi <= cap and pool.H <= 255 else 0
                if nr < 1 or max(nc, wi) > 255:
                    continue
                nr = nr if Wp <= 255 else 1                             # 8-bit output pitch
                shape = (_spans(Hp, nr, size, stride, pool.pad[0], pool.H), _spans(Wp, nc, size, stride, pool.pad[1], pool.W))
                pairs = [(a * b, h[3] * w[3]) for a, h, _ in shape[0] for b, w, _ in shape[1]]
                largest, tiles = max(n for _, n in pairs), batch * sum(c for c, _ in pairs)
                yield (shape, largest, max(DIM, 1 << (largest - 1).bit_length()), tiles, batch * sum(c * n for c, n in pairs),
                       batch * sum(c * _up(n) // DIM for c, n in pairs), tiles == 1)
        return
    rows = ((1, 0),) + src.rows
    (E0, _), (E1, _) = rows[-2:]
    outer = prod(n for n, _ in rows[:-2])
    for cap in [DIM * m for m in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)]:
        R, E = (min(E0, cap // E1), E1) if E1 <= cap else (1, cap)
        P = R * E
        tiles = outer * -(-E0 // R) * -(-E1 // E)
        regular = tiles == 1 or (P % DIM == 0 and (outer == 1 or E0 * E1 % P == 0))
        yield (R, E), P, _up(P), tiles, src.M, tiles * _up(P) // DIM, regular


def _plan(src: Source, N, pool):
    """Cheapest legal blocking by operand traffic (16-byte beats) plus a per-block turnaround."""
    NB, KB = _up(N) // DIM, src.chunks
    best = None
    for shape, P, acc, m_tiles, M, mesh_rows, regular in _tilings(src, pool):
        local = _up(P)
        most = min(NB, isa.ACC_ROWS // acc)
        for nb in {most, most // 4 * 4 or most} | {n for n in (1, 2, 4, 8, 16, 32) if n < most}:
            n_tiles = -(-NB // nb)
            if KB * local <= HALF and KB * DIM * nb <= HALF:
                whole_b = KB * DIM * NB <= HALF
                whole_a = regular and m_tiles * local * KB <= HALF
                options = [("m", 1, 1 if whole_b else m_tiles, False, whole_b, 0),
                           ("n", 1 if whole_a else n_tiles, 1, whole_a, False, 0)]
            else:
                kb = min(HALF // local, HALF // (DIM * nb)) // 4 * 4
                if not kb:
                    continue
                options = [("n", n_tiles, m_tiles, False, False, kb * DIM)]
            for order, la, lb, wa, wb, kstep in options:
                blocks = m_tiles * n_tiles * (src.groups * -(-src.width // kstep) if kstep else 1)
                mesh = NB * KB * (mesh_rows * (DIM + 2) + 2 * m_tiles)
                # every row of a load is one request; its latency is shared by up to four beats
                a_row = KB + 1.5 * src.groups * -(-src.width // WIDE)
                b_row = NB + 1.5 * (NB // nb * -(-nb // 4) + -(-(NB % nb) // 4))
                cost = la * M * a_row + lb * src.groups * src.width * b_row + mesh + 60 * blocks
                if best is None or cost < best[0]:
                    best = cost, Plan(shape, local, acc, nb, order, wa, wb, kstep, m_tiles, n_tiles)
    return best[1]


def _walk(k, dims, first):
    """(row-major index, byte offset, is the very first) over a nest, peeling the first point if `first`."""
    if not dims:
        yield Expr(0), Expr(0), first
        return
    (n, s), rest = dims[0], dims[1:]
    inner = prod(m for m, _ in rest)
    if first:
        yield from _walk(k, rest, True)
    done = int(first)
    if n > done:
        with k.loop(n - done) as i:
            for q, b, _ in _walk(k, rest, False):
                yield (i + done) * inner + q, (i + done) * s + b, False


def _steps(k, total, step, first):
    """k.tiles with the first tile peeled if `first`."""
    done = 0
    if first:
        done = min(total, step)
        yield Expr(0), done, True
    for off, n in k.tiles(total - done, step):
        yield off + done, n, False


# ---- resident weights ---------------------------------------------------------------------------------------
def _clobbers(body):
    """Whether commands may write scratchpad rows."""
    for x in body:
        if isinstance(x, Loop):
            if _clobbers(x.body):
                return True
        elif isinstance(x, Rocc):
            if x.funct in (isa.MVIN, isa.MVIN2, isa.MVIN3, isa.PRELOAD) and not x.rs2.const & ACC:
                return True
    return False


def _is_resident(ctx, key):
    state = getattr(ctx, "resident", None)
    return (state is not None and key is not None and state[0][0] is key[0] and state[0][1:] == key[1:]
            and state[1] is ctx.k._cur and not _clobbers(ctx.k._cur[state[2]:]))


# ---- engine -------------------------------------------------------------------------------------------------
def contract(ctx, dst: View, src: Source, W: View, bias=None, act=0, scale=isa.ONE, pool=None, weight=None):
    """dst = readout(src @ W + bias), exact modulo 2**32.

    scale: f32 bits, or one per column. pool: a fusible Pool applied by the store (dst has the pooled rows).
    weight: identity under which a fully resident W may be reused by the next contraction of this kernel.
    """
    k, p = ctx.k, ctx.p
    N, full, es = dst.cols, dst.dtype == "i32", SIZE[dst.dtype]
    pl = _plan(src, N, pool)
    rows = src.image(pool.H, pool.W) if pool else ((1, 0),) + src.rows
    outer, (E0, S0), (E1, S1) = rows[:-2], rows[-2], rows[-1]
    per_group = -(-src.width // src.step)
    NB = _up(N) // DIM
    b_tiles = NB if pl.whole_b else pl.nb       # column tiles adjacent within one reduction chunk
    key = (weight, src.groups, src.width, src.step, N) if weight is not None and pl.whole_b else None
    reuse = _is_resident(ctx, key)
    runs = None if isinstance(scale, int) else _runs(scale)

    p.sync()
    k.config_ex()
    k.config_ld(S1, state=0, block_stride=pl.rows)
    k.config_ld(W.stride, state=1)
    if bias is not None:
        k.config_ld(0, state=2)
    if runs is None and not pool:
        k.config_st(dst.stride, scale_bits=scale, act=act)

    def m_tiles():
        """(first result row, byte offset, outer extent, inner extent, pooling fields) of each left tile."""
        for q, b, _ in _walk(k, outer, False):
            if pool:
                Hp, Wp = pool.out
                for ch, (o, n, y, h, up), dy in pl.shape[0]:
                    with k.loop(ch) as i:
                        for cw, (u, m, x, w, left), dx in pl.shape[1]:
                            with k.loop(cw) as j:
                                fields = dict(size=pool.size[0], stride=pool.stride[0], out_dim=Wp if Wp <= 255 else m,
                                              porows=n, pocols=m, orows=h, ocols=w, upad=up, lpad=left)
                                yield ((q * Hp + i * n + o) * Wp + j * m + u,
                                       b + (i * (dy or 0) + y) * S0 + (j * (dx or 0) + x) * S1, h, w, fields)
                continue
            for r, nr in k.tiles(E0, pl.shape[0]):
                for e, ne in k.tiles(E1, pl.shape[1]):
                    yield q * (E0 * E1) + r * E1 + e, b + r * S0 + e * S1, nr, ne, None

    def n_tiles():
        step = pl.nb * DIM
        if runs is None:
            yield from k.tiles(N, step)
        else:                                   # readout configurations differ between columns
            for n in range(0, N, step):
                yield Expr(n), min(step, N - n)

    def chunks(taps, width, first):
        """Wide reduction chunks: (weight row, source byte, local chunk index, columns, is first)."""
        for q, b, f in _walk(k, taps, first):
            for w, nw, f2 in _steps(k, width, src.step if src.split else WIDE, f):
                yield q * src.width + w, b + w, q * per_group + _div(w, src.step), nw, f2

    def load_a(at, tile, byte, kb, nw):
        nr, ne = tile[2:4]
        with k.loop(nr) as r:
            for e, n in k.tiles(ne, DIM):
                k.mvin(src.base + byte + r * S0 + e * S1, at + kb * pl.rows + r * ne + e, n, nw, 0)

    def load_b(at, row, kb, nw, n0, nn):
        for c, nc in k.tiles(nw, src.step):
            for n, w in k.tiles(nn, WIDE):
                k.mvin(W.at(row + c, n0 + n), at + (kb + _div(c, src.step)) * (b_tiles * DIM) + n, nc, w, 1)

    def out_row(row, n, accumulate=False, wide=False):
        # A pooled tile is contiguous in positions; otherwise 16-row blocks hold their column tiles side by side,
        # so one i8 store can span four of them.
        flags = ACC | (ACCUMULATE if accumulate else 0) | (FULL_ROW if wide else 0)
        return Expr(flags) + (row + _div(n, DIM) * pl.acc if pool else row * pl.nb + n)

    def block(m, n, with_a, with_b, a_at, b_at):
        (_, byte, nr, ne, _), (n0, nn) = m, n
        P = nr * ne
        if bias is not None:
            for c, nc in k.tiles(nn, DIM):
                for r, h in k.tiles(P, DIM):
                    k.mvin(bias + n0 * 4 + c * 4, out_row(r, c), h, nc, 2)

        def reduce(taps, width, first, row0, byte0):
            for row, b, kb, nw, f in chunks(taps, width, first):
                if with_b:
                    load_b(b_at, row0 + row, kb, nw, n0, nn)
                if with_a:
                    load_a(a_at, m, byte + byte0 + b, kb, nw)
                for c, nc, fresh in _steps(k, nw, src.step, f):
                    at = kb + _div(c, src.step)
                    for n1, w in k.tiles(nn, DIM):
                        for r, h, lead in _steps(k, P, DIM, True):
                            weights = b_at + at * (b_tiles * DIM) + n1 if lead else GARBAGE
                            k.preload(Expr.of(weights), out_row(r, n1, not fresh), nc if lead else DIM,
                                      w if lead else DIM, h, w)
                            k.compute(a_at + at * pl.rows + r, h, nc, accumulate=not lead)

        first = bias is None
        if not pl.kstep:
            reduce(src.taps, src.width, first, Expr(0), Expr(0))
        else:
            for q, b, f in _walk(k, src.taps, first):
                for w, nw, f2 in _steps(k, src.width, pl.kstep, f):
                    reduce((), nw, f2, q * src.width + w, b + w)
        store(m[0], P, m[4], n0, nn)

    def store(m0, P, fields, n0, nn):
        def tile(c, cols):
            if pool:
                k.mvout(dst.base + m0 * dst.stride + n0 + c, out_row(Expr(0), c), DIM, cols)
                return
            for r, h in k.tiles(P, DIM):
                k.mvout(dst.base + (m0 + r) * dst.stride + (n0 + c) * es, out_row(r, c, wide=full), h, cols)
        if runs is None:
            if pool:
                k.config_st(dst.stride, scale_bits=scale, act=act, pool=fields)
            for c, nc in k.tiles(nn, DIM if pool or full else WIDE):
                tile(c, nc)
            return
        # A store starts at column 0, so a tile with several scales is stored once per scale, each store
        # covering the columns up to the end of its run; completed in order, every column keeps its own scale.
        tiles = [(c, runs[(n0.const + c) // DIM]) for c in range(0, nn, DIM)]
        current = None
        for level in range(max(len(t) for _, t in tiles)):
            if level:
                k.fence()
            for c, t in tiles:
                if level < len(t):
                    end, bits = t[-1 - level]
                    if bits != current:
                        k.config_st(dst.stride, scale_bits=bits, act=act, pool=fields)
                        current = bits
                    tile(Expr(c), end)

    A0, B0 = Expr(0), Expr(HALF)
    if pl.order == "m":
        hoist_b = pl.whole_b and pl.m_tiles > 1 and not reuse
        if hoist_b:
            for row, _, kb, nw, _ in chunks(src.taps, src.width, False):
                load_b(B0, row, kb, nw, Expr(0), N)
        with_b = not (hoist_b or reuse)
        for m in m_tiles():
            hoist_a = pl.n_tiles > 1
            if hoist_a:
                for _, b, kb, nw, _ in chunks(src.taps, src.width, False):
                    load_a(A0, m, m[1] + b, kb, nw)
            for n in n_tiles():
                block(m, n, not hoist_a, with_b, A0, B0 + n[0] if pl.whole_b else B0)
    else:
        hoist_a = pl.whole_a and pl.n_tiles > 1
        hoist_b = not pl.kstep and pl.m_tiles > 1
        if hoist_a:
            for m in m_tiles():
                for _, b, kb, nw, _ in chunks(src.taps, src.width, False):
                    load_a(m[0] * src.chunks, m, m[1] + b, kb, nw)
        for n in n_tiles():
            if hoist_b:
                for row, _, kb, nw, _ in chunks(src.taps, src.width, False):
                    load_b(B0, row, kb, nw, *n)
            for m in m_tiles():
                block(m, n, not hoist_a, not hoist_b, m[0] * src.chunks if hoist_a else A0, B0)
    p._dirty = True
    ctx.resident = (key, k._cur, len(k._cur)) if key is not None else None


def _runs(bits):
    """Per 16-column tile, the (end column, scale bits) of each run of equal scales."""
    out = []
    for n in range(0, len(bits), DIM):
        t = []
        for j, b in enumerate(bits[n:n + DIM]):
            if t and t[-1][1] == b:
                t[-1] = (j + 1, b)
            else:
                t.append((j + 1, b))
        out.append(t)
    return out


# ---- images -------------------------------------------------------------------------------------------------
def _border(ctx, base, shape, pad, value, dtype):
    """Fill the outer (top, left, bottom, right) cells of a [B, H, W, C] image."""
    (B, H, W, C), (t, l, b, r), es = shape, pad, SIZE[dtype]
    line = W * C * es
    for rows, first in ((t, 0), (b, H - b)):
        if rows:
            ctx.p.fill(View(base + first * line, B, rows * W * C, H * line, dtype), value)
    for cells, first in ((l, 0), (r, W - r)):
        if cells:
            ctx.p.fill(View(base + first * C * es, B * H, cells * C, line, dtype), value)


def pad_image(ctx, base, shape, pad, value=0, dtype="i8"):
    """A [B, H, W, C] image surrounded by explicit cells of `value`; returns (base, padded shape)."""
    if not any(pad):
        return base, shape
    k, p, es = ctx.k, ctx.p, SIZE[dtype]
    (B, H, W, C), (t, l, b, r) = shape, pad
    big = (B, H + t + b, W + l + r, C)
    out, line = ctx.temp(big, dtype).base, big[2] * C * es
    _border(ctx, out, big, pad, value, dtype)
    inner = out + t * line + l * C * es
    p.sync()
    if big[1] == H:
        p.copy(View(inner, B * H, W * C, line, dtype), View(base, B * H, W * C, W * C * es, dtype))
    else:
        with k.loop(B) as i:
            p.copy(View(inner + i * (big[1] * line), H, W * C, line, dtype),
                   View(base + i * (H * W * C * es), H, W * C, W * C * es, dtype))
    p._dirty = True
    return out, big


def _max_of(ctx, dst: View, views):
    """dst = elementwise maximum of up to nine i8 views: each result row is one 3x3 pooling window."""
    k, p = ctx.k, ctx.p
    views = list(views) + [views[0]] * (9 - len(views))
    p.sync()
    for v in {v.stride: v for v in views}.values():
        k.config_ld(v.stride, shrink=1, block_stride=BANK // 2)
    for r, nr in k.tiles(dst.rows, DIM):
        k.config_st(dst.stride, pool=dict(size=3, stride=3, out_dim=nr, porows=1, pocols=nr, orows=3, ocols=3 * nr,
                                          upad=0, lpad=0))
        for c, nc in k.tiles(dst.cols, WIDE):
            with k.loop(nr) as i:
                for j, v in enumerate(views):
                    k.mvin(v.at(r + i, c), Expr(ACC) + j // 3 * 3 * nr + i * 3 + j % 3, 1, nc)
            for c2, n2 in k.tiles(nc, DIM):
                k.mvout(dst.at(r, c + c2), Expr(ACC) + c2 * (BANK // 2 // DIM), DIM, n2)
    p._dirty = True


def _reduce_max(ctx, dst_of, taps, loops):
    """dst = maximum over `taps` views, nine at a time, for each iteration of an outer loop of `loops`."""
    ctx.p.sync()
    done = 0
    while done < len(taps(Expr(0))):
        take = 9 if not done else 8
        ctx.p.sync()
        with ctx.k.loop(loops) as i:
            views = taps(i)[done:done + take]
            _max_of(ctx, dst_of(i), views + ([dst_of(i)] if done else []))
            ctx.p._dirty = False
        ctx.p._dirty = True
        done += take


def pool_image(ctx, out, base, shape, pool: Pool):
    """out = max pooling of an i8 [B, H, W, C] image in DRAM, any window, stride and padding."""
    k, p = ctx.k, ctx.p
    base, (B, H, W, C) = pad_image(ctx, base, shape, pool.pad, max(-128, min(127, pool.value)))
    (ph, pw), (sh, sw), (Ho, Wo) = pool.size, pool.stride, pool.out
    if ph == pw <= 3 and sh == sw <= 3:         # image tiles resident in the accumulator, one pooling store each
        blk = BANK // 2                         # rows per 16-column tile; four tiles never straddle a bank
        co = min(Wo, (WIDE - pw) // sw + 1)
        ro = min(Ho, (blk // ((co - 1) * sw + pw) - ph) // sh + 1) if Wo <= 255 else 1  # 8-bit output pitch
        p.sync()
        k.config_ld(C, shrink=1, block_stride=blk)
        with k.loop(B) as b:
            for r, nr in k.tiles(Ho, ro):
                for c, nc in k.tiles(Wo, co):
                    hi, wi = (nr - 1) * sh + ph, (nc - 1) * sw + pw
                    k.config_st(C, pool=dict(size=ph, stride=sh, out_dim=Wo if Wo <= 255 else nc, porows=nr,
                                             pocols=nc, orows=hi, ocols=wi, upad=0, lpad=0))
                    for n, nn in k.tiles(C, WIDE):
                        with k.loop(hi) as y:
                            for x, nx in k.tiles(wi, DIM):
                                k.mvin(base + ((b * H + r * sh + y) * W + c * sw + x) * C + n,
                                       Expr(ACC) + y * wi + x, nx, nn)
                        for n2, w in k.tiles(nn, DIM):
                            k.mvout(out.base + ((b * Ho + r) * Wo + c) * C + n + n2,
                                    Expr(ACC) + n2 * (blk // DIM), DIM, w)
        p._dirty = True
        return
    # separable: along the width of every input row, then down the columns
    line = ctx.temp((B, H, Wo, C), "i8").base if pw > 1 or sw > 1 else base
    if line is not base:
        _reduce_max(ctx, lambda i: View(line + i * (Wo * C), Wo, C, C),
                    lambda i: [View(base + i * (W * C) + x * C, Wo, C, sw * C) for x in range(pw)], B * H)
    size = Wo * C
    final = out.base if ph <= 9 else ctx.temp((B, Ho, Wo, C), "i8").base
    _reduce_max(ctx, lambda i: View(final + i * (Ho * size), Ho, size, size),
                lambda i: [View(line + i * (H * size) + y * size, Ho, size, sh * size) for y in range(ph)], B)
    if final is not out.base:
        p.copy(View(out.base, B * Ho, size, size), View(final, B * Ho, size, size))


# ---- readouts -----------------------------------------------------------------------------------------------
def _flat_copy(ctx, out, base):
    """Copy a tensor's storage from a temporary."""
    rows, tail = divmod(out.nbytes, WIDE)
    for n, cols, at in ((rows, WIDE, 0), (1, tail, rows * WIDE)):
        if n and cols:
            ctx.p.copy(View(out.base + at, n, cols, WIDE), View(base + at, n, cols, WIDE))


class _Words:
    """Exact int32 maps over dense kernel temporaries, four words per 16-byte row, on the i8 mesh and readout."""

    def __init__(self, ctx, nbytes):
        self.ctx, self.p, self.n = ctx, ctx.p, _up(nbytes) // DIM

    def lanes(self, base=None, stride=DIM):
        return View(base or self.ctx.temp((self.n, DIM), "i8").base, self.n, DIM, stride)

    def const(self, value):
        """A constant word in every lane group."""
        word = np.array([(value + 2**31) % 2**32 - 2**31] * 4, np.int32)
        return self.lanes(self.p.const(word.reshape(1, -1)).base, 0)

    def map(self, terms, bias=0, act=0, scale=1.0):
        """Bytes sat8(rne(relu?(sum(src @ weights) + bias) * scale)) of byte lanes."""
        out = self.lanes()
        seed = View(self.p.const(np.full((1, DIM), bias, np.int32)).base, self.n, DIM, 0, "i32")
        self.p.matmul(out, [(x, self.p.const(w)) for x, m in terms for w in _split_weights(m)], [seed] if bias else [],
                      act, f32_bits(scale))
        return out

    @staticmethod
    def pick(byte, weight=1):
        """Weights reading byte `byte` of each word (None: every lane its own byte) in all four of its lanes."""
        m = np.zeros((DIM, DIM), np.int64)
        for j in range(DIM):
            m[j if byte is None else j // 4 * 4 + byte, j] = weight
        return m

    def gate(self, x, g):
        """x where g = 127, 0 where g = 0, bytewise: relu(x + g - 127) - relu(-1 - x + g - 127) - [x < 0 and g]."""
        own = self.pick
        u = self.map([(x, own(None)), (g, own(None))], -127, act=1)
        v = self.map([(x, own(None, -1)), (g, own(None))], -128, act=1)
        s = self.map([(x, own(None, -1)), (g, own(None, 2))], -254, act=1, scale=127.0)
        return self.map([(u, own(None, 127)), (v, own(None, -127)), (s, own(None, -1))], scale=1 / 127)

    def relu(self, x):
        return self.gate(x, self.map([(x, self.pick(3))], 1, act=1, scale=127.0))

    def flip(self, x):
        """-1 - x."""
        return self.map([(x, self.pick(None, -1))], -1)

    def add(self, *terms):
        out = self.lanes()
        words = [View(t.base, self.n, 4, t.stride, "i32") for t in (out, *terms)]
        self.p.accumulate(words[0], words[1:])
        return out

    def max(self, a, b):
        """max(a, b) over the full int32 range: b + (a - b where a >= b, compared bytewise from the top)."""
        low = self.pick
        # [byte < 0] = floor((127 - byte) / 128): turns signed bytes into the unsigned digits they store
        na, nb = (self.map([(t, low(None, -2))], 127, scale=1 / 256) for t in (a, b))

        def digit(j):
            unsigned = [] if j == 3 else [(na, low(j, 256)), (nb, low(j, -256))]
            return [(a, low(j)), (b, low(j, -1)), *unsigned]
        c = self.map([(a, low(3, 256)), (b, low(3, -256)), *digit(2)])
        c = self.map([(c, low(None, 256)), *digit(1)])
        g = self.map([(c, low(None, 256)), *digit(0)], 1, act=1, scale=127.0)
        difference = self.add(a, self.flip(b), self.const(1))
        return self.add(b, self.gate(difference, g))


def relu_i32(ctx, out, src):
    """out = max(src, 0) for full-range int32 tensors (src a kernel temporary)."""
    w = _Words(ctx, src.nbytes)
    _flat_copy(ctx, out, w.relu(w.lanes(src.base)).base)


def _pool_i32(ctx, out, base, shape, pool: Pool):
    """out = max pooling of an int32 [B, H, W, C] image: a running maximum along rows, then along columns."""
    k, p = ctx.k, ctx.p
    base, (B, H, W, C) = pad_image(ctx, base, shape, pool.pad, pool.value, "i32")
    (ph, pw), (sh, sw), (Ho, Wo) = pool.size, pool.stride, pool.out

    def running(dims, taps, tap):
        cur, new = (ctx.temp(dims, "i32") for _ in range(2))
        tap(cur.base, Expr(0))
        if taps > 1:
            with k.loop(taps - 1) as x:
                k.fence()
                p._dirty = False
                tap(new.base, x + 1)
                w = _Words(ctx, cur.nbytes)
                p.copy(w.lanes(cur.base), w.max(w.lanes(new.base), w.lanes(cur.base)))
            p._dirty = True
        return cur.base

    def across(dst, x):
        p.sync()
        with k.loop(B * H) as i:
            p.copy(View(dst + i * (Wo * C * 4), Wo, C, C * 4, "i32"),
                   View(base + (i * W + x) * (C * 4), Wo, C, sw * C * 4, "i32"))
            p._dirty = False
        p._dirty = True

    size = Wo * C

    def down(dst, y):
        p.sync()
        with k.loop(B) as b:
            p.copy(View(dst + b * (Ho * size * 4), Ho, size, size * 4, "i32"),
                   View(line + (b * H + y) * (size * 4), Ho, size, sh * size * 4, "i32"))
            p._dirty = False
        p._dirty = True
    line = running((B, H, Wo, C), pw, across)
    _flat_copy(ctx, out, running((B, Ho, Wo, C), ph, down))


def _cast_i32(ctx, out, src):
    """Integer conversion of an int32 temporary to i16 (saturating) or i64 (sign extending)."""
    w = _Words(ctx, src.nbytes)
    x = w.lanes(src.base)
    if out.dtype == "i64":
        sign = w.map([(x, w.pick(3, 2))], -127, scale=1 / 256)      # floor(top byte / 128)
        low, high = np.zeros((2, DIM, 2 * DIM), np.int8)
        for j in range(2 * DIM):
            (low if j % 8 < 4 else high)[j // 8 * 4 + j % 4, j] = 1
        res = View(ctx.temp((w.n, 2 * DIM), "i8").base, w.n, 2 * DIM, 2 * DIM)
        ctx.p.matmul(res, [(x, ctx.p.const(low)), (sign, ctx.p.const(high))])
    else:
        y = w.flip(w.max(w.flip(w.max(x, w.const(-32768))), w.const(-32768)))   # ~32767 = -32768
        half = np.zeros((DIM, 8), np.int8)
        for j in range(8):
            half[j // 2 * 4 + j % 2, j] = 1
        res = View(ctx.temp((w.n, 8), "i8").base, w.n, 8, 8)
        ctx.p.matmul(res, [(y, ctx.p.const(half))])
    _flat_copy(ctx, out, res.base)


def _rescale(ctx, dst: View, src: View, scale):
    """dst = sat8(rne(src * scale)) with one scale or one per column."""
    if isinstance(scale, int):
        return ctx.p.accumulate(dst, [src], scale_bits=scale)
    start = 0
    for j in range(1, len(scale) + 1):
        if j == len(scale) or scale[j] != scale[start]:
            ctx.p.accumulate(dst.sub(0, dst.rows, start, j - start), [src.sub(0, src.rows, start, j - start)],
                             scale_bits=scale[start])
            start = j


def _finish(ctx, a, bias, out, M, N, run, what, per_run=None):
    """Lower `run` (a contraction into a view) with the epilogue `a` declares, stages in listed order.

    run(dst view, bias, act, scale, pool) applies bias, then relu, then a nonnegative scale, then a fusible pool:
    the longest prefix of the epilogue with that meaning is fused, the remaining stages are exact device passes
    over temporaries. per_run: rows of one contraction when `run` loops over several.
    """
    def decline(why):
        raise Decline(f"no lowering for {what} -> {out.shape} {out.dtype} {a}: {why}")

    stages = ["bias" if s == "bias_add" else s for s in a.get("epilogue", [])]
    if "requant" in stages:
        decline("no readout stage of this target applies an integer shift requant")
    if set(stages) - {"bias", "acc_scale", "relu", "maxpool"} or len(set(stages)) != len(stages):
        decline("epilogue is not a subset of the declared stages")
    if {"scale_numerator", "scale_denominator", "zero_point", "quant_min", "quant_max", "rounding"} & set(a):
        decline("an exact rational requantization is not a readout of this target")
    if out.dtype not in ("i8", "i16", "i32", "i64"):
        decline("the accumulator holds integers")
    if "bias" in stages and (bias is None or bias.dtype != "i32" or bias.size != N):
        decline("the bias stage needs one i32 value per column")

    scale, values = isa.ONE, [1.0]
    if "acc_scale" in stages:
        if ("acc_scale" in a) == ("acc_scale_by_column" in a):
            decline("an acc_scale stage needs exactly one of acc_scale and acc_scale_by_column")
        values = [float(v) for v in a.get("acc_scale_by_column", [a.get("acc_scale")])]
        if len(values) != (N if "acc_scale_by_column" in a else 1) or not np.isfinite(np.float32(values)).all():
            decline("scales must be finite, one per column")
        scale = [f32_bits(v) for v in values]
        scale = scale[0] if len(set(scale)) == 1 else scale
    negative = any(v < 0 for v in values)

    fused_bias, rest = stages[:1] == ["bias"], stages[stages[:1] == ["bias"]:]
    pool, shape = None, (M, N)
    if "maxpool" in stages:
        if not all(key in a for key in ("pool_in_dims", "pool_size", "pool_stride")):
            decline("maxpool needs pool_in_dims, pool_size and pool_stride")
        H, W = a["pool_in_dims"]
        pad = tuple(a.get("pool_padding", (0, 0, 0, 0)))
        if M % (H * W) or (any(pad) and "pool_pad_value" not in a):
            decline("pool_in_dims must divide the rows and padding needs pool_pad_value")
        value = a.get("pool_pad_value", 0) if any(pad) else 0
        pool = Pool(H, W, tuple(a["pool_size"]), tuple(a["pool_stride"]), pad, value)
        if min(pool.out) < 1:
            decline("the pooling window exceeds the padded image")
        shape = (M // (H * W) * prod(pool.out), N)
        # a windowed maximum commutes with later nondecreasing stages, applied to the pad value too
        later = rest[rest.index("maxpool") + 1:]
        if later and "bias" not in later and not (negative and "acc_scale" in later) and \
                (value == 0 or isinstance(scale, int) or "acc_scale" not in later):
            for st in later:
                value = max(value, 0) if st == "relu" else \
                    int(np.clip(np.rint(np.float32(value) * np.float32(values[0])), -128, 127))
            rest = [st for st in rest if st != "maxpool"] + ["maxpool"]
            pool = Pool(H, W, pool.size, pool.stride, pad, value)

    def fusible(head, tail):
        """Whether one i8 readout computes `head` and loses nothing `tail` needs."""
        exact = "acc_scale" in head or (out.dtype == "i8" and set(tail) <= {"relu", "maxpool"})
        pooled = "maxpool" not in head or (head[-1] == "maxpool" and pool.fusible("relu" in head)
                                           and (per_run or M) % (pool.H * pool.W) == 0)
        return exact and pooled and "bias" not in head and not (negative and {"relu", "acc_scale"} <= set(head))
    cut = next((n for n in range(len(rest), -1, -1) if fusible(rest[:n], rest[n:])), None)
    head, tail = rest[:cut or 0], rest[cut or 0:]
    kind = "i32" if cut is None else "i8"

    # remaining stages: (shape, dtype, lowering from the previous tensor)
    size, post = shape if "maxpool" in head else (M, N), []
    first = size, kind
    for i, st in enumerate(tail):
        if st == "bias":
            kind = "i32"
            post.append((size, kind, lambda d, s: ctx.p.accumulate(
                d.view(N), [s.view(N), View(bias.base, d.size // N, N, 0, "i32")])))
        elif st == "acc_scale":
            kind = "i8"
            post.append((size, kind, lambda d, s: _rescale(ctx, d.view(N), s.view(N), scale)))
        elif st == "relu" and kind == "i8":
            post.append((size, kind, lambda d, s: ctx.p.accumulate(d.view(N), [s.view(N)], act=1)))
        elif st == "relu":
            post.append((size, kind, lambda d, s: relu_i32(ctx, d, s)))
        else:
            image = (M // (pool.H * pool.W), pool.H, pool.W, N)
            size = shape
            covered = all(q < s for q, s in zip(pool.pad, pool.size * 2))   # every window holds a real cell
            clips = out.dtype == "i8" and set(tail[i:]) <= {"relu", "maxpool"}
            if kind == "i8" and (clips or -128 <= pool.value <= 127 or (pool.value < -128 and covered)):
                post.append((size, kind, lambda d, s: pool_image(ctx, d, s.base, image, pool)))
            else:
                if kind == "i8":
                    post.append(((M, N), "i32", lambda d, s: ctx.p.accumulate(d.view(N), [s.view(N)])))
                kind = "i32"
                post.append((size, kind, lambda d, s: _pool_i32(ctx, d, s.base, image, pool)))
    if kind != out.dtype:
        if out.dtype in ("i16", "i64") and kind == "i8":
            post.append((size, "i32", lambda d, s: ctx.p.accumulate(d.view(N), [s.view(N)])))
        convert = (lambda d, s: _cast_i32(ctx, d, s)) if out.dtype in ("i16", "i64") else \
            (lambda d, s: ctx.p.accumulate(d.view(N), [s.view(N)]))
        post.append((size, out.dtype, convert))

    cur = ctx.temp(*first) if post else out
    run(cur.view(N), bias.base if fused_bias else None, int("relu" in head), scale if "acc_scale" in head else isa.ONE,
        pool if "maxpool" in head else None)
    for i, (sh, dt, step) in enumerate(post):
        dst = out if i == len(post) - 1 else ctx.temp(sh, dt)
        step(dst, cur)
        cur = dst


# ---- operations ---------------------------------------------------------------------------------------------
def _need_i8(what, *operands):
    if any(t.dtype != "i8" for t in operands):
        raise Decline(f"no lowering for {what}: the mesh multiplies i8 operands, not {[t.dtype for t in operands]}")


def _product(ctx, lhs, weight, attrs, bias, out, what, batch=1):
    """out[b] = lhs[b] @ weight[b] for dense operands."""
    _need_i8(what, lhs, weight)
    K, N = weight.shape[-2:]
    M = lhs.size // K // batch
    if weight.size != batch * K * N or lhs.shape[-1] != K:
        raise Decline(f"no lowering for {what}: operand shapes do not contract")

    def run(dst, offset, act, scale, pool):
        if batch == 1:
            contract(ctx, dst, matrix(lhs.base, M, K), weight.view(N), offset, act, scale, pool, weight)
            return
        ctx.p.sync()
        rows = dst.rows // batch
        with ctx.k.loop(batch) as b:
            contract(ctx, dst.sub(b * rows, rows), matrix(lhs.base + b * (M * K), M, K),
                     View(weight.base + b * (K * N), K, N, N), offset, act, scale, pool)
    _finish(ctx, attrs, bias, out, batch * M, N, run, what, M)


def commit(ctx, lhs, weight, attrs, bias, out):
    _product(ctx, lhs, weight, attrs, bias, out, f"matmul {lhs.shape} @ {weight.shape}")


def _conv2d(ctx, ifm, weight, a, bias, out, what):
    _need_i8(what, ifm, weight)
    if a.get("layout", "nhwc") != "nhwc" or len(ifm.shape) != 4:
        raise Decline(f"no lowering for {what}: only the nhwc layout is defined")
    kh, kw, ci, co = a["kernel"]
    sh, sw = a.get("stride", (1, 1))
    dh, dw = a.get("dilation", (1, 1))
    pad = tuple(a.get("padding", (0, 0, 0, 0)))
    if ifm.shape[3] != ci or weight.size != kh * kw * ci * co or weight.shape[-1] != co:
        raise Decline(f"no lowering for {what}: grouped or mismatched kernels are not defined")
    batch, H, W, _ = ifm.shape
    Ho = (H + pad[0] + pad[2] - dh * (kh - 1) - 1) // sh + 1
    Wo = (W + pad[1] + pad[3] - dw * (kw - 1) - 1) // sw + 1
    if "maxpool" in a.get("epilogue", []) and list(a.get("pool_in_dims", ())) != [Ho, Wo]:
        raise Decline(f"no lowering for {what}: pool_in_dims differs from the convolution extent {[Ho, Wo]}")

    def run(dst, offset, act, scale, pool):
        base, (_, H2, W2, _) = pad_image(ctx, ifm.base, ifm.shape, pad)
        line = W2 * ci
        # a declared convolution accumulates its reduction, so a short one is split in two passes
        src = Source.of(base, [(batch, H2 * line), (Ho, sh * line), (Wo, sw * ci)],
                        [(kh, dh * line), (kw, dw * ci), (ci, 1)], split=offset is None)
        contract(ctx, dst, src, weight.view(co), offset, act, scale, pool, weight)
    _finish(ctx, a, bias, out, batch * Ho * Wo, co, run, what)


def lower(ctx, op, operands, out):
    a = {k: v for k, v in op.attrs.items() if k != "name" and not k.startswith("prov.")}
    x, w, *rest = operands
    bias = rest[0] if rest else None
    what = f"{op.name} {x.shape} {w.shape}"
    if op.name == "conv2d":
        _conv2d(ctx, x, w, a, bias, out, what)
    elif op.name == "matmul_batched":
        if x.shape[:-2] != w.shape[:-2]:
            raise Decline(f"no lowering for {what}: batch prefixes differ")
        _product(ctx, x, w, a, bias, out, what, prod(x.shape[:-2]))
    elif op.name == "attention_qk":
        _need_i8(what, x, w)
        turned = ctx.temp(w.shape[::-1], "i8")
        ctx.p.transpose(turned.view(), w.view())
        _product(ctx, x, turned, a, bias, out, what)
    elif op.name == "attention_pv":
        _product(ctx, x, w, a, bias, out, what)
    else:
        raise Decline(f"no lowering for merlin_iface.{op.name} {op.types} -> {op.out}")
