"""Device programs of fused compositions (see linalg/compositions.py for the admitted forms)."""
from __future__ import annotations

from dataclasses import replace

from ..devir import DIM, GARBAGE, acc, aff, sp, tiles
from ..linalg.compositions import Exit, digits, mesh_engine
from ..readout import Exit as StoreExit, Seed as LoadSeed
from ..registry import lowers
from .contraction import emit_matmul

A_TILES = 768            # scratchpad tiles holding A
W_BASE = A_TILES * DIM   # then 36 x 4 weight tiles, one digit weight tile, 16 x 4 residual tiles
W_KTILES = 36
I_BASE = W_BASE + 4 * W_KTILES * DIM
R_BASE = I_BASE + DIM
M_TILES = 16             # accumulator chunk: 16 x 4 tiles = 1024 rows
N_COLS = 4 * DIM


def _runs(gains):
    """[[(end column, gain)] per DIM-wide block]: maximal runs of one multiplier, last run first."""
    out = []
    for b in range(0, len(gains), DIM):
        g = gains[b: b + DIM]
        out.append([(j + 1, g[j]) for j in range(len(g) - 1, -1, -1) if j == len(g) - 1 or g[j] != g[j + 1]])
    return out


def _chunks(n, t):
    """[(start, size)] covering n in steps of t."""
    return [(s, min(t, n - s)) for s in range(0, n, t)]


def _blocks(k, n, t):
    """Iterate (affine start, size) over n in steps of t: one device loop for the full blocks, then the tail."""
    for s, count, size in tiles(n, t):
        with k.loop(count) as i:
            yield s + i * t, size


def _columns(k, u, t):
    """As _blocks over the output columns: (start, size, first column).  A loop never mixes column patterns, so
    column-dependent parameters may be read at the constant first column."""
    lists = [e.gains for e in u.exits if e.gains] + ([u.load_scales] if u.load_scales else [])
    groups = []
    for s, size in _chunks(u.n, t):
        g = [x[s: s + size] for x in lists]
        if groups and groups[-1][2:] == [size, g]:
            groups[-1][1] += 1
        else:
            groups.append([s, 1, size, g])
    for s, count, size, _ in groups:
        with k.loop(count) as i:
            yield s + i * t, size, s


def _store(cx, u, bi, m0, mn, j0, jn, first):
    """Every exit of acc tile (i, j) at row (j*M_TILES + i)*DIM, for the rows m0.. and columns j0.. of batch bi."""
    k = cx.k
    for e in u.exits:
        es = 4 if e.dtype == "i32" else 1
        y = cx.buf(e.dst).at(bi * (u.m * u.n * es))

        def rows(b, cols):
            for i0, ni, im in tiles(mn, DIM):
                with k.loop(ni) as i:
                    k.mvout(y + ((m0 + i0 + i * DIM) * u.n + j0 + b * DIM) * es,
                            acc(i * DIM + i0 + b * M_TILES * DIM, full=e.dtype == "i32"), cols, im)

        # A store starts at lane 0: a multiplier change inside a block rewrites the shorter prefix after it.
        if e.live_columns:
            live = cx.buf(e.live)
            for b, (s, size) in enumerate(_chunks(jn, DIM)):
                for end in range(size, 0, -1):
                    if end != size:
                        k.fence()
                    k.config_st(u.n, act=int(e.relu), scale=live.at((j0 + s + end - 1) * 4))
                    rows(b, end)
            continue
        if e.gains is None:
            k.config_st(u.n * es, act=int(e.relu), scale=cx.buf(e.live).at(0) if e.live else 1.0)
        last = None
        for b, runs in enumerate(_runs(e.gains[first: first + jn] if e.gains else [None] * jn)):
            for end, g in runs:
                if end != runs[0][0]:
                    k.fence()
                if g is not None and g != last:
                    k.config_st(u.n, act=int(e.relu), scale=g)
                    last = g
                rows(b, end)


def _a_batch(u):
    """Bytes between the batches of A, 0 when every batch reads the same operand."""
    return 0 if u.repeat_a else u.m * u.k


def _w_batch(u):
    return 0 if u.repeat_w else u.k * u.n


def _load_a(cx, at, cols, m0, mn, k0, kn, nk, base=0):
    """A[m0.., k0..] into tiles (i, k) at row base + (i*nk + k)*DIM, 64 bytes per command."""
    k = cx.k
    k.config_ld(cols, id=0)
    for i0, ni, im in tiles(mn, DIM):
        with k.loop(ni) as i:
            for c0, nc, cn in tiles(kn, N_COLS):
                with k.loop(nc) as c:
                    k.mvin(at + ((m0 + i0 + i * DIM) * cols + k0 + c0 + c * N_COLS),
                           sp(base + (i * DIM + i0) * nk + c0 + c * N_COLS), cn, im, id=0)


def _uniform_rows(cx, u):
    """The one row of a literal W whose rows are all equal, else None."""
    if u.literal_w is None or (u.literal_w != u.literal_w[:1]).any():
        return None
    return cx.k.const(cx.tensor(u.w).data[: u.n], "row")


def _mac(cx, u, bi, m0, mn, j0, jn, resident, seeded, row):
    """acc[m0.., j0..] (+)= A @ W, weight stationary. `resident`: all of A's rows are already loaded."""
    k, w = cx.k, cx.buf(u.w).at(bi * _w_batch(u)) if row is None else None
    nk = min((u.k + DIM - 1) // DIM, A_TILES // M_TILES if not resident else A_TILES)
    first = not seeded
    for ka, kan in _chunks(u.k, nk * DIM):
        if not resident:
            _load_a(cx, cx.buf(u.a).at(bi * _a_batch(u)), u.k, m0, mn, ka, kan, nk)
        if row is not None:
            k.config_ld(0, id=1)
            k.mvin(row.at(j0), sp(W_BASE), jn, min(DIM, kan), id=1)
        else:
            k.config_ld(u.n, id=1)

        def steps(kb, kt, kn, wt, accumulate):
            """One mesh pass per output tile; kb affine first K of the tile, wt its weight row."""
            for j, jc in _chunks(jn, DIM):
                for i0, ni, im in tiles(mn, DIM):
                    if i0 == 0:
                        k.preload(sp(wt + j), acc(j * M_TILES, accumulate), jc, kn, jc, min(mn, DIM))
                        k.compute(sp(kt), kn, min(mn, DIM), GARBAGE, jc, min(mn, DIM))
                        if ni == 1:
                            continue
                        with k.loop(ni - 1) as i:
                            k.preload(GARBAGE, acc((i + 1) * DIM + j * M_TILES, accumulate), jc, kn, jc, im)
                            k.compute(sp((i + 1) * DIM * nk + kt), kn, im, GARBAGE, jc, im, reuse=True)
                    else:
                        k.preload(GARBAGE, acc(i0 + j * M_TILES, accumulate), jc, kn, jc, im)
                        k.compute(sp(i0 * nk + kt), kn, im, GARBAGE, jc, im, reuse=True)

        for b, bn in _chunks(kan, W_KTILES * DIM):
            if row is None:
                for r0, nr, rn in tiles(bn, DIM):
                    with k.loop(nr) as r:
                        k.mvin(w + ((ka + b + r0 + r * DIM) * u.n + j0), sp(W_BASE + (r0 + r * DIM) * 4), jn, rn, id=1)
            for r0, nr, rn in tiles(bn, DIM):
                at = lambda r: W_BASE + (0 if row is not None else (r0 + r * DIM) * 4)
                if first:
                    steps(None, b + r0, rn, at(0), False)
                    first = False
                    if nr > 1:
                        with k.loop(nr - 1) as r:
                            steps(None, b + r0 + (r + 1) * DIM, rn, at(r + 1), True)
                else:
                    with k.loop(nr) as r:
                        steps(None, b + r0 + r * DIM, rn, at(r), True)


def _extend(cx, u, bi, m0, mn, j0, jn):
    """acc += c * R through [R] @ [d*I]: only the diagonal block of each weight tile is nonzero."""
    k = cx.k
    for r, c in u.extension:
        nk = N_COLS // DIM
        _load_a(cx, cx.buf(r).at(bi * (u.m * u.n)), u.n, m0, mn, j0, jn, nk, R_BASE)
        ds = digits(c)
        for v in sorted(set(ds)):
            eye = b"".join(bytes((v & 255) if a == b else 0 for b in range(DIM)) for a in range(DIM))
            k.config_ld(DIM, id=1)
            k.mvin(k.const(eye, "digit").at(0), sp(I_BASE), DIM, min(DIM, jn), id=1)
            for j, jc in _chunks(jn, DIM):
                for i0, ni, im in tiles(mn, DIM):
                    with k.loop(ni) as i:
                        for _ in range(ds.count(v)):
                            k.preload(sp(I_BASE), acc(i * DIM + i0 + j * M_TILES, True), jc, jc, jc, im)
                            k.compute(sp(R_BASE + (i * DIM + i0) * nk + j), jc, im, GARBAGE, jc, im)


def _output_stationary(cx, u, bi, row):
    """Every element's whole K stays in its PE; the result leaves once, into the accumulator."""
    k, a, w = cx.k, cx.buf(u.a).at(bi * _a_batch(u)), cx.buf(u.w).at(0) if row is None else None
    span = 4 * W_KTILES * DIM                            # K extent of A held at once, one row tile
    chunks = _chunks(u.k, span)

    def load(m0, mn, b, bn):
        for c0, nc, cn in tiles(bn, N_COLS):
            with k.loop(nc) as c:
                k.mvin(a + (m0 * u.k + b + c0 + c * N_COLS), sp(c0 + c * N_COLS), cn, mn, id=0)

    k.config_ex(dataflow=0)
    k.config_ld(u.k, id=0)
    k.config_ld(0 if row is not None else u.n, id=1)
    for m0, mn in _blocks(k, u.m, DIM):
        if len(chunks) == 1:
            load(m0, mn, 0, u.k)
        for j0, jn, first in _columns(k, u, DIM):
            if row is not None:
                k.mvin(row.at(j0), sp(W_BASE), jn, DIM, id=1)
            for b, bn in chunks:
                if len(chunks) > 1:
                    load(m0, mn, b, bn)
                if row is None:
                    for r0, nr, rn in tiles(bn, DIM):
                        with k.loop(nr) as r:
                            k.mvin(w + ((b + r0 + r * DIM) * u.n + j0), sp(W_BASE + r0 + r * DIM), jn, rn, id=1)

                def step(at, kn, fresh=False, last=False):
                    k.preload(GARBAGE, acc(0) if last else GARBAGE, jn, mn, jn, mn)
                    k.compute(sp(at), kn, mn, sp(W_BASE + (0 if row is not None else at)), jn, kn, reuse=not fresh)

                parts = _chunks(bn, DIM)
                head, tail = b == 0, b + bn == u.k
                if head:                                  # K > DIM: the first pass is never the last one
                    step(0, parts.pop(0)[1], fresh=True)
                end = parts.pop() if tail else None
                for s, sn in _chunks(len(parts), 64):     # short nests, so a small output costs no arithmetic
                    with k.loop(sn) as t:
                        step(parts[s][0] + t * DIM, DIM)
                if end:
                    step(end[0], end[1], last=True)
            _store(cx, u, bi, m0, mn, j0, jn, first)
    k.config_ex()


def _requantized(cx, u, x, side):
    """Scratch copy of int8 operand x with sat8(rne(f32(x) * scale[column])), one store per multiplier."""
    k, out = cx.k, cx.p.fresh("scratch")
    cx.p.add(out, (u.m, u.n), "i8", "scratch")
    v = replace(u, exits=[Exit(out, "i8", gains=[s[side] for s in u.load_scales])], load_scales=None)
    k.config_ld(u.n, shrink=True, block_stride=M_TILES * DIM, id=0)
    for m0, mn in _blocks(k, u.m, M_TILES * DIM):
        for j0, jn, first in _columns(k, v, N_COLS):
            for i0, ni, im in tiles(mn, DIM):
                with k.loop(ni) as i:
                    k.mvin(x.at((m0 + i0 + i * DIM) * u.n + j0), acc(i * DIM + i0), jn, im, id=0)
            _store(cx, v, 0, m0, mn, j0, jn, first)
    return cx.buf(out)


def _operand_sum(cx, u):
    """Two scaled int8 loads meet in the accumulator; one readout."""
    k = cx.k
    l, r = cx.buf(u.a), cx.buf(u.w)
    uniform = len(set(u.load_scales)) == 1

    def scales(j):
        for id, scale in enumerate(u.load_scales[j]):
            k.config_ld(u.n, scale=scale, shrink=True, block_stride=M_TILES * DIM, id=id)

    if uniform:
        scales(0)
    elif any(u.load_scales[j] != u.load_scales[j - 1] for j in range(1, u.n) if j % DIM):
        # A load starts at lane 0, so multipliers changing inside a block cannot meet in one accumulating load:
        # each operand is scaled, rounded and saturated by its own store first (the same f32 product).
        l, r = _requantized(cx, u, l, 0), _requantized(cx, u, r, 1)
        k.fence()
        u = replace(u, load_scales=[(1.0, 1.0)] * u.n)
        uniform = True
        scales(0)
    # The mesh initializes the accumulator (0 @ 0), then both operands arrive as accumulating scaled loads.
    k.config_ld(0, id=2)
    k.mvin(0, sp(0), DIM, DIM, id=2)
    fresh = True
    for m0, mn in _blocks(k, u.m, M_TILES * DIM):
        for j0, jn, first in _columns(k, u, N_COLS if uniform else DIM):
            if not uniform:
                scales(first)
            for j, jc in _chunks(jn, DIM):
                for i0, ni, im in tiles(mn, DIM):
                    with k.loop(ni) as i:
                        k.preload(sp(0) if fresh else GARBAGE, acc(i * DIM + i0 + j * M_TILES), jc, DIM, jc, im)
                        k.compute(sp(0), DIM, im, GARBAGE, jc, im, reuse=not fresh)
                    fresh = False
            for id, x in ((0, l), (1, r)):
                for i0, ni, im in tiles(mn, DIM):
                    with k.loop(ni) as i:
                        k.mvin(x.at((m0 + i0 + i * DIM) * u.n + j0), acc(i * DIM + i0, accumulate=True), jn, im, id=id)
                if id == 0:
                    k.fence()                       # the second accumulating load overlaps the first one
            _store(cx, u, 0, m0, mn, j0, jn, first)


def _seeds(cx, u, bi, m0, mn, j0, jn):
    """The first seed initializes the accumulator block, later ones add to it."""
    k = cx.k
    for n, s in enumerate(u.seeds):
        k.config_ld(s.row, block_stride=M_TILES * DIM, id=2)
        if n:
            k.fence()
        for i0, ni, im in tiles(mn, DIM):
            with k.loop(ni) as i:
                k.mvin(cx.buf(s.name).at(bi * s.batch + (m0 + i0 + i * DIM) * s.row + j0 * 4),
                       acc(i * DIM + i0, accumulate=n > 0), jn, im, id=2)


def _loaded(cx, u):
    """An accumulator made of int32 loads alone, and its readouts."""
    for m0, mn in _blocks(cx.k, u.m, M_TILES * DIM):
        for j0, jn, first in _columns(cx.k, u, N_COLS):
            _seeds(cx, u, 0, m0, mn, j0, jn)
            _store(cx, u, 0, m0, mn, j0, jn, first)


def _shared_input(cx, us, bi):
    """Weight-stationary contractions of one operand A, which is loaded once when it fits."""
    k, a, m, kk = cx.k, us[0].a, us[0].m, us[0].k
    kt = (kk + DIM - 1) // DIM
    resident = kt <= A_TILES
    rows = [_uniform_rows(cx, u) for u in us]
    step = min(M_TILES, A_TILES // kt) if resident else M_TILES
    for m0, mn in _blocks(k, m, step * DIM):
        if resident:
            _load_a(cx, cx.buf(a).at(bi * _a_batch(us[0])), kk, m0, mn, 0, kk, kt)
        for u, row in zip(us, rows):
            for j0, jn, first in _columns(k, u, N_COLS):
                _seeds(cx, u, bi, m0, mn, j0, jn)
                _mac(cx, u, bi, m0, mn, j0, jn, resident, bool(u.seeds), row)
                if u.extension:
                    _extend(cx, u, bi, m0, mn, j0, jn)
                _store(cx, u, bi, m0, mn, j0, jn, first)


def _engine(cx, u, bi):
    """One contraction through the shared mesh engine."""
    exits = []
    for e in u.exits:
        es = 4 if e.dtype == "i32" else 1
        live = cx.buf(e.live).at(0) if e.live else None
        gains = live if e.live_columns else tuple(e.gains) if e.gains and len(set(e.gains)) > 1 else None
        scale = live if e.live and not e.live_columns else e.gains[0] if e.gains else 1.0
        exits.append(StoreExit(cx.buf(e.dst).at(bi * (u.m * u.n * es)), u.n * es, e.dtype, scale, gains, e.relu))
    seed = LoadSeed(cx.buf(u.seeds[0].name).at(bi * u.seeds[0].batch), u.seeds[0].row) if u.seeds else None
    emit_matmul(cx, cx.buf(u.a).at(bi * _a_batch(u)), u.k, cx.buf(u.w).at(bi * _w_batch(u)), u.k if u.w_swapped else u.n,
                u.m, u.k, u.n, seed, exits, w_transposed=u.w_swapped)


@lowers("composition")
def _composition(cx, op):
    units = op.attrs["units"]
    if units[0].producer == "operand_sum":
        return _operand_sum(cx, units[0])
    if units[0].producer == "load":
        return _loaded(cx, units[0])
    with cx.k.loop(units[0].b) as bi:
        cx.k.fence()
        if units[0].dataflow == "OS":
            _output_stationary(cx, units[0], bi, _uniform_rows(cx, units[0]))
        elif mesh_engine(units):
            _engine(cx, units[0], bi)
        else:
            _shared_input(cx, units, bi)


@lowers("transpose_i8")
def _transpose(cx, op):
    """dst[b, q, p] = src[b, p, q]: each 16x16 tile is a transposed weight under the identity."""
    k, (nb, np, nq) = cx.k, op.attrs["shape"]
    x, y = cx.buf(op.operands["src"]), cx.buf(op.dst)
    eye = b"".join(bytes(int(a == b) for b in range(DIM)) for a in range(DIM))
    k.config_ex(b_transpose=1)
    k.config_ld(DIM, id=1)
    k.mvin(k.const(eye, "eye").at(0), sp(N_COLS), DIM, DIM, id=1)
    # A transposed preload reads whole tiles; lanes outside the payload meet only zeros of the identity.
    k.config_ld(nq, id=0)
    k.mvin(0, sp(0), N_COLS, DIM, id=0)
    k.fence()
    k.config_st(np)
    with k.loop(nb) as b:
        for p, pn in _blocks(k, np, DIM):
            for q, qn in _blocks(k, nq, N_COLS):
                k.mvin(x.at(b * (np * nq) + p * nq + q), sp(0), qn, pn, id=0)
                for j, jn in _chunks(qn, DIM):
                    k.preload(sp(j), acc(j), DIM, DIM, pn, jn)
                    k.compute(sp(N_COLS), DIM, jn, GARBAGE, DIM, jn)
                for j, jn in _chunks(qn, DIM):
                    k.mvout(y.at(b * (np * nq) + (q + j) * np + p), acc(j), pn, jn)
    k.config_ex()


@lowers("spread_i32")
def _spread(cx, op):
    """dst[m, j] = src[m]: single-lane stores build 16 columns, which then fill the remaining ones."""
    k, (m, n) = cx.k, op.attrs["shape"]
    x, y = cx.buf(op.operands["src"]), cx.buf(op.dst)
    k.config_ld(4, id=0)
    k.config_st(n * 4)
    for m0, mn in _blocks(k, m, DIM):
        k.mvin(x.at(m0 * 4), acc(0), 1, mn, id=0)
        with k.loop(min(n, DIM)) as j:
            k.mvout(y.at((m0 * n + j) * 4), acc(0, full=True), 1, mn)
    if n <= DIM:
        return
    k.fence()
    k.config_ld(n * 4, id=0)
    for m0, mn in _blocks(k, m, DIM):
        k.mvin(y.at(m0 * n * 4), acc(0), DIM, mn, id=0)
        for j, jn in _blocks(k, n - DIM, DIM):
            k.mvout(y.at((m0 * n + DIM + j) * 4), acc(0, full=True), jn, mn)


@lowers("expand_i32")
def _expand(cx, op):
    """dst[i0, .., in] = src[sum(i * stride)] for int32 words: any storage order, stride 0 repeats."""
    k, dims = cx.k, []
    x, y = cx.buf(op.operands["src"]), cx.buf(op.dst)
    at = 4
    for size, stride in reversed(list(zip(op.attrs["sizes"], op.attrs["strides"]))):
        if size == 1:
            continue
        if dims and dims[0][1] * dims[0][0] == stride and dims[0][2] * dims[0][0] == at:
            dims[0] = (dims[0][0] * size, dims[0][1], dims[0][2])
        else:
            dims.insert(0, (size, stride, at))
        at *= size
    wide = bool(dims) and dims[-1][1] == 4               # neighbours in dst are neighbours in src
    lanes = dims.pop()[0] if wide else 1
    rows = dims.pop() if dims else (1, 0, 0)
    k.config_ld(rows[1], id=0)
    k.config_st(rows[2])

    def nest(outer, src, dst):
        if outer:
            size, s, d = outer[0]
            with k.loop(size) as i:
                nest(outer[1:], src + i * s, dst + i * d)
            return
        for r, rn in _blocks(k, rows[0], DIM):
            for j, jn in _blocks(k, lanes, DIM):
                k.mvin(x.at(src + r * rows[1] + j * 4), acc(0), jn, rn, id=0)
                k.mvout(y.at(dst + r * rows[2] + j * 4), acc(0, full=True), jn, rn)

    nest(dims, aff(0), aff(0))
