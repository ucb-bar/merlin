"""Affine strided copies on the DMA: every movement is a list of `Region`s handed to `emit_copy`.

    emit_copy(cx_or_kernel, regions)

A region writes `prod(n) * elem` bytes: for every index vector i

    dst[dst_off + sum(i_d * D_d)]  <-  src[src_off + sum(i_d * S_d)]        (elem bytes, little endian)

`dims` is any-order `(n, D, S)` with strides in BYTES; D and S may be negative and S may be 0 (broadcast).
`src` is a `Buf`, `None` (zeros) or `bytes` (one element's bit pattern, a constant fill).
`mode` is "raw" (bits unchanged), "widen" (i8 -> i32 through the accumulator; elem is 1, D counts i32 bytes)
or a float s: i8 -> clamp(RNE(f32(x) * s)) through the accumulator readout (see `readout_scale_for`).

Contract: destinations of one call are disjoint and no region reads what another one writes; the caller puts
`k.fence()` between two calls when the second reads DRAM written by the first. Configurations are issued here
(load id 0, store); scratchpad (and for widen/scale the accumulator) contents are clobbered. No mesh work,
unit load scale, no pooling, nonnegative strides. `emit_copy(..., dry=True)` only returns the command count.

How a region becomes commands: unit dims go away, contiguous dims merge into the byte run W, then the cheapest
of these tilings is chosen by counting commands (`_best`):
  rows(x)    one mvin of 16 rows along x, up to 64 bytes wide; one 16-row mvout per 16 bytes of the run;
  gather(x)  source elements contiguous along x: the four blocks of one mvin overlap so that lane 0 of up to
             64 scratchpad rows receives 64 consecutive elements;
  rev(x)     x runs backwards: single-row loads placed in descending scratchpad rows, stores of up to 16 rows;
  pack(x..)  small dims contiguous in the destination only: several loads fill the 16 rows of one store;
  +blocks(z) the four blocks of the mvin serve four positions of another dim z (source stride divides 16).
Broadcast dims reuse what was loaded.  Costly
reversals take two passes through a temporary (`_two_pass`).  Tails are
separate sub-boxes, so every nest is uniform.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from .devir import ACC_ROWS, DIM, SP_ROWS, Buf, acc, aff, sp

# Measured: Spike aborts (exit 255) on an mvout from scratchpad row 1024 or above (1008 passes). Loads into such rows and
# mesh reads of them pass, and the RTL has 16384 rows; every row a copy loads is stored, so batches stay below 1024.
_BATCH_ROWS = min(1024, SP_ROWS)
_MAX_PATTERNS = 32                     # distinct constant fills of one call; each keeps 16 scratchpad rows


@dataclass(frozen=True)
class Region:
    dst: Buf
    dst_off: int
    src: object                        # Buf | bytes (one element) | None (zeros)
    src_off: int
    dims: tuple                        # ((n, D, S), ...) in bytes
    elem: int                          # source element bytes
    mode: object = "raw"


@dataclass(frozen=True)
class _Leaf:
    outer: tuple      # ((count, D, S), ...) loops around loads and stores
    loads: tuple      # ((src_off, row, cols, rows), ...)
    ld_stride: int
    block_stride: int
    groups: tuple     # ((replay loops ((count, D), ...), ((dst_off, row, cols, rows), ...)), ...)
    st_stride: int
    rows: int         # local rows used

    def commands(self) -> int:
        n = len(self.loads)
        for loops, stores in self.groups:
            c = len(stores)
            for cnt, _ in loops:
                c *= cnt
            n += c
        for cnt, _, _ in self.outer:
            n *= cnt
        return n

    def weight(self):
        beats = sum(r * ((c + 15) // 16) for _, _, c, r in self.loads)
        for cnt, _, _ in self.outer:
            beats *= cnt
        return (self.commands(), beats)


def _cost(leaves):
    w = [x.weight() for x in leaves]
    return (sum(a for a, _ in w), sum(b for _, b in w), len(leaves))


def _replace(dims, i, new):
    return dims[:i] + ((new,) if new is not None and new[0] > 1 else ()) + dims[i + 1:]


def _normalize(dims, elem, fill):
    """-> (dst shift, src shift, dims with D > 0, run width). Strides are in lanes/bytes, one unit per lane."""
    d0 = s0 = 0
    out = []
    for n, d, s in dims:
        if n == 1:
            continue
        if fill:
            s = 0
        if d == 0:
            raise ValueError("a copy destination dim needs a nonzero stride")
        if d < 0:
            d0, s0, d, s = d0 + d * (n - 1), s0 + s * (n - 1), -d, -s
        out.append((n, d, s))
    w, again = elem, True
    while again:
        again = False
        for i, (n, d, s) in enumerate(out):
            if d == w and (fill or s == w):
                w *= n
                del out[i]
                again = True
                break
    again = True
    while again:
        again = False
        for i, (n1, d1, s1) in enumerate(out):
            for j, (n2, d2, s2) in enumerate(out):
                if i != j and d1 == d2 * n2 and s1 == s2 * n2:
                    out[j] = (n1 * n2, d2, s2)
                    del out[i]
                    again = True
                    break
            if again:
                break
    out.sort(key=lambda t: (-t[1], t[2]))
    return d0, s0, tuple(out), w


def _pieces(w):
    return [(p, min(DIM, w - p)) for p in range(0, w, DIM)]


@lru_cache(maxsize=4096)
def _best(dims, w, fill, d0=0, s0=0, split=True):
    """Cheapest list of leaves for one box whose run is `w` lanes."""
    options = []
    if split and w > DIM:
        for cw in ((DIM,) if fill else (64, 48, 32, 16)):
            if cw < w:
                full = _best(dims + ((w // cw, cw, cw),) if w // cw > 1 else dims, cw, fill, d0, s0, False)
                rest = _best(dims, w % cw, fill, d0 + w // cw * cw, s0 + w // cw * cw, True) if w % cw else ()
                options.append(full + rest)
    if w <= (DIM if fill else 64):
        for x in [None] + list(range(len(dims))):
            options += _row_schemes(dims, x, w, fill, d0, s0)
        if not fill:
            options += [o for x in range(len(dims)) if (o := _pack(dims, x, w, d0, s0))]
    return min(options, key=_cost)


def _row_schemes(dims, x, w, fill, d0, s0):
    out = []
    n, dx, sx = dims[x] if x is not None else (1, 0, 0)

    def tiled(t, build):
        """Uniform tiles of t along x, the remainder as its own box."""
        if n % t == 0 or sx == 0 and not fill:
            return build(dims, d0, s0)
        cut = n // t * t
        return (build(_replace(dims, x, (cut, dx, sx)) if cut > 1 else _replace(dims, x, None), d0, s0, cut)
                + _best(_replace(dims, x, (n - cut, dx, sx)), w, fill, d0 + cut * dx, s0 + cut * sx, False))

    if sx >= 0:
        t = min(DIM, n)
        out.append(tiled(t, lambda ds, d, s, nn=n: _rows(ds, x, nn, t, w, fill, d, s)))
        if sx in (1, 2) and w <= DIM and not fill:
            m = DIM // sx
            for g in (4, 3, 2):
                if n >= m * g and (m * g) % DIM == 0:
                    out.append(tiled(m * g, lambda ds, d, s, nn=n, g=g: _gather(ds, x, nn, m, g, w, d, s)))
    else:
        t = min(DIM, n)
        out.append(tiled(t, lambda ds, d, s, nn=n: _rows(ds, x, nn, t, w, fill, d, s)))
        if DIM % -sx == 0 and w <= DIM:
            m = DIM // -sx
            if n > m:
                tile = min(4 * m, n)
                out.append(tiled(tile, lambda ds, d, s, nn=n: _rev_blocks(ds, x, nn, m, tile, w, d, s)))
    # Blocks along another dim z.
    seen = set()
    if w <= DIM and not fill:
        for z, (nz, dz, sz) in enumerate(dims):
            if z == x or sz == 0 or DIM % abs(sz):
                continue
            m = DIM // abs(sz)
            g = min(4, nz // m)
            if g < 2:
                continue
            cut = nz // (m * g) * (m * g)
            t = min(DIM, n)
            if n % t and sx != 0:
                cut_x = n // t * t
                if (x, cut_x) not in seen:
                    seen.add((x, cut_x))
                    out.append(_best(_replace(dims, x, (cut_x, dx, sx)), w, fill, d0, s0, False)
                               + _best(_replace(dims, x, (n - cut_x, dx, sx)), w, fill, d0 + cut_x * dx, s0 + cut_x * sx, False))
                continue
            full = _z_blocks(dims, x, n, t, z, cut, m, g, w, d0, s0)
            rest = _best(_replace(dims, z, (nz - cut, dz, sz)), w, fill, d0 + cut * dz, s0 + cut * sz, False) if nz > cut else ()
            out.append(full + rest)
    return out


def _loops(dims, skip):
    """(loops around the loads, replay loops around the stores)."""
    rest = [t for i, t in enumerate(dims) if i not in skip]
    return tuple(t for t in rest if t[2] != 0), tuple((n, d) for n, d, s in rest if s == 0)


def _x_tiles(n, dx, sx, t):
    """Loops of an exact multiple of t along the row dim."""
    return ((n // t, dx * t, sx * t),) if n // t > 1 else ()


def _rows(dims, x, n, t, w, fill, d0, s0):
    """Row dim x (None: a single row). Forward: one load of t rows; backward: t single-row loads."""
    if x is None:
        dx = sx = 0
        outer, replay = _loops(dims, ())
    else:
        i = x if n > 1 else None  # a dim of one is not in dims any more
        dx, sx = dims[i][1:] if i is not None else (0, 0)
        outer, replay = _loops(dims, () if i is None else (i,))
    st = [(d0 + p, p, c, t) for p, c in _pieces(w)]
    if fill:
        loops = tuple((c, d) for c, d, _ in outer) + replay
        loops += tuple((c, d) for c, d, _ in _x_tiles(n, dx, 0, t))
        return (_Leaf((), (), 0, DIM, ((loops, tuple(st)),), dx, 0),)
    if sx == 0:
        groups = [(replay + tuple((c, d) for c, d, _ in _x_tiles(n // t * t, dx, 0, t)), tuple(st))]
        if n % t:
            groups.append((replay, tuple((d0 + n // t * t * dx + p, p, c, n % t) for p, c in _pieces(w))))
        return (_Leaf(outer, ((s0, 0, w, t),), 0, DIM, tuple(groups), dx, DIM * len(st)),)
    outer += _x_tiles(n, dx, sx, t)
    ld = ((s0, 0, w, t),) if sx > 0 else tuple((s0 + r * sx, r, w, 1) for r in range(t))
    return (_Leaf(outer, ld, max(sx, 0), DIM, ((replay, tuple(st)),), dx, DIM * len(st)),)


def _gather(dims, x, n, m, g, w, d0, s0):
    _, dx, sx = dims[x]
    outer, replay = _loops(dims, (x,))
    t = m * g
    st = tuple((d0 + r * dx, r, w, DIM) for r in range(0, t, DIM))
    return (_Leaf(outer + _x_tiles(n, dx, sx, t), ((s0, 0, DIM * (g - 1) + w, m),), sx, m, ((replay, st),), dx, t),)


def _rev_blocks(dims, x, n, m, t, w, d0, s0):
    """Tiles of t <= 4*m reversed positions: load i holds source positions i, i+m, i+2m, ... in its blocks."""
    _, dx, sx = dims[x]
    outer, replay = _loops(dims, (x,))
    low = s0 + sx * (t - 1)
    ld = tuple((low - sx * i, m - 1 - i, DIM * ((t - 1 - i) // m) + w, 1) for i in range(m))
    st = []
    for b in range(0, t, m):
        k = min(m, t - b)
        st.append((d0 + (t - b - k) * dx, DIM * (b // m) + m - k, w, k))
    return (_Leaf(outer + _x_tiles(n, dx, sx, t), ld, 0, DIM, ((replay, tuple(st)),), dx, DIM * len(st)),)


def _pack(dims, x, w, d0, s0):
    """Rows along x and then along the dims continuing it in the destination (D_y = D_x * n_x, ...), up to 16 in all:
    several small loads fill consecutive local rows, one store takes them.  The source strides are free."""
    n, dx, sx = dims[x]
    used, extent, combos, rest = {x}, n, [(0, 0)], ()
    while extent <= DIM // 2:
        y = next((i for i, t in enumerate(dims) if i not in used and t[1] == dx * extent), None)
        if y is None:
            break
        ny, dy, sy = dims[y]
        q = min(ny, DIM // extent)
        if q < ny:
            cut = ny // q * q
            if cut < ny:
                rest = _best(_replace(dims, y, (ny - cut, dy, sy)), w, False, d0 + cut * dy, s0 + cut * sy, False)
            if cut > q:
                dims = dims + ((cut // q, dy * q, sy * q),)
        combos = [(r + i * extent, s + i * sy) for i in range(q) for r, s in combos]
        used.add(y)
        extent *= q
        if q < ny:
            break
    if len(combos) == 1:
        return None
    outer, replay = _loops(dims, used)
    if sx >= 0:
        ld = tuple((s0 + s, r, w, n) for r, s in combos)
    else:
        ld = tuple((s0 + s + i * sx, r + i, w, 1) for r, s in combos for i in range(n))
    st = tuple((d0 + p, p, c, extent) for p, c in _pieces(w))
    return (_Leaf(outer, ld, max(sx, 0), DIM, ((replay, st),), dx, DIM * len(st)),) + rest


def _z_blocks(dims, x, n, t, z, nz, m, g, w, d0, s0):
    """Row dim x as in `_rows`; the g blocks of every load hold z positions m apart."""
    _, dz, sz = dims[z]
    if sz < 0:  # walk z so that the source ascends; stores address every z on its own
        d0, s0, dz, sz = d0 + dz * (nz - 1), s0 + sz * (nz - 1), -dz, -sz
    dx, sx = dims[x][1:] if x is not None else (0, 0)
    outer, replay = _loops(dims, (z,) if x is None else (x, z))
    if nz // (m * g) > 1:
        outer += ((nz // (m * g), dz * m * g, sz * m * g),)
    full = n // t * t
    if sx == 0:
        tiles = tuple((c, d) for c, d, _ in _x_tiles(full, dx, 0, t))
    else:
        tiles = ()
        outer += _x_tiles(full, dx, sx, t)
    if m > 1:
        outer += ((m, dz, sz),)  # z0: one load (or t single-row loads) and its g stores per step
    cols = DIM * (g - 1) + w
    ld = ((s0, 0, cols, t),) if sx >= 0 else tuple((s0 + r * sx, r, cols, 1) for r in range(t))
    st = tuple((d0 + m * b * dz, DIM * b, w, t) for b in range(g))
    groups = [(replay + tiles, st)]
    if n > full:
        groups.append((replay, tuple((d0 + m * b * dz + full * dx, DIM * b, w, n - full) for b in range(g))))
    return (_Leaf(outer, ld, max(sx, 0), DIM, tuple(groups), dx, DIM * g),)


def _plan(r: Region):
    """-> (dst offset in units, src offset, fill?, unit bytes, leaves) or None for an empty region."""
    if any(n == 0 for n, _, _ in r.dims):
        return None
    unit = 4 if r.mode == "widen" else 1
    if r.mode != "raw" and r.elem != 1:
        raise ValueError("only int8 sources can be widened or scaled")
    if any(d % unit for _, d, _ in r.dims):
        raise ValueError("a widened destination stride must be a multiple of four bytes")
    fill = not isinstance(r.src, Buf)
    d0, s0, dims, w = _normalize([(n, d // unit, s) for n, d, s in r.dims], r.elem, fill)
    return d0 * unit + r.dst_off, s0 + r.src_off, fill, unit, _best(dims, w, fill)


def _elements(leaf, elem):
    n = 0
    for loops, stores in leaf.groups:
        c = sum(cols * rows for _, _, cols, rows in stores)
        for cnt, _ in loops:
            c *= cnt
        n += c
    return n // elem


def _two_pass(r: Region, alloc):
    """Reversals in every long dim leave no row dim which runs forward on both sides.  Then one reversed dim A is
    first gathered in ascending source order into a temporary (rows along A), and the temporary is copied out with
    rows along another dim.  Returns (first regions, second regions), or None when one pass is as cheap."""
    if not isinstance(r.src, Buf) or any(n == 0 for n, _, _ in r.dims):
        return None
    direct = _cost(_plan(r)[4])[0]
    count = 1
    for n, _, _ in r.dims:
        count *= n
    if direct <= count // 4:
        return None
    # The fence of the second pass costs about eight commands, unless one command per element is the alternative.
    fence = 0 if direct * 10 >= count * 9 else 8
    unit = 4 if r.mode == "widen" else 1
    d0, s0, dims, w = _normalize([(n, d // unit, s) for n, d, s in r.dims], r.elem, False)
    dst_off, src_off = r.dst_off + d0 * unit, r.src_off + s0
    run = ((w // r.elem, r.elem),) if w > r.elem else ()
    options = []
    for a, (n, d, s) in enumerate(dims):
        if s >= 0 or n < 2:
            continue
        rest = dims[:a] + dims[a + 1:]
        for q in sorted({n, DIM, 8, 4, isqrt(n), isqrt(n) + 1}):   # the whole dim, or pieces of q elements
            if q > n or q < 2 or q == n and not rest:
                continue
            m = n // q
            others = rest + (((m, d * q, s * q),) if m > 1 else ())
            for inner in (False, True):       # A innermost or outermost in the temporary
                order = ([(None, q)] if not inner else []) + [(o, o[0]) for o in others] + ([(None, q)] if inner else [])
                stride, at = {}, w
                for key, c in reversed(order):
                    stride[key], at = at, at * c
                low = src_off + s * (q - 1)   # position 0 of the temporary's A is result index q - 1
                one = [Region(None, 0, r.src, low, tuple((o[0], stride[o], o[2]) for o in others)
                              + ((q, stride[None], -s),) + tuple((c, e, e) for c, e in run), r.elem)]
                two = [Region(r.dst, dst_off + d * (q - 1) * unit, None, 0, tuple((o[0], o[1] * unit, stride[o]) for o in others)
                              + ((q, -d * unit, stride[None]),) + tuple((c, e * unit, e) for c, e in run), r.elem, r.mode)]
                tail = [Region(r.dst, dst_off + m * q * d * unit, r.src, src_off + m * q * s,
                               tuple((o[0], o[1] * unit, o[2]) for o in rest) + ((n - m * q, d * unit, s),)
                               + tuple((c, e * unit, e) for c, e in run), r.elem, r.mode)] if n > m * q else []
                probe = Buf("tmp", "temp", at)
                cost = sum(_cost(_plan(x)[4])[0] for x in
                           [_with(one[0], dst=probe), _with(two[0], src=probe)] + tail) + fence
                options.append((cost, at, one, two, tail))
    if not options:
        return None
    cost, size, one, two, tail = min(options, key=lambda t: t[:2])
    if cost > direct or cost == direct and fence:  # on a tie the temporary still saves address work
        return None
    buf = alloc(size)
    return [_with(one[0], dst=buf)] + tail, [_with(two[0], src=buf)]


def _with(r, **kw):
    return replace(r, **kw)


def _passes(regions, alloc):
    first, second = [], []
    for r in regions:
        split = _two_pass(r, alloc)
        if split is None:
            first.append(r)
        else:
            first += split[0]
            second += split[1]
    return first, second


def copy_commands(regions) -> int:
    """Number of loads and stores `emit_copy` issues for these regions (configs excluded)."""
    first, second = _passes(regions, lambda n: Buf("tmp", "temp", n))
    return _count(first) + _count(second)


def _count(regions) -> int:
    total, patterns = 0, set()
    for r in regions:
        p = _plan(r)
        if p is None:
            continue
        total += sum(x.commands() for x in p[4])
        if p[2]:
            patterns.add(r.src if r.src and any(r.src) else None)
    return total + len(patterns)


def emit_copy(cx_or_kernel, regions, dry=False) -> int:
    """Emit all regions (see the module docstring for the contract); returns the load/store count."""
    regions = [r for r in regions]
    if dry:
        return copy_commands(regions)
    k = getattr(cx_or_kernel, "k", cx_or_kernel)
    first, second = _passes(regions, lambda n: k.temp(n, "rev"))
    total = _emit(k, first)
    if second:
        k.fence()  # the second pass reads the temporary
        total += _emit(k, second)
    return total


def _emit(k, regions) -> int:
    state = {"ld": None, "st": None}
    patterns: dict = {}
    distinct = {r.src if r.src and any(r.src) else None for r in regions if not isinstance(r.src, Buf)}
    if len(distinct) > _MAX_PATTERNS:
        raise ValueError("too many distinct fill patterns in one copy")
    first = {"sp": DIM * len(distinct), "acc": 0}  # patterns stay resident below the copy batches
    base = dict(first)
    cap = {"sp": _BATCH_ROWS, "acc": ACC_ROWS}

    def cfg_ld(stride, block, shrink):
        if state["ld"] != (stride, block, shrink):
            k.config_ld(stride, shrink=shrink, block_stride=block)
            state["ld"] = (stride, block, shrink)

    def cfg_st(stride, scale):
        if state["st"] != (stride, scale):
            k.config_st(stride, scale=scale)
            state["st"] = (stride, scale)

    def pattern_row(src, elem):
        key = src if src and any(src) else None
        if key not in patterns:
            row = DIM * len(patterns)
            cfg_ld(0, DIM, False)
            k.mvin(k.const(key * (DIM // len(key)), "fill").at() if key else 0, sp(row), DIM, DIM)
            patterns[key] = row
        return patterns[key]

    total = _count(regions)
    for r in regions:
        plan = _plan(r)
        if plan is None:
            continue
        doff, soff, fill, unit, leaves = plan
        local = "sp" if r.mode == "raw" else "acc"
        shrink = local == "acc"
        scale = r.mode if isinstance(r.mode, float) else 1.0
        fill_row = pattern_row(r.src, r.elem) if fill else 0
        st_addr = (lambda a: sp(a)) if local == "sp" else (lambda a: acc(a, full=unit == 4))
        ld_addr = sp if local == "sp" else acc
        for f in leaves:
            if fill:
                start, rot = fill_row, []
            else:
                span = f.rows
                # Rotate the batch through local memory when the extra address work is small.
                small = 2 * (len(f.loads) + sum(len(s) for _, s in f.groups)) + 8 <= _elements(f, r.elem) // 2
                rot = [0] * len(f.outer)
                if small:
                    for i in reversed(range(len(f.outer))):
                        if span * f.outer[i][0] > cap[local] - first[local]:
                            break
                        rot[i], span = span, span * f.outer[i][0]
                if base[local] + span > cap[local]:
                    base[local] = first[local]
                start = base[local]
                base[local] += span
                cfg_ld(f.ld_stride if any(l[3] > 1 for l in f.loads) else (state["ld"] or (0,))[0], f.block_stride, shrink)
            one_row = all(rows == 1 for _, ss in f.groups for *_, rows in ss)
            cfg_st(state["st"][0] if one_row and state["st"] else f.st_stride * unit, scale)

            def stores(d, row):
                for loops, ss in f.groups:
                    def go(i, d):
                        if i == len(loops):
                            for o, rr, c, n in ss:
                                k.mvout(r.dst.at(d + o * unit), st_addr(row + rr), c, n)
                            return
                        with k.loop(loops[i][0]) as v:
                            go(i + 1, d + v * (loops[i][1] * unit))
                    go(0, d)

            def nest(i, d, s, row):
                if i == len(f.outer):
                    for o, rr, c, n in f.loads:
                        k.mvin(r.src.at(s + o), ld_addr(row + rr), c, n)
                    stores(d, row)
                    return
                cnt, ds, ss = f.outer[i]
                with k.loop(cnt) as v:
                    nest(i + 1, d + v * (ds * unit), s + v * ss, row + v * rot[i] if rot[i] else row)

            nest(0, aff(doff), aff(soff), aff(start))
    return total


# ---- exact int8 rescaling on the readout -----------------------------------------------------------------------------

def _rne(q: Fraction) -> int:
    return round(q)  # Python rounds a Fraction half to even


def _f32(x) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _device_readout(x: int, s: float) -> int:
    """sat(RNE(f32(x) * s)) with a binary32 product (x*s is exact in binary64 for |x| <= 128)."""
    return max(-128, min(127, round(_f32(x * s))))


@lru_cache(maxsize=256)
def readout_scale_for(*exact) -> float | None:
    """A binary32 multiplier whose device readout equals clamp(RNE(x * q)) for all 256 int8 codes and for every
    rational q in `exact`; None when no nearby multiplier has that property."""
    want = [[max(-128, min(127, _rne(x * q))) for x in range(-128, 128)] for q in exact]
    if any(w != want[0] for w in want):
        return None
    try:
        bits = struct.unpack("<i", struct.pack("<f", float(exact[0])))[0]
    except OverflowError:
        return None
    for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4):
        b = (bits & 0x7FFFFFFF) + delta
        if not 0 <= b < 0x7F800000:
            continue
        s = struct.unpack("<f", struct.pack("<I", b | (bits & 0x80000000)))[0]
        if all(_device_readout(x, s) == y for x, y in zip(range(-128, 128), want[0])):
            return s
    return None
