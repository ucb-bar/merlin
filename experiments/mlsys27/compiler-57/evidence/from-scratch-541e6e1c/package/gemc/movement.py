"""Data movement: strided element copies, fills, and the interface operations built from them.

A copy is a nest of dimensions `(count, dst stride, src stride)` around a run that is contiguous on both sides.
`_plan` picks the cheapest of a few block kernels for a nest from integers only; `_emit` issues it:

  dma    rows of the run through the scratchpad (or the accumulator for 4-byte storage and conversions)
  select destination chunks of <= 16 units taken from a <= 64 byte source window by a 0/1 matrix on the mesh
  flip   16-row blocks reversed by an antidiagonal matrix on the mesh
  turn   16 x 16 int8 transposes through the mesh's operand transposer
  two    a descending source dimension is straightened into a temporary first
  cut    one dimension (or the run) is split into equal pieces and a tail

Interface operations use dma/two/cut only: their programs may not contain compute instructions.
Loops over dimensions the source does not depend on only repeat the stores. All strides are bytes.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import prod

import numpy as np

from . import isa
from .ctx import BYTES, Tensor
from .errors import Decline
from .iface import describe
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW, ONE
from .kir import Expr

WIDE = isa.MAX_LOAD_BYTES
TABLE = isa.SPAD_ROWS // 2   # scratchpad rows of selection matrices; data blocks start at row 0
NO_ROW = (1, 0, 0)
RAW, RAW4, WIDEN, SCALE = "raw", "raw4", "widen", "scale"   # bytes; 4-byte storage; i8 -> i32; i8 -> scaled i8


# ---- nests ------------------------------------------------------------------------------------------------
def _unit(kind):
    """Destination bytes of one unit of the run (a source unit is always one byte)."""
    return 4 if kind == WIDEN else 1


def _coalesce(dims, run, unit):
    """Drop unit dimensions, merge jointly contiguous ones and absorb the innermost into the run."""
    out = []
    for n, d, s in sorted((x for x in dims if x[0] != 1), key=lambda x: (-x[1], -x[0])) + [(run, unit, 1)]:
        if out and out[-1][1:] == (n * d, n * s):
            out[-1] = (out[-1][0] * n, d, s)
        else:
            out.append((n, d, s))
    n, d, s = out[-1]
    if (d, s) == (unit, 1):
        return tuple(out[:-1]), n
    return tuple(out), 1


# ---- cost model: command overhead plus rows or beats moved ------------------------------------------------
def _tiles(n, t):
    return [(c, w) for c, w in ((n // t, t), (1, n % t)) if c and w]


def _dma(rows, nbytes):
    return 8 + rows * -(-nbytes // DIM)


MESH, TEMP = 32, 100


def _others(dims, *used):
    """(moving, repeated) loop dimensions: the source address depends on the former only."""
    rest = [x for i, x in enumerate(dims) if i not in used]
    return [x for x in rest if x[2]], [x for x in rest if not x[2]]


def _count(dims):
    return prod(x[0] for x in dims)


def _row_loads(row, nbytes):
    n, _, s = row
    if s < 0:
        return n * _dma(1, nbytes)
    return _dma(min(n, DIM), nbytes) if s == 0 else sum(c * _dma(r, nbytes) for c, r in _tiles(n, DIM))


def _row_blocks(row):
    return 1 if row[2] == 0 else -(-row[0] // DIM)


def _stores(rows, cols, unit, width=DIM):
    return sum(c * c2 * _dma(r, w * unit) for c, r in _tiles(rows, DIM) for c2, w in _tiles(cols, width))


def _chunk(dims, run, unit):
    """Innermost dimensions that extend the run contiguously in the destination: [(how many, units)]."""
    out, cur = [], run
    for i, (n, d, _) in enumerate(reversed(dims), 1):
        if d != cur * unit or cur * n > DIM:
            break
        cur *= n
        out.append((i, cur))
    return out


def _offsets(chunk, run):
    """Source byte of every destination unit of a chunk, relative to the first."""
    off = np.arange(run)
    for n, _, s in reversed(chunk):
        off = (np.arange(n)[:, None] * s + off[None]).ravel()
    return off


@lru_cache(maxsize=4096)
def _plan(dims, run, kind, mesh, cut_dim=True, cut_run=True, temps=2):
    """(cost, strategy...) of the cheapest way to move a nest; without `mesh` only loads and stores are issued."""
    unit, best = _unit(kind), None

    def offer(*p):
        nonlocal best
        if best is None or p[0] < best[0]:
            best = p

    rows = [None, *range(len(dims))]
    direct4 = kind == RAW4 and run % 4 == 0
    for i in rows:
        row = NO_ROW if i is None else dims[i]
        moving, repeated = _others(dims, i)
        a, z = _count(moving), _count(repeated)
        width = WIDE if direct4 else DIM
        offer(sum(c * a * (_row_loads(row, w) + z * _stores(row[0], w, unit, width)) for c, w in _tiles(run, WIDE)),
              "dma", i, direct4)
        if row[2] < 0 and mesh:
            offer(sum(c * a * (sum(q * _dma(r, w) for q, r in _tiles(row[0], DIM))
                               + _row_blocks(row) * -(-w // DIM) * MESH + z * _stores(row[0], w, unit))
                      for c, w in _tiles(run, WIDE)), "flip", i)
        for k, width in _chunk(dims, run, unit) if mesh else ():
            head = len(dims) - k
            if i is not None and i >= head:
                continue
            off = _offsets(dims[head:], run)
            span = int(off.max() - off.min()) + 1
            if span > WIDE:
                continue
            moving, repeated = _others(dims[:head], i)
            a, z = _count(moving), _count(repeated)
            offer(a * (_row_loads(row, span) + _row_blocks(row) * -(-span // DIM) * MESH
                       + z * _stores(row[0], width, unit)), "select", i, head, width)
    if run == 1 and mesh:
        for c, (nc, dc, sc) in enumerate(dims):
            for j, (nj, dj, sj) in enumerate(dims):
                if c != j and dc == unit and sj == 1:
                    moving, repeated = _others(dims, c, j)
                    cost = sum(qc * qj * (_dma(wc, wj) + -(-wj // DIM) * MESH + _count(repeated) * _stores(wj, wc, unit))
                               for qc, wc in _tiles(nc, DIM) for qj, wj in _tiles(nj, WIDE))
                    offer(_count(moving) * cost, "turn", c, j)
    if cut_dim:
        cur = run
        for i in reversed(range(len(dims))):
            n, d, s = dims[i]
            if d != cur * unit or cur > DIM // 2:
                break
            if cur * n > DIM:
                q = DIM // cur
                rest = dims[:i] + dims[i + 1:]
                main = tuple(sorted(rest + ((n // q, q * d, q * s), (q, d, s)) if n // q > 1 else rest + ((q, d, s),),
                                    key=lambda x: -x[1]))
                parts = [(0, 0, main, run, _plan(main, run, kind, mesh, False, cut_run, temps))]
                if n % q:
                    tail, r = _coalesce(rest + ((n % q, d, s),), run, unit)
                    parts.append((n // q * q * d, n // q * q * s, tail, r,
                                  _plan(tail, r, kind, mesh, False, cut_run, temps)))
                offer(sum(p[4][0] for p in parts), "cut", tuple(parts))
                break
            cur *= n
    if cut_run:
        for w in (DIM, WIDE):
            if run > w:
                q = run // w
                main = tuple(sorted(dims + ((q, w * unit, w),) if q > 1 else dims, key=lambda x: -x[1]))
                parts = [(0, 0, main, w, _plan(main, w, kind, mesh, False, False, temps))]
                if run % w:
                    parts.append((q * w * unit, q * w, dims, run % w,
                                  _plan(dims, run % w, kind, mesh, cut_dim, False, temps)))
                offer(sum(p[4][0] for p in parts), "cut", tuple(parts))
    if temps:
        for i, x in enumerate(dims):
            if x[2] < 0:
                two = _straighten(dims, run, kind, mesh, i, temps)
                offer(TEMP + two[2][-1][0] + two[3][-1][0], "two", *two)
    return best


def _straighten(dims, run, kind, mesh, i, temps):
    """Copy the nest into a dense temporary in source order with dimension i reversed, then move the rest.

    Returns (bytes, source shift, first pass, second pass); a pass is (dst or src shift, dims, run, plan).
    """
    order = sorted((k for k, x in enumerate(dims) if x[2]), key=lambda k: -abs(dims[k][2]))
    stride, size = {}, run
    for k in reversed(order):
        stride[k] = size
        size *= dims[k][0]
    first, second, shift, back = [], [], 0, 0
    for k, (n, d, s) in enumerate(dims):
        if not s:
            second.append((n, d, 0))
        elif s < 0 and k != i:   # read ascending now, descending from the temporary
            first.append((n, stride[k], -s))
            shift += (n - 1) * s
            second.append((n, d, -stride[k]))
            back += (n - 1) * stride[k]
        else:
            first.append((n, stride[k], s))
            second.append((n, d, stride[k]))
    raw = RAW4 if kind == RAW4 else RAW
    f, fr = _coalesce(first, run, 1)
    g, gr = _coalesce(second, run, _unit(kind))
    return (size, shift, (0, f, fr, _plan(f, fr, raw, mesh, True, True, 0)),
            (back, g, gr, _plan(g, gr, kind, mesh, True, True, temps - 1)))


# ---- emission ---------------------------------------------------------------------------------------------
@dataclass
class _Io:
    ctx: object
    kind: str
    scale_bits: int = ONE

    def store(self, k, stride):
        k.config_st(stride, scale_bits=self.scale_bits if self.kind == SCALE else ONE)

    @property
    def acc(self):
        """Accumulator address flags of a store."""
        return ACC | (FULL_ROW if self.kind == WIDEN else 0)


def _loops(k, dims, dst, src, body):
    if not dims:
        body(dst, src)
        return
    n, d, s = dims[0]
    with k.loop(n) as i:
        _loops(k, dims[1:], dst + i * d, src + i * s, body)


def _blocks(k, row, repeated, dst, src, load, store):
    """load(src, rows) then store(dst, rows) for every 16-row block, repeating only what depends on the loops."""
    n, d, s = row

    def stores(at, nr):
        _loops(k, repeated, at, Expr(0), lambda dd, _: store(dd, nr))
    if s == 0:
        load(src, min(n, DIM))
        for r, nr in k.tiles(n, DIM):
            stores(dst + r * d, nr)
    else:
        for r, nr in k.tiles(n, DIM):
            load(src + r * s, nr)
            stores(dst + r * d, nr)


def _mvin_rows(k, s, src, local, nr, cols):
    """Rows of a block; a descending source is loaded one row at a time."""
    if s >= 0:
        k.mvin(src, local, nr, cols)
    else:
        with k.loop(nr) as x:
            k.mvin(src + x * s, local + x, 1, cols)


def _table(k, matrix):
    """Load a literal selection matrix (rows x 16) into the table rows of the scratchpad."""
    m = np.zeros((matrix.shape[0], DIM), np.int8)
    m[:, :matrix.shape[1]] = matrix
    k.config_ld(DIM, state=1)
    base = k.constant(m.tobytes())
    for r, nr in k.tiles(m.shape[0], DIM):
        k.mvin(base + r * DIM, r + TABLE, nr, DIM, 1)


def _reversal(k, n):
    """Antidiagonal matrix; the reversal of m <= 16 items starts at table row 16 - m. Only used rows are loaded."""
    first = DIM - min(n, DIM)
    k.config_ld(DIM, state=1)
    k.mvin(k.constant(np.eye(DIM, dtype=np.int8)[::-1].tobytes()) + first * DIM, TABLE + first, DIM - first, DIM, 1)


def _emit(io, plan, dims, run, dst, src):
    k, unit, how = io.ctx.k, _unit(io.kind), plan[1]
    if how == "cut":
        for d, s, sub, r, p in plan[2]:
            _emit(io, p, sub, r, dst + d, src + s)
    elif how == "two":
        size, shift, (_, f, fr, fp), (back, g, gr, gp) = plan[2:]
        t = k.temp(size)
        _emit(_Io(io.ctx, RAW4 if io.kind == RAW4 else RAW), fp, f, fr, t, src + shift)
        k.fence()
        _emit(io, gp, g, gr, dst, t + back)
    elif how == "dma":
        _, _, i, direct4 = plan
        row = NO_ROW if i is None else dims[i]
        moving, repeated = _others(dims, i)
        local, out, width, div = 0, 0, DIM, 1
        if direct4:
            local, out, width, div = ACC, ACC | FULL_ROW, WIDE, 4
        elif io.kind in (WIDEN, SCALE):
            local, out = ACC, io.acc
        k.config_ld(max(row[2], 0), shrink=int(io.kind in (WIDEN, SCALE)))
        io.store(k, row[1])

        def body(d, s):
            for c, nc in k.tiles(run, WIDE):
                def store(at, nr):
                    for c2, n2 in k.tiles(nc, width):
                        k.mvout(at + (c + c2) * unit, c2 + out, nr, n2 // div)
                _blocks(k, row, repeated, d, s + c,
                        lambda at, nr: _mvin_rows(k, row[2], at, Expr(local), nr, nc // div), store)
        _loops(k, moving, dst, src, body)
    elif how == "flip":
        row = n, d_row, s_row = dims[plan[2]]
        moving, repeated = _others(dims, plan[2])
        _reversal(k, n)
        k.config_ld(-s_row)
        io.store(k, d_row)

        def body(d, s):
            for c, nc in k.tiles(run, WIDE):
                def load(at, nr):
                    k.mvin(at + (nr - 1) * s_row, Expr(0), nr, nc)
                    for c2, n2 in k.tiles(nc, DIM):
                        k.preload(c2, c2 + ACC, nr, n2, nr, n2)
                        k.compute(Expr(TABLE + DIM - nr), nr, nr)

                def store(at, nr):
                    for c2, n2 in k.tiles(nc, DIM):
                        k.mvout(at + (c + c2) * unit, c2 + io.acc, nr, n2)
                _blocks(k, row, repeated, d, s + c, load, store)
        _loops(k, moving, dst, src, body)
    elif how == "select":
        _, _, i, head, width = plan
        row = NO_ROW if i is None else dims[i]
        moving, repeated = _others(dims[:head], i)
        off = _offsets(dims[head:], run)
        low = int(off.min())
        off = off - low
        span = int(off.max()) + 1
        w = np.zeros((span, width), np.int8)
        w[off, np.arange(width)] = 1
        _table(k, w)
        k.config_ld(max(row[2], 0))
        io.store(k, row[1])

        def load(at, nr):
            _mvin_rows(k, row[2], at + low, Expr(0), nr, span)
            for g in range(0, span, DIM):
                n1 = min(DIM, span - g)
                k.preload(Expr(TABLE + g), Expr(ACC | (ACCUMULATE if g else 0)), n1, width, nr, width)
                k.compute(Expr(g), nr, n1)
        _loops(k, moving, dst, src, lambda d, s: _blocks(
            k, row, repeated, d, s, load, lambda at, nr: k.mvout(at, Expr(io.acc), nr, width)))
    else:
        assert how == "turn"
        _, _, c, j = plan
        (nc, _, sc), (nj, dj, _) = dims[c], dims[j]
        moving, repeated = _others(dims, c, j)
        if sc < 0:
            _reversal(k, nc)
        else:
            _table(k, np.eye(min(nc, DIM), dtype=np.int8))
        k.config_ex(a_transpose=1)
        k.config_ld(abs(sc))
        io.store(k, dj)

        def body(d, s):
            for c0, wc in k.tiles(nc, DIM):
                for j0, wj in k.tiles(nj, WIDE):
                    k.mvin(s + c0 * sc + min(0, (wc - 1) * sc) + j0, Expr(0), wc, wj)
                    for j2, w2 in k.tiles(wj, DIM):
                        k.preload(Expr(TABLE + (DIM - wc if sc < 0 else 0)), j2 + ACC, wc, wc, w2, wc)
                        k.compute(j2, w2, wc)   # extents after transposition

                    def store(at, _):
                        for j2, w2 in k.tiles(wj, DIM):
                            k.mvout(at + j2 * dj, j2 + io.acc, w2, wc)
                    _loops(k, repeated, d + c0 * unit + j0 * dj, Expr(0), store)
        _loops(k, moving, dst, src, body)
        k.config_ex()


# ---- public primitives ------------------------------------------------------------------------------------
def _strides(shape):
    out, n = [], 1
    for d in reversed(shape):
        out.append(n)
        n *= d
    return out[::-1]


def move(ctx, dst: Tensor, dst_offset, dst_strides, src: Tensor, src_offset, src_strides, shape,
         scale_bits=None, sync=True, mesh=True):
    """dst.flat[dst_offset + i . dst_strides] = src.flat[src_offset + i . src_strides] for every index i of `shape`.

    Offsets and strides count elements; offsets may be `Expr`. Source strides have any sign, destination strides
    are positive and address distinct elements. Equal element sizes move bit exactly, i8 to i32 widens, and
    `scale_bits` (i8 to i8) applies the readout sat8(rne(x * scale)). The elements read and the elements written
    must be disjoint. `sync=False` promises that nothing written since the last fence is read or rewritten.
    `mesh=False` restricts the lowering to loads and stores (no preload/compute).
    """
    shape = [int(n) for n in shape]
    if 0 in shape:
        return
    if scale_bits is not None:
        assert src.dtype == dst.dtype == "i8", (dst, src)
        kind = SCALE
    elif dst.esize == src.esize:
        kind = RAW4 if src.esize % 4 == 0 else RAW
    elif (src.dtype, dst.dtype) == ("i8", "i32"):
        kind = WIDEN
    else:
        raise Decline(f"no lowering for a {src.dtype} to {dst.dtype} element move of shape {shape}")
    dims = [(n, int(d) * dst.esize, int(s) * src.esize) for n, d, s in zip(shape, dst_strides, src_strides, strict=True)]
    assert all(n == 1 or d > 0 for n, d, _ in dims), dst_strides
    dims, run = _coalesce(dims, 1 if kind in (WIDEN, SCALE) else src.esize, _unit(kind))
    if sync:
        ctx.p.sync()
    _emit(_Io(ctx, kind, ONE if scale_bits is None else scale_bits), _plan(dims, run, kind, mesh), dims, run,
          dst.base + Expr.of(dst_offset) * dst.esize, src.base + Expr.of(src_offset) * src.esize)
    ctx.p._dirty = True


def _storage(value, dtype):
    """Storage bytes of one element: Python integers are storage codes (wrapped), floats are encoded."""
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.item()
    if isinstance(value, float):
        fmt = {"f16": "<e", "f32": "<f", "f64": "<d"}.get(dtype)
        if fmt is None:
            raise Decline(f"no lowering for a fill of {dtype} with the float {value}")
        return struct.pack(fmt, value)
    n = BYTES[dtype]
    return (int(value) % (1 << (8 * n))).to_bytes(n, "little")


@lru_cache(maxsize=1024)
def _fill_plan(dims, run, width, cut=True):
    """(cost, [(shift, dims, run, row dimension)]) of a store-only nest."""
    best = None
    for i in [None, *range(len(dims))]:
        n = 1 if i is None else dims[i][0]
        cost = _dma(min(n, DIM), min(run, width)) + _count(dims) // n * _stores(n, run, 1, width)
        if best is None or cost < best[0]:
            best = cost, [(0, dims, run, i)]
    if cut and run > width:
        q = run // width
        a = _fill_plan(dims + ((q, width, 0),) if q > 1 else dims, width, width, False)
        b = _fill_plan(dims, run % width, width, False) if run % width else (0, [])
        if a[0] + b[0] < best[0]:
            best = a[0] + b[0], a[1] + [(q * width + s, *rest) for s, *rest in b[1]]
    return best


def _fill_nest(t, strides, shape):
    dims = [(int(n), int(d) * t.esize, 0) for n, d in zip(shape, strides, strict=True)]
    run = t.esize
    dims = sorted((x for x in dims if x[0] != 1), key=lambda x: -x[1])
    while dims and dims[-1][1] == run:
        run *= dims.pop()[0]
    out = []
    for n, d, _ in dims:
        if out and out[-1][1] == n * d:
            out[-1] = (out[-1][0] * n, d, 0)
        else:
            out.append((n, d, 0))
    return tuple(out), run, WIDE if t.esize % 4 == 0 else DIM


def fill(ctx, dst: Tensor, value, dst_offset=0, dst_strides=None, shape=None, sync=True):
    """dst.flat[dst_offset + i . dst_strides] = value for every index i of `shape` (default: the whole tensor).

    An integer value is the element's storage code; a float is encoded in the element type.
    """
    k = ctx.k
    shape = dst.shape if shape is None else shape
    if 0 in shape:
        return
    dims, run, width = _fill_nest(dst, _strides(shape) if dst_strides is None else dst_strides, shape)
    if sync:   # an earlier store to the same bytes must land first
        ctx.p.sync()
    pattern = _storage(value, dst.dtype)
    lit = k.constant(pattern * (width // len(pattern)))
    local, out, div = (ACC, ACC | FULL_ROW, 4) if width == WIDE else (0, 0, 1)
    base = dst.base + Expr.of(dst_offset) * dst.esize
    for shift, sub, r, i in _fill_plan(dims, run, width)[1]:
        n, d, _ = NO_ROW if i is None else sub[i]
        k.config_ld(0)
        k.config_st(d)
        k.mvin(lit, Expr(local), min(n, DIM), min(r, width) // div)

        def body(at, _):
            for x, nr in k.tiles(n, DIM):
                for c, nc in k.tiles(r, width):
                    k.mvout(at + x * d + c, Expr(out), nr, nc // div)
        _loops(k, _others(sub, i)[1], base + shift, Expr(0), body)
    ctx.p._dirty = True


# ---- requantization ---------------------------------------------------------------------------------------
@lru_cache(maxsize=256)
def requant_int8(scale: Fraction):
    """An exact device form of x -> clamp(RNE(x * scale)) on int8, proved over all 256 inputs.

    ("const", c) | ("readout", w, bits): sat8(rne(f32(w * x) * f32 scale)) | None when no form was found.
    """
    x = np.arange(-128, 128)
    want = np.array([max(-128, min(127, round(int(v) * scale))) for v in x])
    if (want == want[0]).all():
        return "const", int(want[0])
    bounded = max(Fraction(-(10**6)), min(Fraction(10**6), scale))   # every nonzero input saturates beyond this
    for w in range(1, 128):
        near = np.float32(float(bounded / w))
        for ulps in (0, 1, -1, 2, -2, 3, -3):
            s = near
            for _ in range(abs(ulps)):
                s = np.nextafter(s, np.float32(np.inf if ulps > 0 else -np.inf))
            if (np.clip(np.rint((x * w).astype(np.float32) * s), -128, 127) == want).all():
                return "readout", w, isa.f32_bits(float(s))
    return None


def _scale_of(op, attrs, index=None):
    """The exact rational scale stated by the operation (for source `index` of a concat), or None."""
    if index is not None:
        scales = attrs.get("scales")
        value = None if scales is None else scales[index]
    elif "scale_numerator" in attrs or "scale_denominator" in attrs:
        num, den = int(attrs["scale_numerator"]), int(attrs["scale_denominator"])
        if den <= 0:
            raise Decline("no lowering for " + describe(op))
        return Fraction(num, den)
    else:
        value = attrs.get("scale")
    if value is None:
        return None
    if not np.isfinite(np.float32(value)):
        raise Decline("no lowering for " + describe(op))
    return Fraction(float(np.float32(value)))


def _put(ctx, op, out, out_offset, out_strides, src, src_offset, src_strides, shape, scale=None, sync=True):
    """move() by loads and stores only, with the operation's dtype conversion and exact requantization.

    Interface movement programs may not issue preload/compute, so nothing here uses the mesh.
    """
    if scale is None or scale == 1 and src.dtype == "i8":
        if src.esize != out.esize and (src.dtype, out.dtype) != ("i8", "i32"):
            raise Decline("no lowering for " + describe(op))
        return move(ctx, out, out_offset, out_strides, src, src_offset, src_strides, shape, sync=sync, mesh=False)
    form = requant_int8(scale) if src.dtype == "i8" else None
    # An i32 result keeps its own range: only a scale that never clamps at int8 has one meaning.
    if form is None or out.dtype != "i8" and (out.dtype != "i32" or not -128 <= round(-128 * scale) <= 127
                                              or not -128 <= round(127 * scale) <= 127):
        raise Decline("no lowering for " + describe(op))
    if form[0] == "const":
        return fill(ctx, out, form[1], out_offset, out_strides, shape, sync=sync)
    _, w, bits = form
    if w == 1 and out.dtype == "i8":
        return move(ctx, out, out_offset, out_strides, src, src_offset, src_strides, shape, bits, sync, mesh=False)
    t = ctx.temp((src.size,), "i8")
    if w == 1:
        move(ctx, t, 0, [1], src, 0, [1], [src.size], bits, sync, mesh=False)
    else:   # the multiple is a sum of accumulating loads
        whole = src.size // DIM * DIM
        for at, rows, cols in ((0, whole // DIM, DIM), (whole, 1, src.size - whole)):
            if rows and cols:
                ctx.p.accumulate(_view(t, at, rows, cols), [_view(src, at, rows, cols)] * w, scale_bits=bits)
    return move(ctx, out, out_offset, out_strides, t, src_offset, src_strides, shape, mesh=False)


def _view(t, offset, rows, cols):
    """rows x cols elements of a dense tensor from a flat offset."""
    from .prims import View
    return View(t.base + offset * t.esize, rows, cols, cols * t.esize, "i8" if t.esize == 1 else "i32")


# ---- interface operations ---------------------------------------------------------------------------------
def _dot(a, b):
    return sum(int(x) * int(y) for x, y in zip(a, b, strict=True))


def _pad(ctx, op, src, out, scale):
    a = op.attrs
    low, high, mode = a["low"], a["high"], a["mode"]
    rank, S, D = len(src.shape), _strides(src.shape), _strides(out.shape)
    if len(low) != rank or len(high) != rank or any(l + n + h != o for l, n, h, o in
                                                    zip(low, src.shape, high, out.shape, strict=True)):
        raise Decline("no lowering for " + describe(op))
    if mode == "constant":
        # a negative amount crops; the surviving box starts at `at` in the result
        first = [max(0, -l) for l in low]
        at = [min(max(0, l), o) for l, o in zip(low, out.shape)]
        box = [max(0, min(n - f, o - p)) for n, f, o, p in zip(src.shape, first, out.shape, at)]
        slabs = []
        for x in range(rank):
            for start, n in ((0, at[x]), (at[x] + box[x], out.shape[x] - at[x] - box[x])):
                shape = [*box[:x], n, *out.shape[x + 1:]]   # outer slabs are whole rows
                if 0 not in shape:
                    slabs.append((_dot(at[:x], D[:x]) + start * D[x], shape))
        cost = sum(TEMP // 4 + _fill_plan(*_fill_nest(out, D, s))[0] for _, s in slabs)
        whole = bool(slabs) and (0 in box or TEMP + _fill_plan(*_fill_nest(out, D, out.shape))[0] < cost)
        if whole:
            fill(ctx, out, a["value_code"])
        _put(ctx, op, out, _dot(at, D), D, src, _dot(first, S), S, box, scale)
        if not whole:
            for start, shape in slabs:
                fill(ctx, out, a["value_code"], start, D, shape, sync=False)
        return
    if mode not in ("reflect", "replicate") or min([*low, *high], default=0) < 0 or 0 in src.shape:
        raise Decline("no lowering for " + describe(op))
    _put(ctx, op, out, _dot(low, D), D, src, 0, S, src.shape, scale)
    lo, ext = list(low), list(src.shape)   # the box of `out` that is complete
    for x in reversed(range(rank)):
        def edge(to, count, frm, step, sync):
            shape = [*ext[:x], count, *ext[x + 1:]]
            base = _dot([*lo[:x], 0, *lo[x + 1:]], D)
            move(ctx, out, base + to * D[x], D, out, base + frm * D[x], [*D[:x], step * D[x], *D[x + 1:]],
                 shape, sync=sync, mesh=False)
        a0, a1 = low[x], low[x] + src.shape[x]   # the original extent
        end = out.shape[x]
        if mode == "replicate" or src.shape[x] == 1:
            if a0:
                edge(0, a0, a0, 0, True)
            if end > a1:
                edge(a1, end - a1, a1 - 1, 0, not a0)
        else:
            n0, n1 = min(a0, a1 - a0 - 1), min(end - a1, a1 - a0 - 1)
            if n0:   # out[a0 - j] = out[a0 + j]
                edge(a0 - n0, n0, a0 + n0, -1, True)
            if n1:   # out[a1 - 1 + j] = out[a1 - 1 - j]
                edge(a1, n1, a1 - 2, -1, not n0)
            b0, b1, period = a0 - n0, a1 + n1, 2 * (a1 - a0 - 1)
            while b0 > 0 or b1 < end:   # a pad beyond the extent continues periodically, doubling each round
                far = (b1 - b0) // period * period
                if b0 > 0:
                    n = min(b0, far)
                    edge(b0 - n, n, b0 - n + far, 1, True)
                    b0 -= n
                else:
                    n = min(end - b1, far)
                    edge(b1, n, b1 - far, 1, True)
                    b1 += n
        lo[x], ext[x] = 0, end


def _movement(ctx, op, src, out):
    a, form = op.attrs, op.attrs.get("form", "identity")
    S, D, shape = _strides(src.shape), _strides(out.shape), src.shape
    scale = _scale_of(op, a)
    offset = 0

    def check(ok):
        if not ok:
            raise Decline("no lowering for " + describe(op))
    if form == "pad":
        return _pad(ctx, op, src, out, scale)
    if form in ("identity", "reshape"):
        check(src.size == out.size and (form == "reshape" or src.shape == out.shape))
        shape, S, D = [src.size], [1], [1]
    elif form == "permute":
        check(sorted(a["perm"]) == list(range(len(S))) and tuple(shape[p] for p in a["perm"]) == out.shape)
        shape, S = out.shape, [S[p] for p in a["perm"]]
    elif form == "slice":
        check(tuple(a["sizes"]) == out.shape and all(
            n == 0 or 0 <= o < d and 0 <= o + (n - 1) * s < d
            for o, n, s, d in zip(a["offsets"], a["sizes"], a["strides"], src.shape, strict=True)))
        offset, shape = _dot(a["offsets"], S), out.shape
        S = [s * t for s, t in zip(S, a["strides"])]
    elif form == "broadcast":
        lead = len(out.shape) - len(shape)
        check(lead >= 0 and all(n in (1, o) for n, o in zip(shape, out.shape[lead:])))
        S = [0] * lead + [0 if n == 1 else s for n, s in zip(shape, S)]
        shape = out.shape
    elif form == "repeat":
        lead = len(a["repeats"]) - len(shape)
        check(lead >= 0)
        full = [1] * lead + list(shape)
        check(tuple(r * n for r, n in zip(a["repeats"], full)) == out.shape)
        S = [0] * len(full) + [0] * lead + S
        D = [n * d for n, d in zip(full, D)] + D
        shape = [*a["repeats"], *full]
    elif form == "upsample":
        f = a["scales"]
        check(len(f) == len(shape) and tuple(n * x for n, x in zip(shape, f)) == out.shape)
        S = S + [0] * len(f)
        D = [x * d for x, d in zip(f, D)] + D
        shape = [*shape, *f]
    elif form == "as_strided":
        offset, S, shape = a.get("storage_offset", 0), a["strides"], a["sizes"]
        check(tuple(shape) == out.shape and len(S) == len(shape) and (0 in shape or (
            0 <= offset + sum(min(0, (n - 1) * s) for n, s in zip(shape, S))
            and offset + sum(max(0, (n - 1) * s) for n, s in zip(shape, S)) < src.size)))
    else:
        check(False)
    _put(ctx, op, out, 0, D, src, offset, S, shape, scale)


def _concat(ctx, op, sources, out):
    a, D = op.attrs, _strides(out.shape)
    rank = len(out.shape)
    axis = a["axis"] + (rank if a["axis"] < 0 else 0)
    if a.get("scales") is not None and len(a["scales"]) != len(sources):
        raise Decline("no lowering for " + describe(op))
    at = 0
    for i, s in enumerate(sources):
        if len(s.shape) != rank or any(m != n for x, (m, n) in enumerate(zip(s.shape, out.shape)) if x != axis):
            raise Decline("no lowering for " + describe(op))
        _put(ctx, op, out, at * D[axis], D, s, 0, _strides(s.shape), s.shape, _scale_of(op, a, i), sync=i == 0)
        at += s.shape[axis]
    if at != out.shape[axis]:
        raise Decline("no lowering for " + describe(op))


def _insert_slice(ctx, op, dest, src, out):
    off, step, D = op.attrs["offsets"], op.attrs["strides"], _strides(out.shape)
    if dest.shape != out.shape or any(s < 1 or n and not 0 <= o <= o + (n - 1) * s < d for o, s, n, d in
                                      zip(off, step, src.shape, dest.shape, strict=True)):
        raise Decline("no lowering for " + describe(op))
    if src.shape != out.shape:
        _put(ctx, op, out, 0, [1], dest, 0, [1], [dest.size])
    _put(ctx, op, out, _dot(off, D), [s * d for s, d in zip(step, D)], src, 0, _strides(src.shape), src.shape)


def lower(ctx, op, operands, out):
    try:
        if op.name == "movement":
            _movement(ctx, op, operands[0], out)
        elif op.name == "concat":
            _concat(ctx, op, operands, out)
        elif op.name == "insert_slice":
            _insert_slice(ctx, op, *operands, out)
        elif op.name == "fill":
            fill(ctx, out, op.attrs["value_code"])
        else:
            raise Decline("no lowering for " + describe(op))
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise Decline(f"no lowering for {describe(op)} ({type(e).__name__}: {e})") from None
