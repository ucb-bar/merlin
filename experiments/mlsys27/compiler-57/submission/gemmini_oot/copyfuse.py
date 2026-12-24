"""Exact composition of affine copy regions: read a buffer through the copies which wrote it.

    compose(reader, writes, elem) -> list[Region] | None

`reader` copies out of buffer B; `writes` are disjoint regions into B; `elem` is B's element size.  The result writes
exactly what `reader` writes, but reads the sources of `writes`.  None: some element read was never written, the value
modes do not combine exactly, or the pieces exceed the bounds below.

Method: a write region is a mixed-radix box of B's address space (strides D0 > D1 > ..., each larger than the extent
inside it).  The reader's address is decoded digit by digit from the outermost D: address = digit * D + remainder,
where digit and remainder are affine in the reader's indices as long as the remainder never carries.  A reader dim
that carries is cut at the carry (or tiled when its stride divides D); a digit outside [0, n) is clipped away.  Every
piece is therefore exact by construction, and the pieces of all writes must add up to the whole reader.
"""
from __future__ import annotations

from dataclasses import replace

from .copyplan import Region, _device_readout
from .devir import Buf

MAX_REGIONS = 48      # pieces of one operation
_MAX_STEPS = 3000     # decoding steps of one composition


class _Stop(Exception):
    pass


def _merge(dims):
    """Drop unit dims and join (n1, D*n2, ...) with (n2, D, ...) when every stride column agrees."""
    dims = [d for d in dims if d[0] != 1]
    again = True
    while again:
        again = False
        for i, a in enumerate(dims):
            for j, b in enumerate(dims):
                if i != j and all(x == y * b[0] for x, y in zip(a[1:], b[1:])):
                    dims[j] = (a[0] * b[0],) + tuple(b[1:])
                    del dims[i]
                    again = True
                    break
            if again:
                break
    return dims


def _levels(w: Region, elem):
    """(dst offset, src offset, [(n, D, S), ...] with D descending and nested, one closing level) or None."""
    d0, s0, dims = w.dst_off, w.src_off, []
    fill = not isinstance(w.src, Buf)
    for n, d, s in w.dims:
        if fill:
            s = 0
        if d < 0:
            d0, s0, d, s = d0 + d * (n - 1), s0 + s * (n - 1), -d, -s
        dims.append((n, d, s))
    dims = sorted(_merge(dims), key=lambda t: -t[1])
    inner = elem
    for n, d, _ in reversed(dims):
        if d < inner:
            return None
        inner = (n - 1) * d + inner
    return d0, s0, dims + [(1, elem, 0)]


def _flip(o, dims, i):
    n, d, a, t = dims[i]
    return (o[0] + d * (n - 1), o[1] + a * (n - 1), o[2] + t * (n - 1)), dims[:i] + [(n, -d, -a, -t)] + dims[i + 1:]


def _cut(o, dims, i, at):
    """Split dim i into [0, at) and [at, n)."""
    n, d, a, t = dims[i]
    return ((o, dims[:i] + [(at, d, a, t)] + dims[i + 1:]),
            ((o[0] + d * at, o[1] + a * at, o[2] + t * at), dims[:i] + [(n - at, d, a, t)] + dims[i + 1:]))


def _span(terms):
    """Range of sum(c * i) over (n, c) pairs."""
    return sum(min(0, c * (n - 1)) for n, c in terms), sum(max(0, c * (n - 1)) for n, c in terms)


def _decode(levels, o, dims, out, steps):
    """o = (dst offset, address still to decode, src offset); dims = [(n, D, address stride, src stride)]."""
    steps[0] += 1
    if steps[0] > _MAX_STEPS or len(out) > MAX_REGIONS:
        raise _Stop
    dims = [d for d in dims if d[0] > 1]
    if not levels:
        out.append((o[0], o[2], [(n, d, t) for n, d, _, t in dims]))
        return
    n0, size, src = levels[0]
    # Digit and remainder of every stride; prefer truncation, else the nearer multiple.
    trunc = [int(a / size) if abs(a) < 1 << 50 else (abs(a) // size) * (1 if a > 0 else -1) for _, _, a, _ in dims]
    near = [(2 * a + size) // (2 * size) for _, _, a, _ in dims]
    for q in (trunc, near):
        r = [a - k * size for (_, _, a, _), k in zip(dims, q)]
        lo, hi = _span([(d[0], x) for d, x in zip(dims, r)])
        base = (o[1] + lo) // size
        rem = o[1] - base * size
        if rem + hi < size:
            break
        if q is trunc and near == trunc:
            return _carry(levels, o, dims, r, out, steps)
    else:
        r = [a - k * size for (_, _, a, _), k in zip(dims, trunc)]
        return _carry(levels, o, dims, r, out, steps)
    lo, hi = _span([(d[0], k) for d, k in zip(dims, q)])
    if base + hi < 0 or base + lo >= n0:
        return
    if base + lo < 0 or base + hi >= n0:
        return _clip(levels, o, dims, q, base, n0, out, steps)
    _decode(levels[1:], (o[0], rem, o[2] + src * base),
            [(n, d, x, t + src * k) for (n, d, _, t), x, k in zip(dims, r, q)], out, steps)


def _clip(levels, o, dims, q, base, n0, out, steps):
    """Cut the dim with the widest digit range at the ends of [0, n0)."""
    i = max((j for j, k in enumerate(q) if k), key=lambda j: abs(q[j]) * (dims[j][0] - 1))
    if q[i] < 0:
        o2, dims2 = _flip(o, dims, i)
        base += q[i] * (dims[i][0] - 1)
        o, dims, q = o2, dims2, q[:i] + [-q[i]] + q[i + 1:]
    n, k = dims[i][0], q[i]
    ol, oh = _span([(d[0], x) for j, (d, x) in enumerate(zip(dims, q)) if j != i])
    first = max(0, -((base + oh) // k))                # below: every digit negative
    last = min(n, (n0 - 1 - base - ol) // k + 1)       # from here on: every digit too large
    if first >= last:
        return
    safe0 = min(max(first, -((base + ol) // k)), last)  # from here on no digit is negative
    safe1 = max(min(last, (n0 - 1 - base - oh) // k + 1), safe0)
    marks = sorted({first, safe0, safe1, last})
    if marks == [0, n]:                                 # other dims decide: halve
        marks = [0, n // 2, n]
    for a, b in zip(marks, marks[1:]):
        p, ds = (o, dims) if a == 0 else _cut(o, dims, i, a)[1]
        if b - a < ds[i][0]:
            p, ds = _cut(p, ds, i, b - a)[0]
        _decode(levels, p, ds, out, steps)


def _carry(levels, o, dims, r, out, steps):
    """Some remainder leaves [0, size): cut (or tile) the dim responsible at the multiples of size."""
    size = levels[0][1]
    order = sorted((j for j, x in enumerate(r) if x), key=lambda j: -abs(r[j]) * (dims[j][0] - 1))
    for i in order:
        p, ds, x = o, dims, r[i]
        if x < 0:
            p, ds = _flip(o, dims, i)
            x = -x
            others = [(d[0], y) for j, (d, y) in enumerate(zip(dims, r)) if j != i]
        else:
            others = [(d[0], y) for j, (d, y) in enumerate(zip(dims, r)) if j != i]
        n, d, a, t = ds[i]
        phase = (p[1] + _span(others)[0]) % size
        head = -((phase - size) // x) if phase else 0   # first index in the next block
        if 0 < head < n:
            for q, e in _cut(p, ds, i, head):
                _decode(levels, q, e, out, steps)
            return
        if head == 0 and size % x == 0 and n > size // x:
            m = size // x
            full = n // m * m
            parts = _cut(p, ds, i, full) if full < n else ((p, ds),)
            q, e = parts[0]
            _decode(levels, q, e[:i] + [(full // m, d * m, a * m, t * m), (m, d, a, t)] + e[i + 1:], out, steps)
            if full < n:
                _decode(levels, *parts[1], out, steps)
            return
        if head == 0:
            at = -(-size // x)
            if at < n:
                for q, e in _cut(p, ds, i, at):
                    _decode(levels, q, e, out, steps)
                return
    i = order[0]
    for q, e in _cut(o, dims, i, dims[i][0] // 2):
        _decode(levels, q, e, out, steps)


def _value(reader: Region, w: Region, width: int):
    """(src, element size, mode) of reading w's elements through reader's mode."""
    if not isinstance(w.src, Buf):
        if reader.mode == "raw":
            return w.src, reader.elem, "raw"
        code = int.from_bytes(w.src, "little", signed=True) if w.src else 0
        if reader.mode == "widen":
            return code.to_bytes(4, "little", signed=True) if code else None, 4, "raw"
        code = _device_readout(code, reader.mode)
        return code.to_bytes(1, "little", signed=True) if code else None, 1, "raw"
    if reader.mode == "raw":
        return w.src, w.elem, w.mode
    if w.mode == "raw":
        return w.src, reader.elem, reader.mode
    raise _Stop


def _count(dims):
    n = 1
    for d in dims:
        n *= d[0]
    return n


def coalesce(regions):
    """Join regions which are one box cut along a dim."""
    out = [replace(r, dims=tuple(sorted(d for d in r.dims if d[0] != 1))) for r in regions]
    again = True
    while again and len(out) > 1:
        again = False
        for i in range(len(out)):
            for j in range(len(out)):
                a, b = out[i], out[j]
                if i == j or a.dst != b.dst or a.src != b.src or a.mode != b.mode or a.elem != b.elem:
                    continue
                dd, ds = b.dst_off - a.dst_off, b.src_off - a.src_off if isinstance(a.src, Buf) else 0
                joined = None
                for k, (n, d, s) in enumerate(a.dims):   # b continues a along dim k
                    if dd == d * n and ds == s * n:
                        rest = a.dims[:k] + a.dims[k + 1:]
                        for m in {x[0] for x in b.dims if x[1:] == (d, s)} | {1}:
                            if tuple(sorted(rest + (((m, d, s),) if m > 1 else ()))) == b.dims:
                                joined = rest + ((n + m, d, s),)
                if joined:
                    out[i] = replace(a, dims=tuple(sorted(joined)))
                    del out[j]
                    again = True
                    break
            if again:
                break
    return out


def compose(reader: Region, writes, elem: int):
    """See the module docstring."""
    if any(n == 0 for n, _, _ in reader.dims):
        return []
    dims = _merge([(n, d, s) for n, d, s in reader.dims])
    pieces, steps, covered = [], [0], 0
    try:
        for w in writes:
            lv = _levels(w, elem)
            if lv is None:
                return None
            d0, s0, levels = lv
            out = []
            _decode(levels, (reader.dst_off, reader.src_off - d0, s0), [(n, d, s, 0) for n, d, s in dims], out, steps)
            if not out:
                continue
            src, size, mode = _value(reader, w, elem)
            for dst_off, src_off, ds in out:
                covered += _count(ds)
                pieces.append(Region(reader.dst, dst_off, src, src_off if isinstance(src, Buf) else 0,
                                     tuple((n, d, s if isinstance(src, Buf) else 0) for n, d, s in ds), size, mode))
            if len(pieces) > MAX_REGIONS:
                return None
    except _Stop:
        return None
    if covered != _count(dims):
        return None
    return coalesce(pieces)
