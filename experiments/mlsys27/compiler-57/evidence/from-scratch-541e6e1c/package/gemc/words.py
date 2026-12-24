"""Exact wrapping word arithmetic: sums, products and running sums modulo 2**8 and 2**32.

The mesh multiplies int8 by int8 into a wrapping int32 accumulator. A 32-bit word is therefore handled as four
signed-byte digits, a = sum(s_j << 8j) mod 2**32, where s_j is byte j of a + K_j (K_j rounds the lower digits
away). Partial results of equal weight share one accumulator (a "plane"), and plane s contributes its words moved
up by s bytes. Modulo 2**8 only the low digits matter.
"""
from __future__ import annotations

from math import prod

import numpy as np

from . import isa
from .ctx import Tensor
from .errors import Decline
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW
from .kir import Expr
from .prims import SIZE, View

ROUND = (0, 0x80, 0x8080, 0x808080)
SPLIT = 4 * 127  # an i8 term with at most this |coefficient| uses repeated int8 weights instead of planes


def _signed(v, bits):
    return ((int(v) + (1 << (bits - 1))) % (1 << bits)) - (1 << (bits - 1))


def _digits(c):
    """Four signed bytes with c = sum(d[j] << 8j) mod 2**32."""
    out = []
    for _ in range(4):
        d = _signed(c, 8)
        out.append(d)
        c = (int(c) - d) >> 8
    return out


def _split(c):
    """int8 summands of an integer."""
    out = []
    while c:
        d = max(-128, min(127, c))
        out.append(d)
        c -= d
    return out


def _check(op, *tensors):
    for t in tensors:
        if t.dtype not in SIZE:
            raise Decline(f"no lowering for {op} on tensor<{'x'.join(map(str, t.shape + (t.dtype,)))}>")


def _pieces(n):
    """(element offset, rows, cols <= 16) covering n dense elements."""
    q, r = divmod(n, DIM)
    return ([(0, q, DIM)] if q else []) + ([(q * DIM, 1, r)] if r else [])


def _piece(t, piece):
    off, rows, cols = piece
    return View(t.base + off * SIZE[t.dtype], rows, cols, cols * SIZE[t.dtype], t.dtype)


# ---- dense views of at most 16 columns ------------------------------------------------------------------------
def _digit(p, src, j):
    """int8 view of signed digit j of a dense i32 view."""
    d = p.temp(src.rows, src.cols, "i8", "digit")
    if j:
        c = p.temp(src.rows, src.cols, "i32", "round")
        p.accumulate(c, [src, p.splat(ROUND[j], src.rows, src.cols)])
        src = c
    p.remap(d, src, [4 * w + j for w in range(src.cols)])
    return d


def _bytes(v):
    """Dense i32 view as rows of 16 (or 4) bytes."""
    n = 16 if v.cols % 4 == 0 else 4
    return View(v.base, v.rows * v.cols * 4 // n, n, n, "i8")


def _shift(p, src, s):
    """src << 8s, word by word: a byte move. Full rows are 64 bytes: four mesh tiles share a load and a store."""
    d = p.temp(src.rows, src.cols, "i32", "shift")
    b = _bytes(src)
    source = [j - s if j % 4 >= s else None for j in range(b.cols)]
    if src.cols != DIM or src.stride != 4 * DIM:
        p.remap(_bytes(d), b, source)
        return d
    k, weights = p.k, isa.SPAD_ROWS // 2
    w = np.zeros((DIM, DIM), np.int8)
    for j, i in enumerate(source):
        if i is not None:
            w[i, j] = 1
    k.fence()
    k.config_ex()
    k.config_ld(DIM, state=1)
    k.mvin(p.const(w).base, weights, DIM, DIM, 1)
    k.config_ld(4 * DIM)
    k.config_st(4 * DIM)
    for r, nr in k.tiles(src.rows, DIM):
        k.mvin(src.base + r * 4 * DIM, 0, nr, 4 * DIM)
        for c in range(0, 4 * DIM, DIM):
            k.preload(Expr(weights), Expr(isa.ACC + c), DIM, DIM, nr, DIM)
            k.compute(Expr(c), nr, DIM)
        k.mvout(d.base + r * 4 * DIM, isa.ACC, nr, 4 * DIM)  # an i8 accumulator store spans up to 64 columns
    p._dirty = True
    return d


def _not(p, src):
    """~src for a dense i32 view: every stored byte b becomes -1 - b, which never saturates."""
    d = p.temp(src.rows, src.cols, "i32", "not")
    b = _bytes(src)
    p.matmul(_bytes(d), [(b, p.const(-np.eye(b.cols, dtype=np.int8)))], [p.splat(-1, b.rows, b.cols)])
    return d


def _plane(p, dst, loads, prods, const):
    """dst = sum(loads) + sum(weight * int8 view) + const, in the accumulator (i8 dst: must not saturate)."""
    seeds = list(loads)
    if const % (1 << 32):
        seeds.append(p.splat(const, dst.rows, dst.cols))
    if prods:
        eye = np.eye(dst.cols, dtype=np.int64)
        p.matmul(dst, [(v, p.const((eye * w).astype(np.int8))) for v, w in prods], seeds)
    elif not seeds:
        p.fill(dst, 0)
    elif len(seeds) == 1 and seeds[0].dtype == dst.dtype:
        p.copy(dst, seeds[0])
    else:
        p.accumulate(dst, seeds)


def _combine(p, dst, terms, const):
    if dst.dtype == "i8":
        _combine8(p, dst, terms, const)
    else:
        _combine32(p, dst, terms, const)


def _combine8(p, dst, terms, const):
    terms = [(_signed(c, 8), v) for c, v in terms if c % 256]
    const = _signed(const, 8)
    if len(terms) == 1 and terms[0][0] == 1 and not const and terms[0][1].dtype == "i32":
        p.wrap8(dst, terms[0][1])
        return
    loads, prods = [], []
    for c, v in terms:
        if c in (1, 2):
            loads += [v] * c
        else:
            prods.append((v if v.dtype == "i8" else _digit(p, v, 0), c))
    lo = const + sum(min(-128 * c, 127 * c) for c, v in terms)
    hi = const + sum(max(-128 * c, 127 * c) for c, v in terms)
    if lo >= -128 and hi <= 127 and all(v.dtype == "i8" for v in loads):
        _plane(p, dst, loads, prods, const)
        return
    t = p.temp(dst.rows, dst.cols, "i32", "sum")
    _plane(p, t, loads, prods, const)
    p.wrap8(dst, t)


def _combine32(p, dst, terms, const):
    loads, prods, consts = [[] for _ in range(4)], [[] for _ in range(4)], [int(const), 0, 0, 0]
    for c, v in terms:
        c = _signed(c, 32)
        if v.dtype == "i8" and abs(c) <= SPLIT:
            if c in (1, 2):
                loads[0] += [v] * c
            else:
                prods[0] += [(v, w) for w in _split(c)]
            continue
        digits, inverse = {}, None
        for j, d in enumerate(_digits(c)):
            if v.dtype == "i8":
                if d:
                    prods[j].append((v, d))
            elif 0 < d <= 3:
                loads[j] += [v] * d
            elif -3 <= d < 0:  # -x = ~x + 1
                if inverse is None:
                    inverse = _not(p, v)
                loads[j] += [inverse] * -d
                consts[j] -= d
            elif d:
                for i in range(4 - j):
                    if i not in digits:
                        digits[i] = _digit(p, v, i)
                    prods[i + j].append((digits[i], d))
    for s in (1, 2, 3):
        if not (loads[s] or prods[s]):
            continue
        if len(loads[s]) == 1 and not prods[s] and not consts[s]:
            word = loads[s][0]
        else:
            word = p.temp(dst.rows, dst.cols, "i32", "plane")
            _plane(p, word, loads[s], prods[s], consts[s])
        loads[0].append(_shift(p, word, s))
    _plane(p, dst, loads[0], prods[0], consts[0])


# ---- elementwise ----------------------------------------------------------------------------------------------
def linear_combination(ctx, out, terms, const=0):
    """out = sum(coef * tensor) + const elementwise, wrapped to out's width.

    terms: [(int, Tensor)] with i8 (sign-extended) or i32 tensors of out's element count; out is i8 or i32.
    """
    _check("linear combination", out, *[t for _, t in terms])
    merged = {}
    for c, t in terms:
        assert t.size == out.size, (t, out)
        key = (t.dtype, t.base.const, tuple(sorted(t.base.terms.items())), t.base.base)
        merged[key] = (merged[key][0] + int(c) if key in merged else int(c), t)
    if out.size == 0:
        return
    for piece in _pieces(out.size):
        _combine(ctx.p, _piece(out, piece), [(c, _piece(t, piece)) for c, t in merged.values()], int(const))


# ---- contraction ----------------------------------------------------------------------------------------------
def _planes(ctx, t, count, into=None):
    """The first `count` signed-byte digit tensors of t (t itself when it is i8), written to `into` if given."""
    if t.dtype == "i8":
        return [t]
    out = []
    for j in range(count):
        d = into[j] if into else ctx.temp(t.shape, "i8")
        for piece in _pieces(t.size):
            src = _piece(t, piece)
            p = ctx.p
            if j:
                c = p.temp(src.rows, src.cols, "i32", "round")
                p.accumulate(c, [src, p.splat(ROUND[j], src.rows, src.cols)])
                src = c
            p.remap(_piece(d, piece), src, [4 * w + j for w in range(src.cols)])
        out.append(d)
    return out


def _matrix(t, index, batch):
    """Matrix `index` of a [*batch, rows, cols] tensor; a rank-2 tensor is shared by every batch element."""
    rows, cols = t.shape[-2:]
    size = SIZE[t.dtype]
    step = 0 if len(t.shape) == 2 else rows * cols * size
    assert len(t.shape) == 2 or t.shape[:-2] == batch, (t, batch)
    return View(t.base + index * step, rows, cols, cols * size, t.dtype)


def _expand(ctx, seed, shape):
    """The seed as a dense i32 tensor of `shape`."""
    if seed.size == prod(shape):
        return seed
    n = shape[-1]
    t = ctx.temp(shape, "i32")
    if len(seed.shape) == 1:
        ctx.p.accumulate(t.view(n), [View(seed.base, t.size // n, n, 0, seed.dtype)])
    else:  # one [M, N] matrix for every batch element: M * N columns per row
        cols = seed.size
        ctx.p.accumulate(t.view(cols), [View(seed.base, t.size // cols, cols, 0, seed.dtype)])
    return t


def matmul(ctx, out, products, seed=None, coef=1):
    """out = seed + coef * sum(A @ B for (A, B) in products), wrapped to out's width.

    out: [*batch, M, N]; A: [*batch, M, K] or [M, K]; B: [*batch, K, N] or [K, N]; seed: out's shape, [M, N],
    [N] (every row) or None. All i8 or i32, mixed freely.
    """
    _check("matmul", out, *[t for ab in products for t in ab], *([seed] if seed is not None else []))
    k, p = ctx.k, ctx.p
    shape = tuple(out.shape)
    batch, (M, N) = shape[:-2], shape[-2:]
    if out.size == 0:
        return
    for A, B in products:
        assert A.shape[-2] == M and B.shape[-1] == N and A.shape[-1] == B.shape[-2], (A, B, out)
    products = [(A, B) for A, B in products if A.shape[-1]]
    width = 8 * SIZE[out.dtype]
    if not products or coef % (1 << width) != 1:
        terms = []
        if products and coef % (1 << width):
            t = ctx.temp(shape, "i32" if out.dtype == "i32" else "i8")
            matmul(ctx, t, products)
            terms.append((coef, t))
        if seed is not None:
            terms.append((1, _expand(ctx, seed, shape)))
        linear_combination(ctx, out, terms)
        return
    count = SIZE[out.dtype]
    sums = [[] for _ in range(count)]
    for A, B in products:
        a, b = _planes(ctx, A, count), _planes(ctx, B, count)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if i + j < count:
                    sums[i + j].append((x, y))
    direct = out.dtype == "i32" and not any(sums[1:])
    planes = [(out if direct else ctx.temp(shape, "i32")) if s else None for s in sums]
    k.fence()
    with k.loop(prod(batch)) as q:
        for s, dst in enumerate(planes):
            if dst is None:
                continue
            seeds = []
            if s == 0 and seed is not None:
                if len(seed.shape) == 1:
                    seeds = [View(seed.base, M, N, 0, seed.dtype)]
                else:
                    seeds = [_matrix(seed, q, batch)]
            p._dirty = False  # the loop reads only operands completed before it
            p.matmul(_matrix(dst, q, batch), [(_matrix(x, q, batch), _matrix(y, q, batch)) for x, y in sums[s]], seeds)
    p._dirty = True
    if not direct:
        linear_combination(ctx, out, [(1 << (8 * s), t) for s, t in enumerate(planes) if t is not None])


def batch_matmul(ctx, out, A, B):
    """out[*batch, M, N] = A[*batch, M, K] @ B[*batch, K, N]; a rank-2 operand is shared by every batch element."""
    matmul(ctx, out, [(A, B)])


# ---- reductions -----------------------------------------------------------------------------------------------
class _Nest:
    """One host loop per group; entering returns sum(index * step) for each step column of the groups."""

    def __init__(self, k, groups):
        self.k, self.groups, self.open = k, groups, []

    def __enter__(self):
        total = [Expr(0), Expr(0)]
        for count, *steps in self.groups:
            loop = self.k.loop(count)
            iv = loop.__enter__()
            self.open.append(loop)
            total = [t + iv * s for t, s in zip(total, steps)]
        return total

    def __exit__(self, *exc):
        for loop in reversed(self.open):
            loop.__exit__(None, None, None)
        return False


def _groups(shape, dims):
    """Maximal runs of kept / reduced extents, outermost first: [(size, reduced)] without unit extents."""
    out = []
    for i, n in enumerate(shape):
        if n == 1:
            continue
        r = i in dims
        if out and out[-1][1] == r:
            out[-1] = (out[-1][0] * n, r)
        else:
            out.append((n, r))
    return out


def _sum8(ctx, out, src, shape, dims):
    """out (dense i32) = sum of the i8 tensor src over dims, by all-ones weights in one accumulator pass."""
    k, p = ctx.k, ctx.p
    groups = _groups(shape, dims)
    strides, kept, s, o = [], [], 1, 4
    for n, r in reversed(groups):
        strides.append(s)
        kept.append(0 if r else o)
        s *= n
        o *= 1 if r else n
    groups = [(n, r, a, b) for (n, r), a, b in zip(groups, reversed(strides), reversed(kept))]
    n_in, inner, _, _ = groups.pop()
    # the two innermost runs form a matrix with a contiguous last axis
    n_mid, _, mid, mid_out = groups.pop() if groups else (1, False, n_in, 4)
    outer = [(n, a, b) for n, r, a, b in groups if not r]
    again = [(n, a, b) for n, r, a, b in groups if r]
    ones, block = isa.SPAD_ROWS - DIM, 4 * DIM
    k.fence()
    k.config_ex()
    k.config_ld(mid, state=0, block_stride=DIM if inner else block)
    k.config_ld(0, state=1)
    k.config_ld(0, state=2)
    k.mvin(k.constant(b"\1" * DIM), ones, DIM, DIM, 1)
    zero = k.constant(bytes(4 * DIM))
    k.config_st(mid_out if inner else 4)
    with _Nest(k, outer) as (so, do):
        if inner:  # [n_mid kept, n_in reduced] @ ones
            for m, nm in k.tiles(n_mid, block):
                for r, nr in k.tiles(nm, DIM):
                    k.mvin(zero, r + ACC, nr, 1, 2)
                with _Nest(k, again) as (sa, _):
                    for c, nc in k.tiles(n_in, block):
                        for r, nr in k.tiles(nm, DIM):
                            k.mvin(src.base + so + sa + m * mid + r * mid + c, r * 4, nr, nc)
                            for kk, n1 in k.tiles(nc, DIM):
                                k.preload(Expr(ones), r + (ACC | ACCUMULATE), n1, 1, nr, 1)
                                k.compute(r * 4 + kk, nr, n1)
                for r, nr in k.tiles(nm, DIM):
                    k.mvout(out.base + do + m * mid_out + r * mid_out, r + (ACC | FULL_ROW), nr, 1)
        else:  # ones @ [n_mid reduced, n_in kept]
            for c, nc in k.tiles(n_in, block):
                for t, nt in k.tiles(nc, DIM):
                    k.mvin(zero, t + ACC, 1, nt, 2)
                with _Nest(k, again) as (sa, _):
                    for m, nm in k.tiles(n_mid, block):
                        for r, nr in k.tiles(nm, DIM):
                            k.mvin(src.base + so + sa + m * mid + r * mid + c, r, nr, nc)
                        for t, nt in k.tiles(nc, DIM):
                            for r, nr in k.tiles(nm, DIM):
                                k.preload(t * 4 + r, t + (ACC | ACCUMULATE), nr, nt, 1, nt)
                                k.compute(Expr(ones), 1, nr)
                for t, nt in k.tiles(nc, DIM):
                    k.mvout(out.base + do + c * 4 + t * 4, t + (ACC | FULL_ROW), 1, nt)
    p._dirty = True


def reduce_sum(ctx, out, src, dims):
    """out = sum of src over dims, wrapped to out's width; out keeps or drops the reduced extents."""
    _check("reduce_sum", out, src)
    rank = len(src.shape)
    dims = {d % rank for d in dims} if rank else set()
    assert out.size == prod(n for i, n in enumerate(src.shape) if i not in dims), (out, src, dims)
    if out.size == 0:
        return
    if src.size == 0:
        linear_combination(ctx, out, [])
        return
    if all(src.shape[d] == 1 for d in dims):
        linear_combination(ctx, out, [(1, src)])
        return
    planes = _planes(ctx, src, SIZE[out.dtype])
    if len(planes) == 1 and out.dtype == "i32":
        _sum8(ctx, out, planes[0], src.shape, dims)
        return
    sums = []
    for d in planes:
        t = ctx.temp(out.shape, "i32")
        _sum8(ctx, t, d, src.shape, dims)
        sums.append(t)
    linear_combination(ctx, out, [(1 << (8 * s), t) for s, t in enumerate(sums)])


# ---- running sums ---------------------------------------------------------------------------------------------
def prefix_sum(ctx, out, src, dim):
    """out = inclusive running sum of src along dim, wrapped to out's width."""
    _check("prefix_sum", out, src)
    assert out.size == src.size, (out, src)
    if out.size == 0:
        return
    if not src.shape:
        linear_combination(ctx, out, [(1, src)])
        return
    dim %= len(src.shape)
    P, n, Q = prod(src.shape[:dim]), src.shape[dim], prod(src.shape[dim + 1:])
    if n == 1:
        linear_combination(ctx, out, [(1, src)])
        return
    dst = out if out.dtype == "i32" else ctx.temp(out.shape, "i32")
    if src.dtype == "i8" and Q == 1:
        _scan_rows(ctx, dst, src, P, n)
    elif P >= Q // DIM:  # tiles of (outer index, inner index)
        _scan_steps(ctx, dst, src, n, Q, P, Q, n * Q)
    else:  # rows of 16 inner elements
        with ctx.k.loop(P) as i:
            for off, rows, cols in _pieces(Q):
                at = lambda t: Tensor(t.name, t.shape, t.dtype, t.base + i * (n * Q * t.esize) + off * t.esize)
                _scan_steps(ctx, at(dst), at(src), n, Q, rows, cols, DIM)
    if dst is not out:
        linear_combination(ctx, out, [(1, dst)])


def _scan_steps(ctx, dst, src, n, step, rows, cols, stride):
    """Accumulate slice after slice, storing each running sum: slice i is rows x cols at element i * step."""
    k = ctx.k
    sz, block = src.esize, 4 * DIM
    k.fence()
    k.config_ld(stride * sz, shrink=int(sz == 1))
    k.config_st(stride * 4)
    for r0, nr0 in k.tiles(rows, block):
        for c0, nc0 in k.tiles(cols, block):
            def slice_(i, accumulate):
                for r, nr in k.tiles(nr0, DIM):
                    for c, nc in k.tiles(nc0, DIM):
                        at = i * step + (r0 + r) * stride + c0 + c
                        k.mvin(src.base + at * sz, r + c * 4 + (ACC | (ACCUMULATE if accumulate else 0)), nr, nc)
                        k.mvout(dst.base + at * 4, r + c * 4 + (ACC | FULL_ROW), nr, nc)
            slice_(Expr(0), False)
            with k.loop(n - 1) as i:
                slice_(i + 1, True)
    ctx.p._dirty = True


def _scan_rows(ctx, dst, src, rows, n):
    """Running sums along each row of an int8 matrix: a chunk of 16 columns adds its upper-triangular sums to the
    carry of the row, is stored, and then adds the complementary weights, which turns the tile into the next carry."""
    k = ctx.k
    block = 4 * DIM
    upper, lower = isa.SPAD_ROWS - 2 * DIM, isa.SPAD_ROWS - DIM
    tri = np.triu(np.ones((DIM, DIM), np.int8))
    k.fence()
    k.config_ex()
    k.config_ld(DIM, state=1)
    k.mvin(k.constant(tri.tobytes()), upper, DIM, DIM, 1)
    k.mvin(k.constant((1 - tri).astype(np.int8).tobytes()), lower, DIM, DIM, 1)
    k.config_ld(n)
    k.config_ld(0, state=2)
    k.config_st(4 * n)
    zero = k.constant(bytes(4 * DIM))
    for m, nm in k.tiles(rows, block):
        for r, nr in k.tiles(nm, DIM):
            k.mvin(zero, r + ACC, nr, DIM, 2)
        for c, nc in k.tiles(n, block):
            for r, nr in k.tiles(nm, DIM):
                k.mvin(src.base + (m + r) * n + c, r * 4, nr, nc)
            for kk, n1 in k.tiles(nc, DIM):
                for r, nr in k.tiles(nm, DIM):
                    k.preload(Expr(upper), r + (ACC | ACCUMULATE), n1, DIM, nr, DIM)
                    k.compute(r * 4 + kk, nr, n1)
                    k.mvout(dst.base + ((m + r) * n + c + kk) * 4, r + (ACC | FULL_ROW), nr, n1)
                    k.preload(Expr(lower), r + (ACC | ACCUMULATE), n1, DIM, nr, DIM)
                    k.compute(r * 4 + kk, nr, n1)
    ctx.p._dirty = True
