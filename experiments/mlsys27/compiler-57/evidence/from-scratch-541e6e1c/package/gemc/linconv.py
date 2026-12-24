"""Contractions over overlapping windows (convolutions) without storing the windows.

One operand, the image, is read through strides under which iteration points share elements. It streams straight
from DRAM: result rows are a nest of strided positions, the reduction is a nest of taps around a contiguous run, and
all taps of a result tile accumulate in one accumulator residency (contraction.contract). The other operand is laid
out once as dense weights [K, N]. The image may first be stored with another dimension innermost (channels last),
which costs one copy of the image and makes the runs long; candidates are emitted into a scratch kernel and the
cheapest is kept. Storing every window densely is the candidate that is always legal.

Words are signed-byte digit planes. The products of weight 2**8s pair image plane i with weight plane s - i; with the
weight planes stored in descending order those pairs are one more tap loop.

`Reshaped` keeps a strided view lazy through collapse_shape / expand_shape; `lower` splits the loops again.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from . import contraction, isa, movement, words
from . import lower_linalg as L
from .ctx import Ctx, Tensor
from .isa import DIM
from .kir import Expr, Fence, Loop, Rocc
from .prims import SIZE, View


# ---- lazy reshapes ---------------------------------------------------------------------------------------------
@dataclass
class Reshaped(L.Deferred):
    """The row-major elements of the strided view `source` under another shape; stored only if somebody asks."""
    source: object = None


@dataclass
class Windowed(L.Deferred):
    """A contraction over windows that is not emitted yet: another initial value can still join it."""
    job: object = None
    seed: object = None     # Side over the kept loops, or None
    const: int = 0


def reshape(low, v, shape):
    """v under a new shape without storing it, or None when it is dense or not a view."""
    if isinstance(v, Windowed) and v.done is None and not low.shared(v):
        return _windowed(low, v.job, v.seed, v.const, tuple(shape))
    source = v.source if isinstance(v, Reshaped) else v
    if not isinstance(source, L.Access) or not prod(shape):
        return None
    if all(n == 1 or s == d for n, s, d in zip(source.shape, source.strides, L.dense_strides(source.shape))):
        return None
    return Reshaped(tuple(shape), source.dtype, lambda out: low.store(source, replace(out, shape=source.shape)),
                    source=source)


def _refine(a, b):
    """Split two nests [(extent, stride)] of equal extent into common extents: [(extent, a stride, b stride)] or None."""
    a, b, out = [x for x in a if x[0] != 1], [x for x in b if x[0] != 1], []
    while a and b:
        (n, s), (m, t) = a.pop(), b.pop()
        e = min(n, m)
        if n % e or m % e:
            return None
        if n > e:
            a.append((n // e, s * e))
        if m > e:
            b.append((m // e, t * e))
        out.append((e, s, t))
    return None if a or b else out[::-1]


# ---- operands --------------------------------------------------------------------------------------------------
@dataclass
class Side:
    """One operand over the refined loops: element = tensor.flat[offset + index . strides]."""
    tensor: Tensor
    offset: int
    strides: tuple = ()
    lazy: bool = False      # reached through a lazy reshape


def _operand(low, view, ext):
    """(tensor, offset, nest of every loop, reached through a lazy reshape)."""
    v, amap = view
    loops = [next(iter(t)) if c == 0 and list(t.values()) == [1] else None for c, t in amap]
    if isinstance(v, Reshaped) and None not in loops and len(set(loops)) == len(loops) \
            and all(ext[d] == n for d, n in zip(loops, v.shape)):
        src = v.source
        got = _refine(list(zip(src.shape, src.strides)), [(n, 0) for n in v.shape])
        if got is not None:
            nests, rest = [[(n, 0)] for n in ext], [(n, s) for n, s, _ in got]
            for d, n in reversed(list(zip(loops, v.shape))):
                part = []
                while prod(e for e, _ in part) < n:
                    part.insert(0, rest.pop())
                nests[d] = part
            return src.tensor, src.offset, nests, True
    a = low.through(v, amap, ext)
    return a.tensor, a.offset, [[(n, s)] for n, s in zip(ext, a.strides)], False


def _box(side, loops):
    """(low coordinate, extent, coefficient of every loop) per tensor dimension, or None when they do not separate."""
    out, left = [], [abs(s) for s in side.strides]
    offset = side.offset
    for size, unit in zip(side.tensor.shape, L.dense_strides(side.tensor.shape)):
        coef = []
        for i, s in enumerate(side.strides):
            q, left[i] = divmod(left[i], unit) if size > 1 else (0, left[i])
            coef.append(q if s >= 0 else -q)
        first, offset = divmod(offset, unit)
        lo = first + sum(min(0, c * (n - 1)) for c, n in zip(coef, loops))
        hi = first + sum(max(0, c * (n - 1)) for c, n in zip(coef, loops))
        if lo < 0 or hi >= size:
            return None
        out.append((lo, hi - lo + 1, coef, first - lo))
    return out if not any(left) and not offset else None


def _planes(ctx, side, count, descending):
    """The operand's signed-byte planes in one tensor [planes, elements]: (base, planes)."""
    t = side.tensor
    if t.dtype == "i8":
        return t.base, 1
    store = ctx.temp((count, t.size), "i8")
    at = [Tensor(store.name, t.shape, "i8", store.base + (count - 1 - j if descending else j) * t.size)
          for j in range(count)]
    words._planes(ctx, t, count, at)
    return store.base, count


def _cropped(ctx, side, loops):
    """An i32 operand reading a small part of its tensor copies that part first: only it needs digits."""
    box = _box(side, loops) if side.tensor.dtype == "i32" else None
    if box is None or 2 * prod(b[1] for b in box) > side.tensor.size:
        return side
    shape = tuple(b[1] for b in box)
    t = ctx.temp(shape, "i32")
    unit, dense = L.dense_strides(side.tensor.shape), L.dense_strides(shape)
    movement.move(ctx, t, 0, dense, side.tensor, sum(b[0] * u for b, u in zip(box, unit)), unit, shape)
    return Side(t, sum(b[3] * d for b, d in zip(box, dense)),
                tuple(sum(b[2][i] * d for b, d in zip(box, dense)) for i in range(len(loops))))


# ---- emission --------------------------------------------------------------------------------------------------
@dataclass
class Job:
    loops: list         # extents of the refined loops
    kept: list          # loops of the result, in result order
    reduced: list
    sides: tuple
    coef: int
    dtype: str


def _split(job, left):
    """Result loops as (batch, rows, columns): shared, not read by the weights, read by the weights alone."""
    x, w = job.sides[left].strides, job.sides[1 - left].strides
    batch = [d for d in job.kept if x[d] and w[d]]
    cols = [d for d in job.kept if w[d] and not x[d]]
    return batch, [d for d in job.kept if d not in batch and d not in cols], cols


def _layouts(job, left):
    """Image layouts worth trying: as stored (None), one tensor dimension innermost (its index), windows ("dense")."""
    side = job.sides[left]
    _, rows, _ = _split(job, left)
    inner = [side.strides[d] for d in rows][-1:] or [0]
    out = [None] if inner[0] >= 0 else []
    box = _box(side, job.loops)
    if box is not None:
        used = [i for i, b in enumerate(box) if b[1] > 1]
        for i in used[:-1]:
            if any(box[i][2][d] for d in job.reduced):
                out.append(i)
        if used and inner[0] < 0:
            out.append(used[-1])
        out = [i for i in out if i is None or not rows or
               all(box[t][2][rows[-1]] >= 0 for t in range(len(box)))]
    return out + ["dense"]


class _Rows(View):
    """One value per row, stored sixteen times: every 16-column tile reads the same columns."""

    def at(self, r=0, c=0):
        return self.base + r * self.stride


def _emit(ctx, out, job, seed, const, left, layout):
    k, p = ctx.k, ctx.p
    loops, count = job.loops, SIZE[job.dtype]
    batch, rows, cols = _split(job, left)
    image, weights = (_cropped(ctx, job.sides[s], loops) for s in (left, 1 - left))
    base, na = _planes(ctx, image, count, False)
    pitch, stride, offset = image.tensor.size, list(image.strides), image.offset
    source = Tensor("planes", (na, pitch), "i8", base)
    if layout is not None:
        if layout == "dense":
            axes = batch + rows + job.reduced
            shape, start, step = tuple(loops[d] for d in axes), offset, tuple(stride[d] for d in axes)
            dense = L.dense_strides(shape)
            stride, offset = [dense[axes.index(d)] if d in axes else 0 for d in range(len(loops))], 0
        else:
            box, unit = _box(image, loops), L.dense_strides(image.tensor.shape)
            axes = [i for i in range(len(box)) if i != layout] + [layout]
            shape, step = tuple(box[i][1] for i in axes), tuple(unit[i] for i in axes)
            start, dense = sum(b[0] * u for b, u in zip(box, unit)), L.dense_strides(shape)
            stride = [sum(box[i][2][d] * s for i, s in zip(axes, dense)) for d in range(len(loops))]
            offset = sum(box[i][3] * s for i, s in zip(axes, dense))
        stored = ctx.temp((na, *shape), "i8")
        movement.move(ctx, stored, 0, L.dense_strides(stored.shape), source, start, (pitch, *step), stored.shape)
        base, pitch = stored.base, prod(shape)
    taps = sorted(job.reduced, key=lambda d: -stride[d])

    # weights [batch, plane, K, N], planes descending
    wbase, nb = _planes(ctx, weights, count, True)
    n = weights.tensor.size
    dims = [(loops[d], weights.strides[d]) for d in batch] + [(nb, n)] + [(loops[d], weights.strides[d]) for d in taps + cols]
    wshape = tuple(e for e, _ in dims)
    if all(e == 1 or s == want for (e, s), want in zip(dims, L.dense_strides(wshape))):
        wbase = wbase + weights.offset
    else:
        packed = ctx.temp(wshape, "i8")
        movement.move(ctx, packed, 0, L.dense_strides(wshape), Tensor("planes", (nb, n), "i8", wbase), weights.offset,
                      tuple(s for _, s in dims), wshape)
        wbase = packed.base

    B, M, N, K = (prod(loops[d] for d in g) for g in (batch, rows, cols, taps))
    canon = batch + rows + cols
    straight = canon == job.kept
    planes = range(min(count, na + nb - 1))
    whole = job.dtype == "i32" and len(planes) == 1 and job.coef == 1       # the accumulator is the result

    # an initial value that is constant along the rows or along the columns joins the sum of plane 0
    along = seed.strides if seed is not None else (0,) * len(loops)
    column = row = None
    if (seed is not None or const) and job.coef == 1:
        free = [not any(along[d] for d in g) for g in (batch + rows, cols)]
        if any(free):
            axes, pad = (cols, ()) if free[0] else (batch + rows, (DIM,))
            t = ctx.temp(tuple(loops[d] for d in axes) + pad, "i32")
            if seed is None:
                movement.fill(ctx, t, const)
            else:
                u = ctx.temp(t.shape, "i32") if const else t
                movement.move(ctx, u, 0, L.dense_strides(t.shape), seed.tensor, seed.offset,
                              tuple(along[d] for d in axes) + (0,) * len(pad), t.shape)
                if const:
                    words.linear_combination(ctx, t, [(1, u)], const)
            column, row = (t, None) if free[0] else (None, t)
            seed, const = None, 0
    seeded = seed is not None or const != 0
    final = whole and straight and not seeded
    sums = [out if final and row is None else ctx.temp((B, M, N), "i32") for _ in planes]
    k.fence()
    nest = [k.loop(loops[d]) for d in batch]
    at, index = Expr(offset), Expr(0)
    for loop, d in zip(nest, batch):
        i = loop.__enter__()
        at, index = at + i * stride[d], index * loops[d] + i
    for s, dst in zip(planes, sums):
        i0 = max(0, s - nb + 1)
        pairs = min(s, na - 1) - i0 + 1
        src = contraction.Source.of(base + at + i0 * pitch, [(loops[d], stride[d]) for d in rows] or [(1, 0)],
                                    [(pairs, pitch)] + [(loops[d], stride[d]) for d in taps])
        first = nb - 1 - (s - i0)
        p._dirty = False    # nothing in the loop reads what it writes
        contraction.contract(ctx, View(dst.base + index * (M * N * 4), M, N, N * 4, "i32"), src,
                             View(wbase + index * (nb * K * N) + first * K * N, pairs * K, N, N),
                             bias=column.base if column is not None and s == 0 else None)
    for loop in reversed(nest):
        loop.__exit__(None, None, None)
    p._dirty = True

    if row is not None:
        t = out if final else ctx.temp((B, M, N), "i32")
        ctx.p.accumulate(View(t.base, B * M, N, N * 4, "i32"),
                         [View(sums[0].base, B * M, N, N * 4, "i32"), _Rows(row.base, B * M, N, 4 * DIM, "i32")])
        sums[0] = t
    terms = [(job.coef << (8 * s), t) for s, t in enumerate(sums)]
    extra = []
    if seed is not None:
        shape = tuple(loops[d] for d in job.kept)
        t = ctx.temp(shape, seed.tensor.dtype)
        movement.move(ctx, t, 0, L.dense_strides(shape), seed.tensor, seed.offset, tuple(along[d] for d in job.kept), shape)
        extra = [(1, t)]
    if straight:
        if sums[0] is not out:
            words.linear_combination(ctx, out, terms + extra, const)
        return
    if whole:
        t = sums[0]
    else:
        t = ctx.temp((B, M, N), job.dtype)
        words.linear_combination(ctx, t, terms)
    shape = tuple(loops[d] for d in job.kept)
    dense = L.dense_strides(tuple(loops[d] for d in canon))
    u = ctx.temp(shape, job.dtype) if seeded else out
    movement.move(ctx, u, 0, L.dense_strides(shape), t, 0, tuple(dense[canon.index(d)] for d in job.kept), shape)
    if seeded:
        words.linear_combination(ctx, out, [(1, u)] + extra, const)


# ---- choice ----------------------------------------------------------------------------------------------------
def cost(body, wide=None):
    """Estimated cycles of a kernel body: memory beats, mesh tiles, commands and fences."""
    wide, total = {} if wide is None else wide, 0
    for x in body:
        if isinstance(x, Loop):
            total += x.count * cost(x.body, wide)
        elif isinstance(x, Fence):
            total += 150
        elif isinstance(x, Rocc):
            total += 6
            r2 = x.rs2.const
            rows, cols, acc = r2 >> 48 & 0xffff, r2 >> 32 & 0xffff, r2 >> 31 & 1
            if x.funct == isa.CONFIG and x.rs1.const & 3 == 1:
                wide[x.rs1.const >> 3 & 3] = 1 if x.rs1.const >> 2 & 1 else 4
            elif x.funct in isa.LOAD_FUNCT.values():
                state = next(s for s, f in isa.LOAD_FUNCT.items() if f == x.funct)
                total += 2 * rows * -(-cols * (wide.get(state, 4) if acc else 1) // 16)
            elif x.funct == isa.MVOUT:
                total += 2 * rows * -(-cols * (4 if acc and r2 >> 29 & 1 else 1) // 16)
            elif x.funct in (isa.COMPUTE_PRELOADED, isa.COMPUTE_ACCUMULATE):
                total += 21
    return total


def _best(job, seed, const):
    """The cheapest (streamed operand, its layout), each candidate emitted into a scratch kernel."""
    options = [(s, layout) for s in (0, 1) for layout in _layouts(job, s)]

    def price(option):
        ctx = Ctx(0)
        out = Tensor("out", tuple(job.loops[d] for d in job.kept), job.dtype, ctx.k.temp(1))
        _emit(ctx, out, job, seed, const, *option)
        return cost(ctx.k.body)
    return min(options, key=price)


def _windowed(low, job, seed, const, shape):
    return Windowed(shape, job.dtype, lambda out: _emit(low.ctx, out, job, seed, const, *_best(job, seed, const)),
                    job=job, seed=seed, const=const)


def _initial(low, job, a):
    """The view `a` of the result's elements as a Side over the kept loops."""
    kept = [job.loops[d] for d in job.kept]
    parts = _refine(list(zip(a.shape, a.strides)), [(n, 0) for n in kept])
    if parts is None or [n for n, _, _ in parts] != kept:
        t = low.dense(a)
        a, steps = low.whole(t), L.dense_strides(kept)
    else:
        steps = [s for _, s, _ in parts]
    strides = [0] * len(job.loops)
    for d, s in zip(job.kept, steps):
        strides[d] = s
    return Side(a.tensor, a.offset, tuple(strides))


def absorb(low, v, a, const):
    """v + a + const as one contraction: v a window contraction nobody else reads, a a view of the same shape."""
    if not isinstance(v, Windowed) or v.done is not None or low.shared(v) or v.seed is not None \
            or a.dtype not in SIZE or SIZE[a.dtype] > SIZE[v.dtype] or tuple(a.shape) != tuple(v.shape):
        return None
    return _windowed(low, v.job, _initial(low, v.job, a), v.const + const, v.shape)


def lower(low, views, i, j, coef, seed, zero, order, reduced, ext, shape, dt):
    """seed + coef * sum of views[i] * views[j] over the reduced loops, or None when neither operand is a window view."""
    if dt not in SIZE or 0 in ext or any(views[x][0].dtype not in SIZE for x in (i, j)):
        return None
    if isinstance(seed, L.Undefined):
        return None
    (ta, oa, na, la), (tb, ob, nb, lb) = (_operand(low, views[x], ext) for x in (i, j))
    loops, kept, inner, sa, sb = [], [], [], [], []
    for group, dims in ((kept, order), (inner, reduced)):
        for d in dims:
            parts = _refine(na[d], nb[d])
            if parts is None:
                return None
            for n, x, y in parts:
                group.append(len(loops))
                loops.append(n)
                sa.append(x)
                sb.append(y)
    sides = (Side(ta, oa, tuple(sa), la), Side(tb, ob, tuple(sb), lb))

    def windows(side):
        points = prod(n for n, s in zip(loops, side.strides) if s)
        if side.lazy or points > 1 + sum((n - 1) * abs(s) for n, s in zip(loops, side.strides)):
            return True
        # a tensor dimension indexed by a result loop plus a reduced loop, whatever the strides skip
        return any(any(c[d] for d in kept) and any(c[d] for d in inner) for _, _, c, _ in _box(side, loops) or ())
    if not any(windows(s) for s in sides):
        return None
    job = Job(loops, kept, inner, sides, int(coef), dt)
    if isinstance(seed, L.Splat):
        return _windowed(low, job, None, int(seed.value), shape)
    return _windowed(low, job, _initial(low, job, low.access(seed)), 0, shape)
