"""Named linalg operations: contractions, convolutions, pooling and elementwise operations.

A named operation is its indexing maps plus its scalar body. The maps come from the operation when it carries
them, else from `SPECS`; the body is read as a polynomial, so mixed widths and zero points need no special case.
Every monomial of a reduction is computed over the loops its operands use and broadcast over the others.
"""
from __future__ import annotations

from dataclasses import replace
from math import prod
from types import SimpleNamespace

import numpy as np

from . import isa, scalar
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW
from .kir import Expr
from .prims import SIZE, View

# One word per operand, inputs first, one letter per index; "." is a scalar. A capital D, H or W is the
# convolved index d * stride + z * dilation, h * stride + y * dilation or w * stride + x * dilation.
SPECS = {
    "dot": "k k .", "matvec": "mk k m", "vecmat": "k kn n",
    "matmul": "mk kn mn", "matmul_transpose_a": "km kn mn", "matmul_transpose_b": "mk nk mn",
    "batch_matmul": "bmk bkn bmn", "batch_matmul_transpose_a": "bkm bkn bmn",
    "batch_matmul_transpose_b": "bmk bnk bmn", "batch_reduce_matmul": "bmk bkn mn",
    "batch_matvec": "bmk bk bm", "batch_vecmat": "bk bkn bn",
    "mmt4d": "ikmp jkqp ijmq", "batch_mmt4d": "bikmp bjkqp bijmq",
    "quantized_matmul": "mk kn . . mn", "quantized_batch_matmul": "bmk bkn . . bmn",
    "conv_1d": "W x w", "conv_1d_nwc_wcf": "nWc xcf nwf", "conv_1d_ncw_fcw": "ncW fcx nfw",
    "conv_2d": "HW yx hw", "conv_2d_nchw_fchw": "ncHW fcyx nfhw", "conv_2d_nhwc_hwcf": "nHWc yxcf nhwf",
    "conv_2d_nhwc_fhwc": "nHWc fyxc nhwf", "conv_2d_ngchw_fgchw": "ngcHW fgcyx ngfhw",
    "conv_2d_ngchw_gfchw": "ngcHW gfcyx ngfhw", "conv_2d_nhwgc_gfhwc": "nHWgc gfyxc nhwgf",
    "conv_3d": "DHW zyx dhw", "conv_3d_ndhwc_dhwcf": "nDHWc zyxcf ndhwf", "conv_3d_ncdhw_fcdhw": "ncDHW fczyx nfdhw",
    "depthwise_conv_1d_nwc_wc": "nWc xc nwc", "depthwise_conv_1d_ncw_cw": "ncW cx ncw",
    "depthwise_conv_1d_nwc_wcm": "nWc xcm nwcm", "depthwise_conv_2d_nhwc_hwc": "nHWc yxc nhwc",
    "depthwise_conv_2d_nchw_chw": "ncHW cyx nchw", "depthwise_conv_2d_nhwc_hwcm": "nHWc yxcm nhwcm",
    "depthwise_conv_3d_ndhwc_dhwc": "nDHWc zyxc ndhwc",
}
POOLS = {"nwc": "nWc x nwc", "ncw": "ncW x ncw", "nhwc": "nHWc yx nhwc", "nchw": "ncHW yx nchw",
         "ndhwc": "nDHWc zyx ndhwc", "ncdhw": "ncDHW zyx ncdhw"}
ELEMENTWISE = ("add", "sub", "mul", "div", "div_unsigned", "max", "min", "powf", "copy", "select", "exp", "log", "sqrt",
               "rsqrt", "tanh", "erf", "abs", "negf", "ceil", "floor", "round", "square", "reciprocal")
WINDOW = {"D": ("d", "z"), "H": ("h", "y"), "W": ("w", "x")}
INTEGER = ("i8", "i32")


def _spec(name):
    if name in SPECS:
        return SPECS[name], None
    if name.endswith("_q") and "conv" in name and name[:-2] in SPECS:
        a, b, out = SPECS[name[:-2]].split()
        return f"{a} {b} . . {out}", None
    head, _, kind = name.rpartition("_")
    if head.startswith("pooling_") and head[8:] in POOLS and kind in ("sum", "max", "min"):
        return POOLS[head[8:]], kind
    return None, None


def _maps_of(spec, strides, dilations):
    """Indexing maps of a specification, in the form of lower_linalg._maps, and the number of loops."""
    words = [w.strip(".") for w in spec.split()]
    letters = list(dict.fromkeys(c for w in [words[-1], *words[:-1]] for x in w for c in WINDOW.get(x, (x,))))
    dim = {c: i for i, c in enumerate(letters)}
    spatial = [c for c in "DHW" if any(c in w for w in words)]

    def index(c):
        if c not in WINDOW:
            return 0, {dim[c]: 1}
        i = spatial.index(c)
        return 0, {dim[WINDOW[c][0]]: strides[i] if strides else 1, dim[WINDOW[c][1]]: dilations[i] if dilations else 1}
    return [[index(c) for c in w] for w in words], len(letters)


def _strides(attrs):
    return tuple(tuple(int(x) for x in attrs[k].get_values()) if k in attrs else None for k in ("strides", "dilations"))


def structure(op):
    """(indexing maps, iterator types) of a named operation with a scalar body, or None."""
    from .lower_linalg import _maps
    full = op.op_name.data if op.name == "builtin.unregistered" else op.name
    if not full.startswith("linalg.") or len(op.results) != 1 or len(op.regions) != 1 or len(op.regions[0].blocks) != 1 \
            or len(op.regions[0].block.args) != len(op.operands) or not hasattr(op.results[0].type, "get_shape"):
        return None
    name, shape, attrs = full[7:], op.results[0].type.get_shape(), {**op.properties, **op.attributes}
    if name in ELEMENTWISE:
        if any(not hasattr(o.type, "get_shape") or o.type.get_shape() != shape for o in op.operands):
            return None
        return [[(0, {d: 1}) for d in range(len(shape))] for _ in op.operands], ["parallel"] * len(shape)
    spec, _ = _spec(name)
    given = attrs.get("indexing_maps") or attrs.get("linalg.memoized_indexing_maps")
    if given is not None and not any(c in (spec or "") for c in WINDOW):
        maps, rank = _maps(SimpleNamespace(indexing_maps=given, name=full)), given.data[0].data.num_dims
    elif spec is None:
        return None
    else:
        maps, rank = _maps_of(spec, *_strides(attrs))
    if len(maps) != len(op.operands):
        return None
    kept = {d for _, t in maps[-1] for d in t}
    return maps, ["parallel" if d in kept else "reduction" for d in range(rank)]


def lower(low, op):
    """The value of a named operation, or None when it is not one of these over i8 / i32 elements."""
    from . import lower_linalg as L
    full = op.op_name.data if op.name == "builtin.unregistered" else op.name
    if not full.startswith("linalg.") or len(op.results) != 1 or not op.operands:
        return None
    name, out_type = full[7:], op.results[0].type
    if not hasattr(out_type, "get_shape"):
        return None
    shape, dt = L._ttype(out_type)
    operands = [low.env.get(o) for o in op.operands]
    if any(v is None for v in operands):
        return None
    if name in ("add", "sub", "mul", "max", "min", "copy", "select"):
        return _elementwise(low, op, name, operands, shape, dt)
    if name in ELEMENTWISE:  # the scalar body decides, as it does for a linalg.generic
        s = structure(op)
        return s and low.generic(op, *s, len(operands) - 1)
    attrs = {**op.properties, **op.attributes}
    spec, pool = _spec(name)
    if spec is None and name != "contract" or dt not in INTEGER or len(op.regions) != 1 or not op.regions[0].blocks:
        return None
    given = attrs.get("indexing_maps") or attrs.get("linalg.memoized_indexing_maps")
    if given is not None and not any(c in (spec or "") for c in WINDOW):
        maps, rank = L._maps(SimpleNamespace(indexing_maps=given, name=full)), given.data[0].data.num_dims
    elif spec is None:
        return None
    else:
        maps, rank = _maps_of(spec, *_strides(attrs))
    if len(maps) != len(operands):
        return None
    ext = [None] * rank
    for v, m in zip(operands, maps):
        for size, (c, t) in zip(v.shape, m):
            if c == 0 and list(t.values()) == [1]:
                d, = t
                ext[d] = size if ext[d] is None else min(ext[d], size)
    if None in ext:
        return None
    order = low._order(op, maps[-1], ext)
    if isinstance(operands[-1], L.Undefined):
        low.fail(op, "undefined reduction initializer")
    if prod(shape) == 0:
        return L.Splat(0, shape, dt)
    if prod(ext) == 0:
        return operands[-1]
    if pool in ("max", "min"):
        return _extremum(low, operands[0], operands[-1], maps[0], order, ext, shape, dt, pool == "min")
    return _reduction(low, op, operands, maps, order, ext, shape, dt)


# ---- sums of products ------------------------------------------------------------------------------------------
def _reduction(low, op, operands, maps, order, ext, shape, dt):
    """seed + the sum over the reduced loops of a polynomial of degree at most two in the operands."""
    from . import lower_linalg as L
    from . import words
    block, init = op.regions[0].block, len(operands) - 1
    syms = []
    for i, (v, a) in enumerate(zip(operands, block.args)):
        ty = str(a.type)
        w = int(ty[1:]) if ty in ("i1", *INTEGER) else None
        syms.append(None if w is None else scalar.constant(int(v.value), w) if isinstance(v, L.Splat) and i != init
                    else scalar.argument(i, w, w == 1))
    try:
        r, = scalar.evaluate(block, syms, lambda v: _captured(low, v))
    except scalar.NotPolynomial as why:
        low.fail(op, str(why))
    if not isinstance(r, scalar.Poly):
        low.fail(op, "scalar body")
    terms = {m: c for m, c in r.d.items() if c % (1 << r.width)}
    if terms.pop((init,), 0) % (1 << r.width) != 1 or any(init in m for m in terms):
        low.fail(op, "reduction body")
    views = [None if isinstance(v, (L.Splat, L.Undefined)) else (v, m) for v, m in zip(operands, maps)]
    if any(views[i] is None or views[i][0].dtype not in INTEGER for m in terms for i in m):
        low.fail(op, "reads an unsupported operand")
    reduced = [d for d in range(len(ext)) if d not in order]
    seed = operands[init]
    const = terms.pop((), 0) * prod(ext[d] for d in reduced)
    if isinstance(seed, L.Splat):
        const += int(seed.value)
    used = {m: {d for i in m for _, t in maps[i] for d, c in t.items() if c} for m in terms}
    zero = L.Splat(0, shape, dt)
    if not terms:
        if isinstance(seed, L.Splat):
            return L.Splat(int(scalar.constant(const, r.width).lo), shape, dt)
        return L.Deferred(shape, dt, lambda out: words.linear_combination(low.ctx, out, [(1, low.dense(seed))], const))
    if len(terms) == 1:
        (m, c), = terms.items()
        plain = isinstance(seed, L.Splat) or not const
        if len(m) == 2 and len(used[m]) == len(ext) and plain:
            s = L.Splat(int(scalar.constant(const, r.width).lo), shape, dt) if isinstance(seed, L.Splat) else seed
            return low.contraction(op, *m, c, views, s, isinstance(s, L.Splat) and s.value == 0, order, reduced, ext,
                                   shape, dt)

    def part(m, c):
        """(coefficient, dense tensor of the result shape) of one monomial."""
        size = [n if d in used[m] else 1 for d, n in enumerate(ext)]
        c *= prod(ext[d] for d in reduced if d not in used[m])
        small = tuple(size[d] for d in order)
        if len(m) == 2:
            t = low.dense(low.contraction(op, *m, 1, views, zero, True, order, reduced, size, small, dt))
        else:
            v, amap = views[m[0]]
            t = low.ctx.temp(small, dt)
            src = low.dense(low._permute(low.through(v, amap, size), order + reduced))
            words.reduce_sum(low.ctx, t, src, range(len(order), len(ext)))
        strides = tuple(s if d in used[m] else 0 for d, s in zip(order, L.dense_strides(small)))
        return c, low.dense(L.Access(t, 0, strides, shape))

    def emit(out):
        parts = [part(m, c) for m, c in terms.items()]
        if not isinstance(seed, L.Splat):
            parts.append((1, low.dense(seed)))
        words.linear_combination(low.ctx, out, parts, const)
    return L.Deferred(shape, dt, emit)


def _captured(low, v):
    from . import lower_linalg as L
    x, ty = low.env.get(v), str(v.type)
    return scalar.constant(int(x.value), int(ty[1:])) if isinstance(x, L.Splat) and ty in INTEGER else None


# ---- maximum and minimum ---------------------------------------------------------------------------------------
def _flat(n, width):
    """(offset, rows, cols) covering n dense elements by rows of `width`."""
    q, r = divmod(n, width)
    return ([(0, q, width)] if q else []) + ([(q * width, 1, r)] if r else [])


def _complement(ctx, out, src):
    """out = -1 - src for i8 or i32: every stored byte b becomes -1 - b."""
    p = ctx.p
    for off, rows, cols in _flat(src.nbytes, DIM):
        p.matmul(View(out.base + off, rows, cols, cols), [(View(src.base + off, rows, cols, cols),
                                                           p.const(-np.eye(cols, dtype=np.int8)))],
                 [p.splat(-1, rows, cols)])


def _maximum(ctx, out, a, b):
    """out = max(a, b) elementwise for equal dense i8 or i32 tensors; out may be one of them."""
    from . import contraction as C
    if out.dtype == "i8":
        for off, rows, cols in _flat(out.size, isa.MAX_LOAD_BYTES):
            dst, x, y = (View(t.base + off, rows, cols, cols) for t in (out, a, b))
            C._max_of(ctx, dst, [x, y])
        return
    lanes = []
    w = C._Words(ctx, out.nbytes)
    for t in (a, b):   # whole 16-byte lanes: the padding belongs to kernel storage
        pad = ctx.temp((w.n * DIM,), "i8")
        C._flat_copy(ctx, replace(pad, shape=(t.nbytes,)), t.base)
        lanes.append(w.lanes(pad.base))
    C._flat_copy(ctx, out, w.max(*lanes).base)


def _extremum(low, img, init, amap, order, ext, shape, dt, smallest):
    """out = max (min) of init and the window of img under every result element."""
    from . import contraction as C
    from . import lower_linalg as L
    from . import movement, words
    window = [d for d in range(len(ext)) if d not in order]
    least = -(1 << (8 * SIZE[dt] - 1))
    if isinstance(img, L.Undefined) or img.dtype not in INTEGER or SIZE[img.dtype] > SIZE[dt]:
        return None

    def emit(out):
        ctx = low.ctx
        k, p = ctx.k, ctx.p
        src, seed = low.dense(img), init
        if src.dtype != dt:
            wide = ctx.temp(src.shape, dt)
            words.linear_combination(ctx, wide, [(1, src)])
            src = wide
        if smallest:   # min(x, y) = ~max(~x, ~y)
            t = ctx.temp(src.shape, dt)
            _complement(ctx, t, src)
            src = t
            if isinstance(seed, L.Splat):
                seed = replace(seed, value=-1 - int(seed.value))
            else:
                t = ctx.temp(shape, dt)
                _complement(ctx, t, low.dense(seed))
                seed = low.whole(t)
        trivial = isinstance(seed, L.Splat) and int(scalar.constant(int(seed.value), 8 * SIZE[dt]).lo) == least
        cur = ctx.temp(shape, dt) if smallest else out
        spatial = [i for i, (_, t) in enumerate(amap) if len(t) == 2]
        plain = [i for i in range(len(amap)) if i not in spatial]
        size = [ext[d] for i in spatial for d in amap[i][1] if d in window]
        dilated = any(amap[i][1][d] != 1 and ext[d] > 1 for i in spatial for d in amap[i][1] if d in window)
        if len(spatial) == len(plain) == 2 and not dilated and (dt == "i32" or max(size) <= 9):
            step = [amap[i][1][d] for i in spatial for d in amap[i][1] if d in order]
            res = [ext[d] for i in spatial for d in amap[i][1] if d in order]
            cells = [(n - 1) * s + w for n, s, w in zip(res, step, size)]
            axes = [plain[0], *spatial, plain[1]]
            whole = low.whole(src)
            dims = (src.shape[axes[0]], *cells, src.shape[axes[3]])
            image = low.dense(L.Access(src, 0, tuple(whole.strides[i] for i in axes), dims))
            loops = [next(d for d in amap[i][1] if d in order) for i in axes]
            got = tuple(ext[d] for d in loops)
            same = [d for d in loops if ext[d] > 1] == [d for d in order if ext[d] > 1]
            t = replace(cur, shape=got) if same else ctx.temp(got, dt)
            pool = C.Pool(*cells, tuple(size), tuple(step), (0, 0, 0, 0), least)
            (C.pool_image if dt == "i8" else C._pool_i32)(ctx, t, image.base, image.shape, pool)
            if not same:
                low.store(low._permute(low.whole(t), [loops.index(d) for d in order]), cur)
            if not trivial:
                _maximum(ctx, cur, cur, low.dense(seed))
        else:   # a running maximum over the window positions
            a = low.through(low.whole(src), amap, ext)
            low.store(seed, cur)
            tap = ctx.temp(shape, dt)
            loops = [k.loop(ext[d]) for d in window]
            at = Expr(a.offset)
            for loop, d in zip(loops, window):
                at = at + loop.__enter__() * a.strides[d]
            k.fence()
            p._dirty = False
            movement.move(ctx, tap, 0, L.dense_strides(shape), a.tensor, at, tuple(a.strides[d] for d in order), shape)
            _maximum(ctx, cur, cur, tap)
            for loop in reversed(loops):
                loop.__exit__(None, None, None)
            p._dirty = True
        if smallest:
            _complement(ctx, out, cur)
    return L.Deferred(shape, dt, emit)


# ---- elementwise -----------------------------------------------------------------------------------------------
def product(ctx, out, a, b):
    """out = a * b elementwise, wrapped to out's width; dense i8 / i32 tensors of equal size.

    Sixteen elements of a are stored 17 bytes apart in a zeroed 16 x 16 block, which reads back as diag(a);
    diag(a) @ b is the product. Words are signed-byte digits whose products of equal weight share a sum.
    """
    from . import words
    k, p, n = ctx.k, ctx.p, out.size
    if n == 0:
        return
    if a.dtype == "i32" and b.dtype == "i8":
        a, b = b, a
    count, chunk = SIZE[out.dtype], DIM * DIM
    xs, ys = ([d.base for d in words._planes(ctx, t, count)] for t in (a, b))
    pairs = [[(i, s - i) for i in range(len(xs)) if 0 <= s - i < len(ys)] for s in range(count)]
    planes = [(s, ctx.temp((n,), "i32")) for s in range(count) if pairs[s]]
    if len(planes) == 1 and out.dtype == "i32":
        planes = [(0, out)]
    spread = [p.temp(chunk, DIM, tag="diag") for _ in xs]
    for v in spread:
        p.fill(v, 0)
    right = isa.SPAD_ROWS // 2
    for c, nc in k.tiles(n, chunk):
        k.fence()
        k.config_ex()
        k.config_ld(1)
        k.config_st(DIM + 1)
        for x, v in zip(xs, spread):
            for t, nt in k.tiles(nc, DIM):
                k.mvin(x + c + t, t, nt, 1)
                k.mvout(v.base + t * DIM, t, nt, 1)
        k.fence()
        k.config_ld(DIM)
        k.config_ld(1, state=1)
        k.config_st(4)
        for t, nt in k.tiles(nc, DIM):
            for i, v in enumerate(spread):
                k.mvin(v.base + t * DIM, t + i * chunk, nt, DIM)
            for j, y in enumerate(ys):
                k.mvin(y + c + t, t + right + j * chunk, nt, 1, 1)
        for s, dst in planes:
            for t, nt in k.tiles(nc, DIM):
                for m, (i, j) in enumerate(pairs[s]):
                    k.preload(t + right + j * chunk, t + s * chunk + (ACC | (ACCUMULATE if m else 0)), nt, 1, nt, 1)
                    k.compute(t + i * chunk, nt, nt)
                k.mvout(dst.base + (c + t) * 4, t + s * chunk + (ACC | FULL_ROW), nt, 1)
    p._dirty = True
    if planes[0][1] is not out:
        words.linear_combination(ctx, out, [(1 << (8 * s), t) for s, t in planes])


def _elementwise(low, op, name, operands, shape, dt):
    from . import lower_linalg as L
    from . import words
    ident = [(0, {d: 1}) for d in range(len(shape))]
    inputs = operands[:-1]
    if any(isinstance(v, L.Undefined) for v in inputs):
        return None
    if name == "select":
        return _select(low, inputs, shape, dt)
    if name == "copy" and inputs[0].dtype != dt:
        if inputs[0].dtype not in INTEGER or dt not in INTEGER:
            return None
        if isinstance(inputs[0], L.Splat):
            return L.Splat(int(scalar.constant(int(inputs[0].value), 8 * SIZE[dt]).lo), shape, dt)
        return L.Deferred(shape, dt, lambda out: words.linear_combination(low.ctx, out, [(1, low.dense(inputs[0]))]))
    live = [v for v in inputs if not isinstance(v, L.Splat)]
    integer = dt in INTEGER and all(v.dtype == dt for v in inputs)
    if name in ("max", "min") and integer:
        a, b = inputs
        if not live:
            v = (max if name == "max" else min)(int(scalar.constant(int(x.value), 8 * SIZE[dt]).lo) for x in inputs)
            return L.Splat(v, shape, dt)
        if not (name == "max" and len(live) == 1 and any(isinstance(v, L.Splat) and int(v.value) == 0 for v in inputs)):
            def emit(out):
                x, y = low.dense(a), low.dense(b)
                if name == "max":
                    _maximum(low.ctx, out, x, y)
                    return
                u, v, w = (low.ctx.temp(shape, dt) for _ in range(3))
                _complement(low.ctx, u, x)
                _complement(low.ctx, v, y)
                _maximum(low.ctx, w, u, v)
                _complement(low.ctx, out, w)
            return L.Deferred(shape, dt, emit) if prod(shape) else L.Splat(0, shape, dt)
    if name == "mul" and integer and len(live) == 2:
        return L.Deferred(shape, dt, lambda out: product(low.ctx, out, low.dense(inputs[0]), low.dense(inputs[1])))
    return low.generic(op, [ident] * len(operands), ["parallel"] * len(shape), len(inputs))


def _select(low, inputs, shape, dt):
    """cond ? a : b = b + cond * (a - b), exact on the storage bits of any 1- or 4-byte type."""
    from . import lower_linalg as L
    from . import words
    cond, a, b = inputs
    bits = {"i1": "i8", "i8": "i8", "i32": "i32", "f32": "i32"}.get(dt)
    if cond.dtype != "i1" or bits is None or a.dtype != dt or b.dtype != dt:
        return None
    if isinstance(cond, L.Splat):
        return a if int(cond.value) else b

    def emit(out):
        ctx, out = low.ctx, replace(out, dtype=bits)
        if not cond.shape and shape:
            c = low.dense(L.Access(low.dense(cond), 0, (0,) * len(shape), shape))
        else:
            c = low.dense(cond)
        c = replace(c, dtype="i8")

        def split(v, s):
            if isinstance(v, L.Splat):
                return [], s * low.storage(v)
            return [(s, replace(low.dense(v), dtype=bits))], 0
        (ta, ka), (tb, kb), (tn, kn) = split(a, 1), split(b, 1), split(b, -1)
        if not ta and not tn:
            words.linear_combination(ctx, out, [(ka + kn, c)], kb)
            return
        d, t = (ctx.temp(shape, bits) for _ in range(2))
        words.linear_combination(ctx, d, ta + tn, ka + kn)
        product(ctx, t, c, d)
        words.linear_combination(ctx, out, [(1, t), *tb], kb)
    return L.Deferred(shape, dt, emit) if prod(shape) else L.Splat(0, shape, dt)
