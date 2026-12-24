"""MOVEMENT, CONCAT, INSERT_SLICE and FILL: value-preserving copies on the DMA (see `copyplan`).

Every operation becomes stages of affine copy regions; a fence separates two stages only where the later one reads
destination bytes the earlier one wrote (padding of several dims, overwriting insertion).

Chains: `_fuse` plans all movement ops of a program at the first one.  An intermediate read only by movement ops is
composed into its readers (`copyfuse.compose`) and never written; any other value keeps its write, and its readers
may still read the original source.  The persisted commands are not touched: only the device program is fused.
"""
from __future__ import annotations

import math
import struct
from dataclasses import replace
from fractions import Fraction

from ..copyfuse import MAX_REGIONS, compose
from ..copyplan import Region, _device_readout, copy_commands, emit_copy, readout_scale_for
from ..devir import Buf, Kernel
from ..llvm_emit import UNROLL_LIMIT, _Emitter
from ..program import Decline, prod, row_major
from ..registry import lowers

_FENCE_COST = 8  # commands an extra stage has to save


def _ints(op, key, rank=None, at_least=None):
    v = op.attrs.get(key)
    if v is None:
        raise Decline(f"{op.kind} needs the attribute {key}", op.kind)
    if not isinstance(v, (list, tuple)) or any(isinstance(x, bool) or not isinstance(x, int) for x in v):
        raise Decline(f"{key} must be a list of integers", op.kind)
    if rank is not None and len(v) != rank:
        raise Decline(f"{key} has {len(v)} entries for rank {rank}", op.kind)
    if at_least is not None and any(x < at_least for x in v):
        raise Decline(f"{key} entries must be at least {at_least}", op.kind)
    return [int(x) for x in v]


def _need(cond, why, op):
    if not cond:
        raise Decline(why, op.kind)


def _exact_scales(value):
    """The rationals a binary scalar attribute can denote: its literal and its binary32 value."""
    if not math.isfinite(value) or abs(value) > 3e38:
        raise Decline("a movement scale must be finite")
    return {Fraction(value), Fraction(struct.unpack("<f", struct.pack("<f", value))[0])}


def _mode(op, src_dtype, dst_dtype, scale=None, pair=None):
    """How values change container: raw bits, i8 -> i32, or the exact int8 rescale on the readout."""
    declared = op.attrs.get("output_dtype", dst_dtype)
    _need(declared == dst_dtype, f"output_dtype {declared} differs from the destination type {dst_dtype}", op)
    exact = None
    if pair is not None:
        num, den = (int(str(x)) for x in pair)
        _need(den > 0, "scale_denominator must be positive", op)
        exact = {Fraction(num, den)}
    elif scale is not None:
        exact = _exact_scales(float(scale))
    if exact is not None and exact != {Fraction(1)}:
        _need(src_dtype == dst_dtype == "i8", f"rescaling {src_dtype} to {dst_dtype} has no exact device path", op)
        s = readout_scale_for(*sorted(exact))
        _need(s is not None, "no binary32 readout multiplier equals clamp(RNE(x * scale)) on every int8 code", op)
        return s
    if src_dtype == dst_dtype:
        return "raw"
    if (src_dtype, dst_dtype) == ("i8", "i32"):
        return "widen"
    raise Decline(f"movement from {src_dtype} to {dst_dtype} changes the container without a device path", op.kind)


def affine_region(dst, dst_off, dst_strides, src, src_off, src_strides, sizes, src_elem, dst_elem, mode="raw"):
    """Region from ELEMENT offsets and strides (one stride per entry of `sizes`)."""
    return Region(dst, dst_off * dst_elem, src, src_off * src_elem,
                  tuple((n, d * dst_elem, s * src_elem) for n, d, s in zip(sizes, dst_strides, src_strides)),
                  src_elem, mode)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def movement_view(op, src_shape, dst_shape):
    """Single-region forms as (sizes, dst strides, source offset, source strides) in elements, else None (pad).

    Validates every attribute and the declared destination shape; raises Decline on a mismatch."""
    form, r = op.attrs.get("form", "identity"), len(src_shape)
    ss, ds = row_major(src_shape), row_major(dst_shape)

    def same(shape):
        _need(tuple(shape) == tuple(dst_shape), f"{form} yields {tuple(shape)}, not the declared {tuple(dst_shape)}", op)

    if form == "identity":
        same(src_shape)
        return dst_shape, ds, 0, ss
    if form == "reshape":
        _need(prod(src_shape) == prod(dst_shape), "reshape changes the number of elements", op)
        return (prod(src_shape),), (1,), 0, (1,)
    if form == "permute":
        perm = _ints(op, "perm", r)
        perm = [p + r if p < 0 else p for p in perm]
        _need(sorted(perm) == list(range(r)), "perm is not a permutation", op)
        same([src_shape[p] for p in perm])
        return dst_shape, ds, 0, [ss[p] for p in perm]
    if form == "slice":
        off, sizes, st = _ints(op, "offsets", r), _ints(op, "sizes", r, 1), _ints(op, "strides", r)
        for o, n, s, d in zip(off, sizes, st, src_shape):
            _need(s != 0 and 0 <= o < d and 0 <= o + (n - 1) * s < d, "slice leaves its source", op)
        same(sizes)
        return sizes, ds, _dot(off, ss), [a * b for a, b in zip(st, ss)]
    if form == "broadcast":
        lead = len(dst_shape) - r
        _need(lead >= 0 and all(a in (1, b) for a, b in zip(src_shape, dst_shape[lead:])),
              f"{tuple(src_shape)} does not broadcast to {tuple(dst_shape)}", op)
        return dst_shape, ds, 0, [0] * lead + [0 if a == 1 else s for a, s in zip(src_shape, ss)]
    if form == "repeat":
        rep = _ints(op, "repeats", None, 1)
        lead = len(rep) - r
        _need(lead >= 0, "repeats has fewer entries than the source rank", op)
        shape = [1] * lead + list(src_shape)
        same([a * b for a, b in zip(rep, shape)])
        return (list(rep) + shape, [n * d for n, d in zip(shape, ds)] + list(ds), 0,
                [0] * len(rep) + [0] * lead + list(ss))
    if form == "upsample":
        sc = _ints(op, "scales", r, 1)
        same([a * b for a, b in zip(sc, src_shape)])
        return list(src_shape) + sc, [a * b for a, b in zip(sc, ds)] + list(ds), 0, list(ss) + [0] * r
    if form == "as_strided":
        sizes = _ints(op, "sizes", None, 1)
        st, off = _ints(op, "strides", len(sizes), 1), op.attrs.get("storage_offset", 0)
        last = off + sum((n - 1) * s for n, s in zip(sizes, st))
        _need(off >= 0 and last < prod(src_shape), "as_strided reads outside its source", op)
        same(sizes)
        return sizes, ds, off, st
    if form == "pad":
        return None
    raise Decline(f"movement form {form!r} is not defined", op.kind)


def _pad_stages(op, S, src_shape, es, D, dst_shape, ed, mode, dtype):
    r = len(src_shape)
    low, high, kind = _ints(op, "low", r, 0), _ints(op, "high", r, 0), op.attrs.get("mode")
    _need(tuple(a + b + c for a, b, c in zip(low, src_shape, high)) == tuple(dst_shape),
          "padded extents differ from the declared destination", op)
    _need(kind in ("constant", "reflect", "replicate"), f"pad mode {kind!r} is not defined", op)
    ss, ds = row_major(src_shape), row_major(dst_shape)
    body = affine_region(D, _dot(low, ds), ds, S, 0, ss, src_shape, es, ed, mode)
    if kind == "constant":
        pattern = element_bits(op, op.attrs.get("value_code"), dtype)
        if isinstance(mode, float):  # the ABI does not say whether `scale` also applies to the quantized pad code
            code = int.from_bytes(pattern, "little", signed=True)
            _need(_device_readout(code, mode) == code, "a rescaling pad whose value_code the scale would change", op)
        regions = [body]
        lo, sizes = [0] * r, list(dst_shape)
        for d in range(r):  # slabs of dim d: dims before d are already limited to the interior
            for at, n in ((0, low[d]), (low[d] + src_shape[d], high[d])):
                if n:
                    regions.append(affine_region(D, _dot(lo, ds) + at * ds[d], ds, pattern, 0, [0] * r,
                                                 sizes[:d] + [n] + sizes[d + 1:], ed, ed))
            lo[d], sizes[d] = low[d], src_shape[d]
        return [regions]
    if kind == "reflect":
        _need(all(max(a, b) < n for a, b, n in zip(low, high, src_shape)), "reflection wider than its source", op)
    stages, done = [[body]], []
    for d in reversed([d for d in range(r) if low[d] or high[d]]):
        lo = [0 if e in done else low[e] for e in range(r)]
        sizes = [dst_shape[e] if e in done else src_shape[e] for e in range(r)]
        # The innermost padded dim reads the source; the others replicate already padded destination rows.
        X, xs, xo, m, ex = (D, ds, _dot(lo, ds), "raw", ed) if done else (S, ss, 0, mode, es)
        n, regions = src_shape[d], []
        for at, count, first in ((0, low[d], low[d] if kind == "reflect" else 0),
                                 (low[d] + n, high[d], n - 2 if kind == "reflect" else n - 1)):
            if count:
                dst_at = _dot(lo, ds) + (at - lo[d]) * ds[d]
                st = list(xs)
                st[d] = -xs[d] if kind == "reflect" else 0
                regions.append(affine_region(D, dst_at, ds, X, xo + first * xs[d], st,
                                             sizes[:d] + [count] + sizes[d + 1:], ex, ed, m))
        if done:
            stages.append(regions)
        else:
            stages[0] += regions
        done.append(d)
    return stages


def element_bits(op, code, dtype):
    """Little-endian storage of one integer code."""
    if code is None:
        raise Decline(f"{op.kind} needs value_code", op.kind)
    width = {"i1": 1, "i8": 8, "ui8": 8, "i16": 16, "i32": 32, "i64": 64}.get(dtype)
    if width is None:
        if code == 0 and dtype in ("f16", "bf16", "f32", "f64"):
            return bytes({"f16": 2, "bf16": 2, "f32": 4, "f64": 8}[dtype])
        raise Decline(f"an integer code cannot state a {dtype} bit pattern", op.kind)
    if isinstance(code, float) and code == int(code):
        code = int(code)
    if not isinstance(code, int):
        raise Decline("value_code must be an integer", op.kind)
    code = int(code)
    lo, hi = (0, 1 << width) if dtype in ("i1", "ui8") else (-(1 << width - 1), 1 << width - 1)
    if not lo <= code < hi and not (dtype == "i1" and code == -1):
        raise Decline(f"value_code {code} does not fit {dtype}", op.kind)
    nbytes = max(1, width // 8)
    return (code & (1 if dtype == "i1" else (1 << width) - 1)).to_bytes(nbytes, "little")


def movement_stages(op, src_buf, src, dst_buf, dst):
    """Stages of regions realizing one ABI MOVEMENT from Tensor `src` to Tensor `dst`."""
    pair = None
    if "scale_numerator" in op.attrs or "scale_denominator" in op.attrs:
        _need("scale_numerator" in op.attrs and "scale_denominator" in op.attrs, "half of a rational scale", op)
        pair = (op.attrs["scale_numerator"], op.attrs["scale_denominator"])
    _need(op.attrs.get("zero_point", 0) == 0, "a movement zero point has no device path", op)
    mode = _mode(op, src.dtype, dst.dtype, op.attrs.get("scale"), pair)
    view = movement_view(op, src.shape, dst.shape)
    if view is None:
        return _pad_stages(op, src_buf, src.shape, src.elem, dst_buf, dst.shape, dst.elem, mode, dst.dtype)
    sizes, dstr, off, sstr = view
    return [[affine_region(dst_buf, 0, dstr, src_buf, off, sstr, sizes, src.elem, dst.elem, mode)]]


def emit_stages(cx, stages):
    for i, regions in enumerate(stages):
        if i:
            cx.k.fence()
        emit_copy(cx, regions)


# ---- one operation -> alternatives, each a list of stages -------------------------------------------------------------
def _fill_variants(op, tensor, buf):
    dst = tensor(op.dst)
    declared = op.attrs.get("output_dtype", dst.dtype)
    _need(declared == dst.dtype, f"output_dtype {declared} differs from the destination type {dst.dtype}", op)
    pattern = element_bits(op, op.attrs.get("value_code"), dst.dtype)
    return [[[affine_region(buf(dst.name), 0, (1,), pattern, 0, (0,), (dst.size,), dst.elem, dst.elem)]]]


def _concat_variants(op, tensor, buf):
    dst = tensor(op.dst)
    keys = sorted((k for k in op.operands if k != "dst"), key=lambda k: int(k[3:]))
    srcs = [tensor(op.operands[k]) for k in keys]
    r, axis = len(dst.shape), op.attrs.get("axis")
    _need(isinstance(axis, int) and r > 0 and -r <= axis < r, "concat needs an axis inside its rank", op)
    axis %= r
    for s in srcs:
        _need(len(s.shape) == r and all(a == b for d, (a, b) in enumerate(zip(s.shape, dst.shape)) if d != axis),
              "concat sources disagree off the axis", op)
    _need(sum(s.shape[axis] for s in srcs) == dst.shape[axis], "concat extents do not add up", op)
    scales = op.attrs.get("scales") or [None] * len(srcs)
    _need(len(scales) == len(srcs), "concat needs one scale per source", op)
    ds, at, regions = row_major(dst.shape), 0, []
    for s, q in zip(srcs, scales):
        regions.append(affine_region(buf(dst.name), at * ds[axis], ds, buf(s.name), 0, row_major(s.shape), s.shape,
                                     s.elem, dst.elem, _mode(op, s.dtype, dst.dtype, q)))
        at += s.shape[axis]
    return [[regions]]


def complement_regions(D, S, shape, offsets, sizes, strides, elem, delem=None, mode="raw"):
    """Copy S -> D (same shape) everywhere except the strided slice: disjoint regions, dim by dim."""
    st, delem = row_major(shape), delem or elem
    base, dims, out = 0, [], []
    for d, (o, n, s, ext) in enumerate(zip(offsets, sizes, strides, shape)):
        rest = [(shape[e], st[e]) for e in range(d + 1, len(shape))]
        end = o + (n - 1) * s + 1
        holes = [(0, [(o, st[d])]), (end, [(ext - end, st[d])])]
        if s > 1 and n > 1:
            holes.append((o + 1, [(n - 1, s * st[d]), (s - 1, st[d])]))
        for at, own in holes:
            box = dims + own + rest
            if all(c > 0 for c, _ in box):
                off = base + at * st[d]
                out.append(affine_region(D, off, [x for _, x in box], S, off, [x for _, x in box], [c for c, _ in box],
                                         elem, delem, mode))
        dims, base = dims + [(n, s * st[d])], base + o * st[d]
    return out


def _insert_variants(op, tensor, buf):
    dest, src, dst = (tensor(op.operands[k]) for k in ("dest", "src", "dst"))
    r = len(dest.shape)
    _need(dest.shape == dst.shape and len(src.shape) == r, "insert_slice needs equal ranks and the destination's shape", op)
    off, st = _ints(op, "offsets", r, 0), _ints(op, "strides", r, 1)
    _need(all(o + (n - 1) * s < d for o, n, s, d in zip(off, src.shape, st, dest.shape)), "insert_slice leaves its destination", op)
    D, ds = buf(dst.name), row_major(dst.shape)
    into = affine_region(D, _dot(off, ds), [a * b for a, b in zip(st, ds)], buf(src.name), 0, row_major(src.shape),
                         src.shape, src.elem, dst.elem, _mode(op, src.dtype, dst.dtype))
    mode, B = _mode(op, dest.dtype, dst.dtype), buf(dest.name)
    around = complement_regions(D, B, dst.shape, off, src.shape, st, dest.elem, dst.elem, mode) + [into]
    return [[around], [[affine_region(D, 0, ds, B, 0, ds, dst.shape, dest.elem, dst.elem, mode)], [into]]]


def _movement_variants(op, tensor, buf):
    src, dst = tensor(op.operands["src"]), tensor(op.dst)
    return [movement_stages(op, buf(src.name), src, buf(dst.name), dst)]


# The first alternative writes every destination byte once (padding stages copy finished bytes of the destination).
_VARIANTS = {"movement": _movement_variants, "fill": _fill_variants, "concat": _concat_variants, "insert_slice": _insert_variants}


# ---- chains -----------------------------------------------------------------------------------------------------------
def _stage_cost(stages):
    return sum(copy_commands(r) + len(r) for r in stages) + _FENCE_COST * len(stages)


def _cost(variants):
    return min(map(_stage_cost, variants))


def _flat(variants, dst, elem):
    """Disjoint writes of the first alternative with reads of the destination itself resolved, else None."""
    if not variants:
        return None
    done = []
    for stage in variants[0]:
        add = []
        for r in stage:
            got = compose(r, done, elem) if r.src == dst else [r]
            if got is None:
                return None
            add += got
        done += add
        if len(done) > MAX_REGIONS:
            return None
    return done


def _through(variants, buf, writes, elem):
    """The alternatives with every read of `buf` replaced by reads of its sources; [] when none can be."""
    out = []
    for stages in variants:
        new = []
        for stage in stages:
            regions = []
            for r in stage:
                got = compose(r, writes, elem) if r.src == buf else [r]
                if got is None or len(regions) + len(got) > MAX_REGIONS:
                    break
                regions += got
            else:
                new.append(regions)
                continue
            break
        else:
            out.append(new)
    return out


def _measure(plans):
    """(device commands incl. configurations and fences, host integer operations, emitted lines) of these plans."""
    k = Kernel()
    for variants in plans:
        for regions in min(variants, key=_stage_cost):
            emit_copy(k, regions)
            k.fence()
    e = _Emitter(k, UNROLL_LIMIT)
    e.nodes(k.body)
    return k.dynamic_count() + (_FENCE_COST - 1) * sum(len(min(v, key=_stage_cost)) for v in plans), e.host_int_ops, len(e.lines)


def _fuse(cx):
    """{op index: alternatives over planning buffers}; marks the ops whose result is never written in cx.skip."""
    p = cx.p

    def root(n):
        while n in p.storage:
            n = p.storage[n]
        return n

    planning = {}

    def buf(n):
        n = root(n)
        return planning.setdefault(n, Buf(n, "plan", p.tensors[n].nbytes))

    ours, writer, readers, fixed = {}, {}, {}, {root(n) for n in p.outputs}
    for i, o in enumerate(p.ops):
        if i in cx.skip:
            fixed |= {root(n) for n in o.operands.values()}
            continue
        reads = {root(n) for k, n in o.operands.items() if k != "dst"}
        move = o.kind in _VARIANTS and "dst" in o.operands
        if move and o.kind == "movement" and reads == {root(o.dst)}:
            continue  # a view of bytes already in place
        if move:
            ours[i] = _VARIANTS[o.kind](o, cx.tensor, buf)
        else:
            fixed |= reads | {root(n) for n in o.attrs.values() if isinstance(n, str) and n in p.tensors}
            if "dst" in o.operands:
                fixed.add(root(o.dst))
            continue
        w = root(o.dst)
        if w in writer:
            fixed.add(w)
        writer[w] = i
        for n in reads:
            readers.setdefault(n, []).append(i)
    if p.tasks is not None or not any(w in readers for w in writer):
        return ours

    def attempt(eager):
        plans, gone = dict(ours), set()
        for w, i in sorted(writer.items(), key=lambda t: t[1]):
            users = [u for u in readers.get(w, ()) if u > i]
            t = p.tensors[w]
            if not users or len(users) != len(readers[w]) or t.data is not None:
                continue
            drop = w not in fixed and t.role == "intermediate"
            if w in fixed and w not in p.outputs and any(j != i and root(o.operands.get("dst", "")) == w for j, o in enumerate(p.ops)
                                                         if o.kind not in _VARIANTS):
                continue  # not the only writer
            writes = _flat(plans[i], buf(w), t.elem)
            if writes is None:
                continue
            new = {u: _through(plans[u], buf(w), writes, t.elem) for u in users}
            if drop and all(new.values()):
                if eager or sum(_cost(new[u]) for u in users) <= sum(_cost(plans[u]) for u in users) + _cost(plans[i]):
                    plans.update(new)
                    del plans[i]
                    gone.add(i)
                continue
            for u in users:  # the write stays; a reader may still go to the source when that is cheaper
                if new[u] and _cost(new[u]) < _cost(plans[u]):
                    plans[u] = new[u]
        return plans, gone

    best, gone, score = ours, set(), None
    for eager in (False, True):
        plans, skipped = attempt(eager)
        if plans == ours or plans == best:
            continue
        score = score or _measure(ours.values())
        m = _measure(plans.values())
        # Fewer commands may cost some address work, but never enough to matter for the host budget.
        # Emitted code stays comparable to the separate copies.
        if (sum(m[:2]) < sum(score[:2]) and m[1] <= max(score[1], sum(p.tensors[n].size for n in p.outputs) // 4)
                and m[2] <= max(2 * score[2], 600)):
            best, gone, score = plans, skipped, m
    cx.skip |= gone
    for i in gone:                        # nothing may allocate or address these any more
        n = root(p.ops[i].dst)
        b = cx.bufs.get(n)
        if b is not None and cx.k.temps and cx.k.temps[-1] is b:
            cx.k.temps.pop()
        cx.bufs[n] = Buf(n, "fused", p.tensors[n].nbytes)
    return best


@lowers("movement", "fill", "concat", "insert_slice")
def lower_movement(cx, op):
    plans = getattr(cx, "movement_plans", None)
    if plans is None:
        plans = cx.movement_plans = _fuse(cx)
        if cx.index in cx.skip:
            return
    real = lambda b: cx.buf(b.name) if isinstance(b, Buf) and b.kind == "plan" else b
    stages = min(plans[cx.index], key=_stage_cost)
    emit_stages(cx, [[replace(r, dst=real(r.dst), src=real(r.src)) for r in stage] for stage in stages])
