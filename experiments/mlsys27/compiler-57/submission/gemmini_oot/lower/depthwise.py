"""Depthwise and grouped convolution on the weight-stationary mesh.

Depthwise, per channel and kernel row t, over a tile of J <= 16 output columns:

    Y[oh, j] += X[sh*oh + dh*t - pt, x0 + k] @ T_t[k, j],     T_t[k, j] = w[t, tau] where k = sw*j + dw*tau

T_t does not depend on the tile, so it is built once per channel, on the mesh: for one k, sixteen kernel rows
(any channels) times a literal selection matrix S_k[tau, j] give sixteen rows T_t[k, :].  They pass through module
scratch, which regroups them by k.  Padding never reaches memory: out-of-bounds rows are left out of a pass,
out-of-bounds columns are left out of k.

The same scheme serves small groups: an output channel then has Ci * kh kernel rows, Ci of them per image row
position, and several output channels read the same Ci image planes.  Larger groups run the ordinary convolution
engine once per group over [G, N, H, W, Ci] operands.
"""
from __future__ import annotations

import struct

import numpy as np

from ..devir import DIM, GARBAGE, ScalarWord, acc, aff, scale_bits, sp, tiles
from ..mesh_engine import Engine
from ..program import Decline
from ..readout import Exit, Seed, parse_epilogue
from ..registry import lowers
from .contraction import bias_seed, check_result, need_i8, resolve
from .conv import conv_job

IMAGE, SELECT, KERNEL, END = 0, 4096, 8192, 16384   # scratchpad regions


def geometry(op, H, W):
    at = op.attrs
    kh, kw = (int(x) for x in list(at["kernel"])[:2])
    sh, sw = (int(x) for x in at.get("stride", (1, 1)))
    dh, dw = (int(x) for x in at.get("dilation", (1, 1)))
    pad = tuple(int(x) for x in at.get("padding", (0, 0, 0, 0)))
    if min(kh, kw, sh, sw, dh, dw) < 1 or len(pad) != 4 or min(pad) < 0:
        raise Decline("bad convolution geometry", op.kind)
    eh, ew = H + pad[0] + pad[2] - dh * (kh - 1) - 1, W + pad[1] + pad[3] - dw * (kw - 1) - 1
    if min(eh, ew) < 0:
        raise Decline("kernel larger than the padded activation", op.kind)
    return (kh, kw), (sh, sw), pad, (dh, dw), eh // sh + 1, ew // sw + 1


def _bias(cx, op, r, n):
    """(address, whole): one i32 per output channel, or an i32 seed with the result's own layout."""
    if not r.bias:
        return None, False
    name = op.operands.get("bias", op.attrs.get("bias"))
    t = cx.tensor(name)
    if t.dtype != "i32" or t.shape not in ((n,), cx.tensor(op.dst).shape):
        raise Decline(f"bias {t.shape} {t.dtype} is not one i32 per output channel", "bias_add")
    return cx.buf(name).at(0), t.shape != (n,)


def _live(cx, op):
    """(scalar multiplier, per-channel multipliers) addresses when they are run-time f32 tensors."""
    name = op.operands.get("gain")
    if name is None:
        return None, None
    at = cx.buf(name).at(0)
    return (None, at) if op.attrs["gain_by_channel"] else (at, None)


def _runs(items):
    """[(signature, position)] -> [(signature, first position, distance, count)]"""
    out = []
    for sig, pos in items:
        if out and out[-1][0] == sig and (out[-1][3] == 1 or pos - out[-1][1] == out[-1][2] * out[-1][3]):
            s, p0, step, c = out[-1]
            out[-1] = (s, p0, pos - p0 if c == 1 else step, c + 1)
        else:
            out.append((sig, pos, 0, 1))
    return out


@lowers("depthwise_conv2d")
def _depthwise(cx, op):
    src, wt, dst = op.operands["src"], op.operands["weight"], op.dst
    need_i8(cx, src, wt)
    if len(cx.tensor(src).shape) != 4:
        raise Decline("depthwise convolution needs an NCHW activation", op.kind)
    N, planes, H, W = cx.tensor(src).shape
    (kh, kw), (sh, sw), (pt, pl, _, _), (dh, dw), Ho, Wo = geometry(op, H, W)
    ws = cx.tensor(wt).shape                            # [C, 1, kh, kw]; internally also [G*Co, Ci, kh, kw]
    if len(ws) != 4 or ws[2:] != (kh, kw) or planes % ws[1] or ws[0] % (planes // ws[1]):
        raise Decline(f"weight shape {ws} does not match {planes} channels and the kernel", op.kind)
    C, Ci = ws[:2]
    G = planes // Ci
    Co, KR = C // G, Ci * kh                            # outputs per group, kernel rows per output channel
    r = parse_epilogue(op.attrs, N * Ho * Wo, C)
    out = cx.tensor(dst)
    if out.shape != (N, C, Ho, Wo) or out.dtype != r.dtype or r.pool:
        raise Decline(f"result {out.shape} {out.dtype} is not the convolution's {(N, C, Ho, Wo)} {r.dtype}", op.kind)
    J = min(DIM, Wo)
    span = sw * (J - 1) + dw * (kw - 1) + 1             # source columns one tile reads
    segs, batch = -(-span // DIM), min(G, (END - KERNEL) // (Co * KR * span), max(1, 64 // Co))
    if span * kw > KERNEL - SELECT or segs * DIM > SELECT or batch < 1:
        raise Decline("depthwise kernel or stride too large for the scratchpad", op.kind)
    slots = min(kh, SELECT // (segs * DIM))
    k, X, WT, Y = cx.k, cx.buf(src), cx.buf(wt), cx.buf(dst)
    e = 4 if r.dtype == "i32" else 1
    bias, whole = _bias(cx, op, r, C)

    # Literal selections S_k, kw rows each.
    rows = np.zeros((span * kw, DIM), np.int8)
    for tau in range(kw):
        for j in range(J):
            rows[(sw * j + dw * tau) * kw + tau, j] = 1
    k.config_ld(DIM, id=1)
    sel = k.const(rows.tobytes(), "select")
    for r0, c, n in tiles(len(rows), DIM):
        with k.loop(c) as i:
            at = aff(i) * DIM + r0
            k.mvin(sel.at(at * DIM), sp(at + SELECT), DIM, n, id=1)

    seed = 0
    if bias is not None and not whole:                  # one i32 per channel -> one row of J lanes per channel
        lanes = k.temp(C * DIM * 4, "bias_rows")
        k.config_ld(4, id=2)
        k.config_st(4 * DIM)
        for c0, c, n in tiles(C, DIM):
            with k.loop(c) as i:
                at = aff(i) * DIM + c0
                k.mvin(bias + at * 4, acc(0), 1, n, id=2)
                with k.loop(J) as j:
                    k.mvout(lanes.at(at * (DIM * 4) + aff(j) * 4), acc(0, full=True), 1, n)
        k.fence()

    # Tiles with equal in-bounds sets become loops.
    def h_tile(oh, n):
        ranges = []
        for t in range(kh):
            ok = [i for i in range(n) if 0 <= sh * (oh + i) + dh * t - pt < H]
            ranges.append((ok[0], ok[-1] + 1) if ok else None)
        return n, tuple(ranges)

    def w_tile(ow, n):
        x0 = sw * ow - pl
        return n, max(0, -x0), min(sw * (n - 1) + dw * (kw - 1) + 1, W - x0)
    h_runs = _runs([(h_tile(o, min(DIM, Ho - o)), o) for o in range(0, Ho, DIM)])
    w_runs = _runs([(w_tile(o, min(J, Wo - o)), o) for o in range(0, Wo, J)])
    scratch = k.temp(span * batch * Co * KR * DIM, "kernel_rows")

    def tile(x, y, first, h, w, seed):
        (hn, ranges), (wn, lo, hi) = h, w
        k.mvin(seed, acc(0), wn, hn, id=2)
        with k.loop(Ci) as ci:
            for t, rg in enumerate(ranges):
                if rg is None or lo >= hi:
                    continue
                base, n = IMAGE + t % slots * segs * DIM, rg[1] - rg[0]
                a = x + aff(ci) * (H * W) + (sh * rg[0] + dh * t - pt) * W + lo - pl
                rows = first + aff(ci) * (kh * span) + t * span
                for c in range(lo, hi, 4 * DIM):
                    k.mvin(a + (c - lo), sp(base + (c - lo)), min(4 * DIM, hi - c), n)
                for c in range(lo, hi, DIM):
                    kn = min(DIM, hi - c)
                    k.preload(rows + c, acc(rg[0], accumulate=True), wn, kn, wn, n)
                    k.compute(sp(base + (c - lo)), kn, n, GARBAGE, wn, n)
        k.mvout(y, acc(0, full=e == 4), wn, hn)

    scale, gains = _live(cx, op)
    scale = r.scale if scale is None else scale
    if gains is None and r.gains is not None:
        gains = k.const(struct.pack(f"<{C}I", *map(scale_bits, r.gains)), "gains").at(0)
    for g0, count, bn in tiles(G, batch):
        with k.loop(count) as b:
            group, ct = aff(b) * batch + g0, bn * Co * KR
            if G > batch:
                k.fence()                               # the scratch of the previous batch is rewritten
            # Kernel matrices: rows (channel, t) for one k at a time ...
            k.config_ld(kw)
            k.config_st(DIM)
            for r0, rc, rn in tiles(ct, DIM):
                with k.loop(rc) as i:
                    at = aff(i) * DIM + r0
                    for c in range(0, kw, 4 * DIM):
                        k.mvin(WT.at(group * (Co * KR * kw) + at * kw + c), sp(IMAGE + c), min(4 * DIM, kw - c), rn)
                    with k.loop(span) as s:
                        row = aff(s) * DIM if span <= 64 else aff(0)
                        for c in range(0, kw, DIM):
                            kn = min(DIM, kw - c)
                            k.preload(sp(aff(s) * kw + SELECT + c), acc(row, accumulate=c > 0), J, kn, J, rn)
                            k.compute(sp(IMAGE + c), kn, rn, GARBAGE, J, rn)
                        k.mvout(scratch.at((aff(s) * ct + at) * DIM), acc(row), J, rn)
            k.fence()
            # ... reloaded as rows k for one (channel, t) at a time, four of them side by side.
            k.config_ld(ct * DIM, block_stride=span, id=1)
            for r0, rc, rn in tiles(ct, 4):
                with k.loop(rc) as i:
                    at = aff(i) * 4 + r0
                    for s0 in range(0, span, DIM):
                        k.mvin(scratch.at((at + s0 * ct) * DIM), sp(at * span + s0 + KERNEL), (rn - 1) * DIM + J,
                               min(DIM, span - s0), id=1)
            k.config_ld(sh * W)
            k.config_ld(Wo * 4 if whole else 0, id=2)
            if gains is None:
                k.config_st(Wo * e, act=int(r.relu), scale=scale)
            with k.loop(bn) as i, k.loop(Co) as f:
                g, m = group + aff(i), aff(i) * Co + aff(f)
                c = group * Co + m
                if gains is not None:
                    k.config_st(Wo * e, act=int(r.relu), scale=gains + c * 4)
                if bias is not None and not whole:
                    seed = lanes.at(c * (DIM * 4))
                first = sp(m * (KR * span) + KERNEL)
                with k.loop(N) as n:
                    for h, oh0, dho, hc in h_runs:
                        for w, ow0, dwo, wc in w_runs:
                            with k.loop(hc) as p, k.loop(wc) as q:
                                oh, ow = aff(p) * dho + oh0, aff(q) * dwo + ow0
                                to = (aff(n) * C + c) * (Ho * Wo) + oh * Wo + ow
                                tile(X.at((aff(n) * planes + g * Ci) * (H * W) + oh * (sh * W) + ow * sw),
                                     Y.at(to * e), first, h, w, bias + to * 4 if whole else seed)


def direct_cost(kernel, stride, dilation, Ci, Co, Ho, Wo):
    """(commands per output of the scheme above or None when it does not fit, estimate for the engine)."""
    (kh, kw), J = kernel, min(DIM, Wo)
    span = stride[1] * (J - 1) + dilation[1] * (kw - 1) + 1
    segs = -(-span // DIM)
    fits = Co * Ci * kh * span <= END - KERNEL and span * kw <= KERNEL - SELECT and segs * DIM <= SELECT
    runs, cols = -(-kw * Ci // DIM), -(-Co // DIM)
    return ((Ci * kh * (1 + 2 * segs) + 2) / (min(DIM, Ho) * J) if fits else None,
            (kh * runs * (1 + 2 * cols) + cols) / (DIM * Co))


@lowers("grouped_conv2d")
def _grouped(cx, op):
    """Internal form: ifm [G, N, H, W, Ci], weight [G, kh*kw*Ci, Co] -> [G, N*Ho*Wo, Co]."""
    ifm, wt, dst = op.operands["ifm"], op.operands["weight"], op.dst
    need_i8(cx, ifm, wt)
    G, N, H, W, Ci = cx.tensor(ifm).shape
    kernel, stride, pad, dilation, Ho, Wo = geometry(op, H, W)
    _, K, Co = cx.tensor(wt).shape
    P = N * Ho * Wo
    r = parse_epilogue(op.attrs, P, G * Co)
    if K != kernel[0] * kernel[1] * Ci or cx.tensor(dst).shape != (G, P, Co) or cx.tensor(dst).dtype != r.dtype or r.pool:
        raise Decline("grouped convolution shapes disagree", op.kind)
    (bias, whole), e = _bias(cx, op, r, G * Co), 4 if r.dtype == "i32" else 1

    live, table = _live(cx, op)

    def group(g, gains):
        cx.k.fence()
        scale = r.scale if live is None else live
        if gains is not None and len(set(gains)) == 1:
            scale, gains = gains[0], None
        g = aff(g)
        if table is not None:
            gains = table + g * (Co * 4)
        seed = None if bias is None else Seed(bias + g * (P * Co * 4), Co * 4) if whole else Seed(bias + g * (Co * 4), 0)
        out = Exit(cx.buf(dst).at(g * (P * Co * e)), Co * e, r.dtype, scale, gains, r.relu)
        job = conv_job(cx.buf(ifm).at(g * (N * H * W * Ci)), N, H, W, Ci, kernel, stride, pad, dilation, seed, [out])
        Engine(cx, cx.buf(wt).at(g * (K * Co)), Co, K, Co, [job]).run()
    if r.gains is None:
        with cx.k.loop(G) as g:
            group(g, None)
        return
    if G > 64:
        raise Decline("too many groups with their own channel multipliers", op.kind)
    for g in range(G):
        group(g, tuple(r.gains[g * Co:(g + 1) * Co]))


@lowers("conv2d_shared")
def _shared(cx, op):
    """One exit of a convolution with several: a CONV2D whose accumulator also serves every later exit with the
    same operands, geometry and bias.  An exit may take its multiplier from a run-time f32 tensor."""
    def key(o):
        return (o.operands["ifm"], resolve(cx, o.operands["weight"]), o.operands.get("bias"),
                *(tuple(o.attrs[a]) for a in ("kernel", "stride", "padding", "dilation")))
    ifm, wt, bias = key(op)[:3]
    need_i8(cx, ifm, wt)
    N, H, W, C = cx.tensor(ifm).shape
    kernel, stride, pad, dilation, Ho, Wo = geometry(op, H, W)
    ci, co = op.attrs["kernel"][2:]
    K, P = kernel[0] * kernel[1] * ci, N * Ho * Wo
    if ci != C or cx.tensor(wt).shape != (K, co):
        raise Decline("shared convolution shapes disagree", op.kind)
    exits = []
    for i in range(cx.index, len(cx.p.ops)):
        o = cx.p.ops[i]
        if o.kind != op.kind or i in cx.skip or key(o) != key(op):
            continue
        r = parse_epilogue(o.attrs, P, co)
        check_result(cx, o.dst, r, P, co)
        if r.pool:
            raise Decline("a shared convolution exit is not pooled", op.kind)
        e, (live, table) = 4 if r.dtype == "i32" else 1, _live(cx, o)
        exits.append(Exit(cx.buf(o.dst).at(0), co * e, r.dtype, r.scale if live is None else live,
                          r.gains if table is None else table, r.relu))
        cx.skip.add(i)
    seed = bias_seed(cx, bias, P, co) if bias else None
    job = conv_job(cx.buf(ifm).at(0), N, H, W, C, kernel, stride, pad, dilation, seed, exits)
    Engine(cx, cx.buf(wt).at(0), co, K, co, [job]).run()
