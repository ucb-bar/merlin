"""NHWC convolution: taps are gathered into the scratchpad by strided loads and accumulated per output point."""
from __future__ import annotations

from ..devir import DIM
from ..mesh_engine import Engine, Job, Tap
from ..program import Decline, prod
from ..readout import parse_epilogue
from ..registry import lowers
from .contraction import bias_seed, check_result, need_i8, resolve


def _interval(n, extent, step, first, last):
    """Outputs o with first <= ... : all of o*step+first .. o*step+last inside [0, extent)."""
    lo = max(0, -(first // step)) if first < 0 else 0
    hi = min(n, (extent - 1 - last) // step + 1) if last < extent else 0
    return (lo, hi) if lo < hi else (0, 0)


def conv_job(a, B, H, W, Ci, kernel, stride, pad, dilation, seed, exits):
    """The convolution of [B,H,W,Ci] at `a` as an engine job; K is ordered (kh, kw, ci)."""
    (kh, kw), (sh, sw), (pt, pl, pb, pr), (dh, dw) = kernel, stride, pad, dilation
    Ho, Wo = (H + pt + pb - dh * (kh - 1) - 1) // sh + 1, (W + pl + pr - dw * (kw - 1) - 1) // sw + 1
    # Neighbouring taps are neighbouring bytes when kw is dense: contract them as one run of lanes. Points for
    # which only some of the taps are in bounds then need passes of their own, one point wide. Count both schemes.
    fused = kw > 1 and dw == 1
    if fused:
        partial = [min(kw, W + pl - o * sw) - max(0, pl - o * sw) for o in range(Wo)]
        edges = sum(-(-x * Ci // DIM) for x in partial if 0 < x < kw)
        tiles = -(-Wo // DIM)
        fused = (1.4 if edges else 1.15) * (tiles * -(-kw * Ci // DIM) + edges) < tiles * kw * -(-Ci // DIM)
    taps = []
    for y in range(kh):
        h = _interval(Ho, H, sh, y * dh - pt, y * dh - pt)
        at = lambda x: (y * dh - pt) * W * Ci + (x * dw - pl) * Ci
        row = []
        if fused:
            w = _interval(Wo, W, sw, -pl, kw - 1 - pl)
            row.append(Tap(y * kw * Ci, kw * Ci, at(0), h, w))
            for o in range(Wo):
                if w[0] <= o < w[1]:
                    continue
                x0, x1 = max(0, pl - o * sw), min(kw, W + pl - o * sw)
                if x0 < x1:
                    row.append(Tap((y * kw + x0) * Ci, (x1 - x0) * Ci, at(x0), h, (o, o + 1)))
        else:
            row = [Tap((y * kw + x) * Ci, Ci, at(x), h, _interval(Wo, W, sw, x * dw - pl, x * dw - pl)) for x in range(kw)]
        taps.append(row)
    pool = exits[0].pool
    row, px, batch, a_batch = sh * W * Ci, sw * Ci, B, H * W * Ci
    # One scheme for every kernel: the accumulator starts from the bias or from zero and each tap accumulates.
    job = Job(a, taps, Ho, Wo, row, px, seed, exits, batch, a_batch, zeroed=True)
    if job.regular and not pool and Ho > 1 and row == Wo * px:      # rows are contiguous: one long raster row
        if batch > 1 and a_batch == Ho * row:
            Ho, batch, a_batch = Ho * batch, 1, 0
        flat = [[Tap(t.k0, t.lanes, t.off, (0, 1), (0, Ho * Wo)) for t in r] for r in taps]
        job = Job(a, flat, 1, Ho * Wo, Ho * row, px, seed, exits, batch, a_batch, zeroed=True)
    return job


@lowers("conv2d")
def _conv2d(cx, op):
    at, ifm, wname = op.attrs, op.operands["ifm"], resolve(cx, op.operands["weight"])
    need_i8(cx, ifm, wname)
    if at.get("layout", "nhwc") != "nhwc":
        raise Decline(f"layout {at.get('layout')!r} is not nhwc", "conv2d")
    if len(cx.tensor(ifm).shape) != 4 or len(at.get("kernel", ())) != 4:
        raise Decline("conv2d needs a rank-4 activation and a [kh, kw, ci, co] kernel", "conv2d")
    B, H, W, C = cx.tensor(ifm).shape
    kh, kw, ci, co = (int(x) for x in at["kernel"])
    sh, sw = (int(x) for x in at.get("stride", (1, 1)))
    dh, dw = (int(x) for x in at.get("dilation", (1, 1)))
    pad = tuple(int(x) for x in at.get("padding", (0, 0, 0, 0)))
    if ci != C:
        raise Decline("grouped convolution is not defined by this operation", "conv2d")
    if min(kh, kw, sh, sw, dh, dw) < 1 or len(pad) != 4 or min(pad) < 0:
        raise Decline("bad convolution geometry", "conv2d")
    if cx.tensor(wname).shape not in ((kh * kw * ci, co), (kh, kw, ci, co)):
        raise Decline(f"weight shape {cx.tensor(wname).shape} is not [kh*kw*ci, co]", "conv2d")
    eh, ew = dh * (kh - 1) + 1, dw * (kw - 1) + 1
    if H + pad[0] + pad[2] < eh or W + pad[1] + pad[3] < ew:
        raise Decline("kernel larger than the padded activation", "conv2d")
    Ho, Wo = (H + pad[0] + pad[2] - eh) // sh + 1, (W + pad[1] + pad[3] - ew) // sw + 1
    points = B * Ho * Wo
    r = parse_epilogue(at, points, co)
    if r.pool and r.pool.dims != (Ho, Wo):
        raise Decline("pool_in_dims disagree with the convolution's own output extent", "maxpool")
    check_result(cx, op.dst, r, points, co)
    seed = bias_seed(cx, op.operands.get("bias", at.get("bias")), points, co) if r.bias else None
    out = r.exit(cx.buf(op.dst).at(0), co * (4 if r.dtype == "i32" else 1))
    job = conv_job(cx.buf(ifm).at(0), B, H, W, C, (kh, kw), (sh, sw), pad, (dh, dw), seed, [out])
    Engine(cx, cx.buf(wname).at(0), co, kh * kw * ci, co, [job]).run()
