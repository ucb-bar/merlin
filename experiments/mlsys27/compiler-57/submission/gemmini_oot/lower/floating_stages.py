"""Stages which place an integer program between floating storage: words -> entry codes, exact int32 sums (or
codes) -> result codes through one proven readout, result codes -> words.  Tensors between the stages are private
row-major int8 scratch, padded to whole tiles.
"""
from __future__ import annotations

from ..copyplan import Region, emit_copy
from ..float_model import ENTRY_SHIFT, FMT
from ..program import Decline
from ..registry import lowers
from .floating import Geometry, Span, _codes, _pieces, _Words


def _padded(cx, name):
    """Scratch bytes of a code tensor; tiles store whole rows, so the allocation is rounded up."""
    n = cx.tensor(name).size
    if name in cx.p.storage or cx.tensor(name).role != "scratch":
        raise Decline("a code tensor must be private scratch", "linalg.generic")
    if name not in cx.bufs:
        cx.bufs[name] = cx.k.temp(-(-n // 4096) * 4096 + 64 if n > 256 else 256 + 64, "fl_codes")
    return cx.bufs[name]


@lowers("float_codes")
def _float_codes(cx, op):
    """dst (int8 scratch) = map(entry code of src); attrs: codes, a CodeMap or PieceMap."""
    k, src, fmt, n = cx.k, cx.buf(op.operands["src"]), FMT[cx.tensor(op.operands["src"]).dtype], cx.tensor(op.dst).size
    dense = _padded(cx, op.dst)
    if fmt.bits == 16:                        # one element in the high half of each zeroed 32-bit word
        wide = k.temp(4 * n, "fl_wide")
        emit_copy(cx, [Region(wide, 0, None, 0, ((4 * n, 1, 0),), 1)])
        k.fence()
        emit_copy(cx, [Region(wide, 2, src, 0, ((n, 4, 2),), 2)])
        k.fence()
        src = wide
    g = Geometry(k, n, False, writes=False)

    def body(t, start, count):
        t.ext["p"] = Span(dense.at(start))
        g.entry(t, src, fmt, start, count, 0)
        _codes(t, op.attrs["codes"])
    g.run(body)


@lowers("float_narrow")
def _float_narrow(cx, op):
    """dst (int8 scratch) = after(sat(rne((gain * src + bias) * scale))); src holds int32 or int8, row major."""
    a, s, k = op.attrs, cx.tensor(op.operands["src"]), cx.k
    src, out = cx.buf(op.operands["src"]), _padded(cx, op.dst)
    wide, gain = s.dtype == "i32", a["gain"]
    if not wide and gain > 64 or gain > 16 and gain % 16:
        raise Decline(f"a byte operand with readout gain {gain}", "linalg.generic")
    g = Geometry(k, s.size, False, writes=False)
    held = src
    if not wide and src.nbytes < out.nbytes:              # whole rows are loaded: give the bytes a padded home
        held = k.temp(out.nbytes, "fl_held")
        emit_copy(cx, [Region(held, 0, src, 0, ((s.size, 1, 1),), 1)])
        k.fence()

    def body(t, start, count):
        t.ext["p"] = Span(out.at(start))
        if wide:
            fine = a["gain"] // 16 if a["gain"] > 16 else 1
            words = _Words(t, t.C, count)
            for i in range(a["gain"] // fine):
                t.claim(0)
                words.load(t.base(0), src.at(start * 4), i == 0)
            if fine > 1:                      # 16 * src, then that sum again
                whole = _Words(t, t.C, t.lanes)
                again = t.tmp("again", 4 * t.lanes)
                whole.store(t.base(0), again.at())
                for i in range(fine):
                    t.fence()
                    whole.load(t.base(0), again.at(), i == 0)
                t.loaded.add(0)
            if a["bias"]:
                t.lit(0, a["bias"])
        else:
            t.ext["held"] = Span(held.at(start))
            t.sums((0, [a["bias"]] + ["held"] * a["gain"]))
        after = a["after"]
        t.store(0, "p" if after is None else "r", a["scale"])
        if after is not None:
            _pieces(t, after, "r")
    g.run(body)


@lowers("float_words")
def _float_words(cx, op):
    """dst (floating storage) = dequantized int8 codes src, scale 2**-shift."""
    k, fmt, n = cx.k, FMT[cx.tensor(op.dst).dtype], cx.tensor(op.dst).size
    dense, dst, half = _padded(cx, op.operands["src"]), cx.buf(op.dst), fmt.bits == 16
    out = k.temp(4 * n, "fl_wide") if half else dst
    g = Geometry(k, n, False, offs=[(0, 1)] if half else None)       # 16-bit results: the low half of a word

    def body(t, start, count):
        t.ext["p"] = Span(dense.at(start))
        g.finish(t, out, fmt, op.attrs.get("shift", ENTRY_SHIFT), start, count)
    g.run(body)
    if half:
        k.fence()
        emit_copy(cx, [Region(dst, 0, out, 0, ((n, 2, 4),), 2)])
