"""Integer contractions of any operand and result width on the int8 mesh, exact modulo the result width.

    Y[b, m, n] = init + sum_k (ext(A[b, m, k]) + a0) * (ext(B[b, k, n]) + b0)      mod 2^R,  R in 8, 16, 32, 64

Every operand is written as  value = kappa + sum_i 256^i d_i  with signed byte planes d_i.  Then
    Y = sum_s 256^s S_s + const,   S_s = sum_(i+j=s) dA_i @ dB_j + corrections of kappa and the zero points,
each S_s one int32 accumulation (exact when R = 64, modulo 2^32 otherwise), and the shifted sums are added.

Planes. A stored byte is an unsigned digit u except in the top place of a sign extension or in the top place of
the result, where the raw signed byte is right.  Below the top, one of two exact rewritings applies:
    words (i32)    d_i = byte i of the word A + 0x80..80 (i places) - kappa: wrapping int32 addition carries for us;
    bytes          d_i = u - 128 = x - 128 - 256 g for the signed byte x, g = rne((2 x - 127) / 256) = -(x < 0).
Corrections. kappa + a0 = sum of 256^t q: q times the column sums of dB_j seeds S_(t+j); likewise row sums of dA_i.
Shifts. An int32 sum moves up s places through an int8 byte permutation of its stored words, so every DMA stays
aligned.  A narrow result is the low bytes of the stored int32: nothing here ever saturates.
R = 64. S_s = kappa + sum 256^i d_i again; bytes of equal place are added in four 16-bit places U_q and the carry
floor(U_q / 65536) is byte 2 of U_q, because |U_q| < 2^23.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .copyplan import Region, emit_copy
from .devir import DIM, GARBAGE, acc, aff, sp, tiles
from .mesh_engine import LANES, Engine, Job, Tap, _each
from .program import Decline, prod, row_major
from .readout import Exit, Seed


# ---- elementwise maps of byte lanes ----------------------------------------------------------------
def lane_map(k, out, count, lanes, terms, const=0, word=None, exit="i8", scale=1.0):
    """For each of `count` elements, `lanes` outputs:  out[lane] = sum(weight * byte) + const (+ int32 word).

    terms: (source Aff, bytes per source element, byte, output lane, integer weight); sources are dense.
    word:  dense int32 source added unscaled (lanes == 1).  exit "i32" stores the raw sum, "i8" rne(sum * scale),
    which the caller has proven to stay inside int8.  Reads and writes different buffers; the caller fences."""
    per = DIM // lanes                                      # elements in one 16-lane output row
    width = 1 if exit == "i8" else 4
    sources = list(dict.fromkeys((s, e) for s, e, *_ in terms))
    strides = sorted({e * per for _, e in sources})
    if len(strides) + (word is not None) > 2:
        raise ValueError("too many source widths for the load states")
    passes, at, base = [], {}, 0
    for src in sources:
        at[src] = base
        for t in range(-(-min(per, count) * src[1] // DIM)):         # only lane tiles some row reaches
            w = np.zeros((DIM, DIM), np.int64)
            for s, e, byte, lane, weight in terms:
                if (s, e) == src:
                    for x in range(per):
                        if (x * e + byte) // DIM == t:
                            w[(x * e + byte) % DIM, x * lanes + lane] += weight
            while w.any():
                piece = np.clip(w, -128, 127)
                passes.append((src, t, piece.astype(np.int8).tobytes()))
                w -= piece
        base += -(-per * src[1] // DIM) * DIM
    weights = {}                                            # tile -> rows some pass preloads
    for src, t, data in passes:
        weights[data] = max(weights.get(data, 0), min(DIM, min(per, count) * src[1] - t * DIM))
    k.config_st(DIM * width, scale=scale)
    k.config_ld(DIM, id=0)
    for i, (data, rows) in enumerate(weights.items()):
        k.mvin(k.const(data, "lanes").at(0), sp(i * DIM), DIM, rows, id=0)
    weights = list(weights)
    work = len(weights) * DIM
    for i, s in enumerate(strides):
        k.config_ld(s, id=i)
    if word is not None:
        k.config_ld(4 * DIM, id=1)
    seeded = bool(const) or word is None and not passes
    if seeded:
        k.config_ld(0, id=2)
        seed = k.const(struct.pack("<i", _signed(const, 32)) * DIM, "bias").at(0)

    def tile(row, rows, n, slot):
        """`rows` output rows of n elements each"""
        a, c = work + slot * base, slot * DIM
        for src in sources:
            bytes_ = n * src[1]
            for x in range(0, bytes_, LANES):
                k.mvin(src[0] + row * (per * src[1]) + x, sp(a + at[src] + x), min(LANES, bytes_ - x), rows,
                       id=strides.index(src[1] * per))
        if seeded:
            k.mvin(seed, acc(c), n * lanes, rows, id=2)
            if word is not None:
                k.fence()               # two loads into the same accumulator rows
        if word is not None:
            k.mvin(word + row * (4 * DIM), acc(c, accumulate=seeded), n * lanes, rows, id=1)
        live = seeded or word is not None
        for src, t, data in passes:
            kn = min(DIM, n * src[1] - t * DIM)
            if kn > 0:
                k.preload(sp(weights.index(data) * DIM), acc(c, accumulate=live), n * lanes, kn, n * lanes, rows)
                k.compute(sp(a + at[src] + t * DIM), kn, rows, GARBAGE, n * lanes, rows)
                live = True
        k.mvout(out + row * (DIM * width), acc(c, full=exit == "i32"), n * lanes, rows)

    full, rest = divmod(count, per)
    runs = [(n, (start,), (DIM,), c) for start, c, n in tiles(full, DIM)] if full else []
    for n, (row,), _, slot in _each(k, runs, 2 if count >= 1 << 13 else 1):
        tile(row, n, per, slot)
    if rest:
        tile(aff(full), 1, rest, aff(0))


def _signed(v: int, bits: int) -> int:
    v = int(v) & ((1 << bits) - 1)
    return v - (1 << bits) if v >> (bits - 1) else v


def _digits(v: int, limit: int) -> list:
    """Balanced signed bytes of v modulo 256^limit."""
    out = []
    while v and len(out) < limit:
        d = _signed(v, 8)
        out.append(d)
        v = (v - d) >> 8
    return out


def _pieces(v: int, bits: int) -> list:
    """[(place, q)] with v = sum(256^place * q) mod 2^bits; one place when two int8 summands reach v."""
    v = _signed(v, bits)
    if -128 <= v <= 127:
        return [(0, v)] if v else []
    if -256 <= v <= 254:
        return [(0, v // 2), (0, v - v // 2)]
    return [(t, d) for t, d in enumerate(_digits(v, bits // 8)) if d]


# ---- operands ----------------------------------------------------------------------------------------
@dataclass
class Operand:
    """ext(x) + offset.  `dims` are the loop dimensions of the stored axes; data holds a literal (signed values of
    the stored type, stored order) and buf anything else."""
    dims: tuple
    bytes: int
    signed: bool = True
    offset: int = 0
    buf: object = None
    data: np.ndarray | None = None


@dataclass
class Planes:
    at: object            # Aff of plane 0, batch 0
    n: int
    plane: int            # bytes between planes
    batch: int            # bytes between batches
    kappa: int


def byte_planes(k, src, count, e, signed, bits):
    """(buffer holding the planes one after another, number of planes, kappa) of `count` dense elements."""
    n = min(e, bits // 8)
    free = n * 8 == bits or signed                          # the raw top byte is already the right digit
    if n == 1 and free and e == 1:
        return None, 1, 0                                   # the stored bytes themselves
    out = k.temp(n * count, "digits")
    ones = lambda i: sum(128 << 8 * t for t in range(i))    # 0x80 in the places below i
    k.fence()
    if e == 4:
        kappa = 0 if n * 8 == bits else ones(n - 1 if signed else n)
        words = {0: src}
        for i in range(n):
            c = (ones(i) - kappa) & 0xFFFFFFFF
            if c not in words:
                words[c] = k.temp(4 * count, "words").at(0)
                lane_map(k, words[c], count, 1, [], _signed(c, 32), src, "i32")
        k.fence()
        for i in range(n):
            lane_map(k, out.at(i * count), count, 1, [(words[(ones(i) - kappa) & 0xFFFFFFFF], 4, i, 0, 1)])
    else:
        flip = [i for i in range(n) if not (free and i == n - 1)]
        kappa = sum(128 << 8 * i for i in flip)
        below = k.temp(len(flip) * count, "sign") if flip else None
        for t, i in enumerate(flip):
            lane_map(k, below.at(t * count), count, 1, [(src, e, i, 0, 2)], -127, scale=2.0 ** -8)
        k.fence()
        for i in range(n):
            terms = [(src, e, i, 0, 1)]
            if i in flip:
                terms.append((below.at(flip.index(i) * count), 1, 0, 0, -256))
            lane_map(k, out.at(i * count), count, 1, terms, -128 if i in flip else 0)
    k.fence()
    return out, n, kappa


def _same(a, b, ext):
    return [d for d in a if ext[d] != 1] == [d for d in b if ext[d] != 1]


def _strides(order, ext, elem=1):
    return dict(zip(order, (s * elem for s in row_major([ext[d] for d in order]))))


def _permute(k, dst, src, order, dims, ext, elem):
    """Dense copy of `src` (axes `dims`) into `dst` (axes `order`)."""
    d, s = _strides(order, ext, elem), _strides(dims, ext, elem)
    k.fence()
    emit_copy(k, [Region(dst, 0, src, 0, tuple((ext[x], d[x], s[x]) for x in dims) or ((1, elem, elem),), elem)])
    k.fence()


def _operand(k, x: Operand, batch, rest, ext, bits, planes_first) -> Planes:
    """Planes in the order [plane, batch, rest] or [batch, plane, rest], both dense."""
    order, b = (*batch, *rest), prod(ext[d] for d in batch)
    count = prod(ext[d] for d in order)
    inner = count // b
    if x.data is not None:
        v = np.asarray(x.data).reshape([ext[d] for d in x.dims])
        v = v.transpose([x.dims.index(d) for d in order]).reshape(b, inner)
        if not x.signed:
            v = v.astype({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[x.bytes])
        with np.errstate(over="ignore"):                    # 8-byte values wrap, and then only R = 64 observes them
            v = (v.astype(np.uint64) + np.uint64(x.offset & (1 << 64) - 1)).astype(np.int64)
        out = []
        while len(out) < bits // 8 and (v.any() or not out):
            low = v.astype(np.int8)
            out.append(low)
            v = (v >> 8) + (low < 0)
        data = np.stack(out, 0 if planes_first else 1)
        n = len(out)
        return Planes(k.const(data.tobytes(), "limbs").at(0), n, count if planes_first else inner,
                      inner if planes_first else n * inner, 0)
    buf, n, kappa = byte_planes(k, x.buf.at(0), count, x.bytes, x.signed, bits)
    buf = buf or x.buf
    if not (_same(x.dims, order, ext) and (planes_first or b == 1 or n == 1)):
        src, own = buf, _strides(x.dims, ext)
        buf = k.temp(n * count, "planes")
        to = _strides(order, ext)
        if not planes_first:
            to = {d: s * n if d in batch else s for d, s in to.items()}
        k.fence()
        emit_copy(k, [Region(buf, i * (count if planes_first else inner), src, i * count,
                             tuple((ext[d], to[d], own[d]) for d in x.dims), 1) for i in range(n)])
        k.fence()
    return Planes(buf.at(0), n, count if planes_first else inner, inner if planes_first else n * inner, kappa)


# ---- the contraction ---------------------------------------------------------------------------------
def emit_wide(cx, a: Operand, b: Operand, ext, dims, out_dims, bits, dst, init=0, init_dims=()):
    """dims: (batch, m, n, k) tuples of loop dimensions; init: an integer, or the buffer of a tensor of the result
    type with axes `init_dims`.  dst: buffer of the result with axes `out_dims`."""
    k = cx.k
    batch, dm, dn, dk = dims
    B, M, N, K = (prod(ext[d] for d in g) for g in dims)
    order, total, places = (*batch, *dm, *dn), B * M * N, bits // 8
    pa = _operand(k, a, batch, (*dm, *dk), ext, bits, True)
    pb = _operand(k, b, batch, (*dk, *dn), ext, bits, False)
    a1 = _pieces(pa.kappa + (0 if a.data is not None else a.offset), bits)
    b1 = _pieces(pb.kappa + (0 if b.data is not None else b.offset), bits)
    value = lambda ps: sum(q << 8 * t for t, q in ps)
    const = K * value(a1) * value(b1)
    if isinstance(init, int):
        const += init
        init = None
    elif not _same(init_dims, order, ext):
        turned = k.temp(total * places, "init")
        _permute(k, turned, init, order, init_dims, ext, places)
        init = turned
    const = _signed(const, bits)

    def engine(job, w, ws, nk, n):
        Engine(cx, w, ws, nk, n, [job]).run()

    def batches():
        if B == 1:
            yield aff(0)
            return
        with k.loop(B) as i:
            k.fence()
            yield aff(i)

    # Column sums of B's planes and row sums of A's, times the int8 pieces of the opposite constant.
    reach = min(places, max([pa.n + pb.n - 1] + [t + pb.n for t, _ in a1] + [t + pa.n for t, _ in b1]))
    seeds = {s: [] for s in range(reach)}                   # place -> functions of the batch index
    peak = [min(s, pa.n - 1) - max(0, s - pb.n + 1) + 1 for s in range(reach)]
    peak = [max(p, 0) * K << 14 for p in peak]
    made = {}
    for t, q in a1:
        for j in range(min(pb.n, reach - t)):
            if (0, q, j) not in made:
                v = made[0, q, j] = k.temp(4 * B * N, "colsum")
                row = k.const(struct.pack("b", q) * min(K, LANES), "row").at(0)
                taps = [Tap(c, min(LANES, K - c), 0, (0, 1), (0, 1)) for c in range(0, K, LANES)]
                for i in batches():
                    engine(Job(row, [taps], 1, 1, 0, 0, None, [Exit(v.at(i * (4 * N)), 4 * N)]),
                           pb.at + i * pb.batch + j * pb.plane, N, K, N)
            seeds[t + j].append((made[0, q, j], 4 * N, 0, False))
            peak[t + j] += abs(q) * K << 7
    for t, q in b1:
        for i_ in range(min(pa.n, reach - t)):
            if (1, q, i_) not in made:
                v = made[1, q, i_] = k.temp(4 * B * M * DIM, "rowsum")
                col = k.const(struct.pack("b", q) * DIM, "row").at(0)
                for i in batches():
                    engine(Job(pa.at + i * pa.batch + i_ * pa.plane, [[Tap(0, K, 0, (0, 1), (0, M))]], 1, M, M * K, K,
                               None, [Exit(v.at(i * (4 * M * DIM)), 4 * DIM)]), col, 0, K, DIM)
            seeds[t + i_].append((made[1, q, i_], 4 * M * DIM, 4 * DIM, True))
            peak[t + i_] += abs(q) * K << 7
    if made:
        k.fence()

    def accumulate(s, where, extra=()):
        """S_s + extra seeds, stored as int32 at buffer `where` in the order [batch, m, n]"""
        j0, j1 = max(0, s - pa.n + 1), min(pb.n - 1, s)
        pairs = range(j0, j1 + 1)
        for i in batches():
            own = [Seed(v.at(i * per_b), stride, spread) for v, per_b, stride, spread in (*seeds[s], *extra)]
            exits = [Exit(where.at(i * (4 * M * N)), 4 * N)]
            if not pairs:                                   # corrections only
                zero = k.const(bytes(max(N, 1)), "zero").at(0)
                engine(Job(zero, [[Tap(0, 1, 0, (0, 1), (0, M))]], 1, M, 0, 0, tuple(own), exits), zero, 0, 1, N)
                continue
            taps = [Tap((j - j0) * K, K, (s - j) * pa.plane, (0, 1), (0, M)) for j in pairs]
            engine(Job(pa.at + i * pa.batch, [taps], 1, M, M * K, K, tuple(own) or None, exits),
                   pb.at + i * pb.batch + j0 * pb.plane, N, len(taps) * K, N)

    seat = lambda c: (k.const(struct.pack("<i", _signed(c, 32)) * DIM, "bias"), 0, 0, True)
    direct = _same(out_dims, order, ext)
    result = dst if direct else k.temp(total * places, "result")
    if bits == 64:
        _sum64(k, accumulate, reach, peak, const, init, total, result, seat)
    else:
        extra = [seat(const)] if const else []
        if init is not None:
            if bits < 32:
                wide = k.temp(4 * total, "init")
                k.fence()
                lane_map(k, wide.at(0), total, 4, [(init.at(0), places, i, i, 1) for i in range(places)])
                init = wide
            extra.append((init, 4 * M * N, 4 * N, False))
        for s in range(1, reach):
            part, moved = k.temp(4 * total, "part"), k.temp(4 * total, "moved")
            accumulate(s, part)
            k.fence()
            lane_map(k, moved.at(0), total, 4, [(part.at(0), 4, i, i + s, 1) for i in range(4 - s)])
            extra.append((moved, 4 * M * N, 4 * N, False))
        k.fence()
        words = result if bits == 32 else k.temp(4 * total, "sum")
        accumulate(0, words, extra)
        if bits < 32:
            k.fence()
            lane_map(k, result.at(0), total, places, [(words.at(0), 4, i, i, 1) for i in range(places)])
    if not direct:
        _permute(k, dst, result, out_dims, order, ext, places)


def _sum64(k, accumulate, reach, peak, const, init, total, result, seat):
    """sum_s 256^s S_s + const + init modulo 2^64, S_s exact int32."""
    if max(peak) >= 1 << 31:
        raise Decline("a 64-bit contraction whose limb sums may leave int32", "wide_contraction")
    if reach == 1 and init is None and peak[0] + abs(const) < 1 << 31:      # one int32 sum, sign extended
        part, sign = k.temp(4 * total, "part"), k.temp(total, "sign")
        accumulate(0, part, [seat(const)] if const else [])
        k.fence()
        lane_map(k, sign.at(0), total, 1, [(part.at(0), 4, 3, 0, 2)], -127, scale=2.0 ** -8)
        k.fence()
        lane_map(k, result.at(0), total, 8, [(part.at(0), 4, i, i, 1) for i in range(4)]
                 + [(sign.at(0), 1, 0, i, 1) for i in range(4, 8)])
        return
    planes = []                                             # (Aff, place)
    for s in range(reach):
        part = k.temp(4 * total, "part")
        accumulate(s, part)
        d, n, kappa = byte_planes(k, part.at(0), total, 4, True, 64)
        planes += [(d.at(i * total), s + i) for i in range(n) if s + i < 8]
        const += kappa << 8 * s
    if init is not None:
        d, n, kappa = byte_planes(k, init.at(0), total, 8, True, 64)
        planes += [(d.at(i * total), i) for i in range(n)]
        const += kappa
    const, places = const & (1 << 64) - 1, []
    for q in range(4):
        terms = [(at, 1, 0, 0, 256 if p % 2 else 1) for at, p in planes if p // 2 == q]
        if q:
            terms.append((places[-1].at(0), 4, 2, 0, 1))    # floor(U / 65536)
        places.append(k.temp(4 * total, "place"))
        k.fence()
        lane_map(k, places[-1].at(0), total, 1, terms, const >> 16 * q & 0xFFFF, exit="i32")
    k.fence()
    lane_map(k, result.at(0), total, 8, [(u.at(0), 4, i, 2 * q + i, 1) for q, u in enumerate(places) for i in (0, 1)])
