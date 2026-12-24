"""Floating-storage elementwise maps on the device: raw words in, declared byte quantization, raw words out.

Work proceeds in tiles of up to 4096 elements held as rows of 16 int32 accumulator lanes.  A step is an
accumulating DMA load (raw words, an int8 plane, or a literal row), or a store with an optional relu, a binary32
scale, half-even rounding and int8 saturation.  Relu is only used with positive scales, readout products stay
below 2**31, and weighted sums of planes use signed mesh weights.

Notation: w = the storage word left-justified in 32 bits, u = 2w mod 2**32 (drops the sign), U = one exponent step
of u, g = |x| * 2**F, e_k = exponent field of g = 2**k.
  Entry.  g is convex in u, so rne(g) is the maximum over k of the rounded chords rne(2**k (u - (e_k - 1) U) / U):
  one rectified store per k, then one 3x3 max-pooled store.  Differences past 2**31 wrap negative and rectify to 0;
  the arc indicator H (|x| > 1, not NaN) covers them, so infinities saturate and every NaN has code 0.
  Exit.  With a = |p| and t_j = min(127, relu(a - 2**j) 2**(7-j)), S = t_0 + .. + t_6 = 127 k + m where 2**k is a's
  binade and m its 7 mantissa bits; k = rne((S - 63) / 127), so exponent and mantissa are (e_1 << 7) + S + k.
  Two byte limbs of the word are joined by byte-shifted DMA, never on the host.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from ..copyplan import Region, emit_copy
from ..devir import DIM, GARBAGE, acc, sp
from ..float_model import ENTRY_SHIFT, FMT, PieceMap
from ..program import Decline
from ..registry import lowers
from .floating_mesh import LIMIT, admits, emit_map

CHUNK = 64               # accumulator rows of 1024 elements


@dataclass(frozen=True)
class Span:
    """Storage of a plane outside the tile's own temporaries."""
    base: object             # Aff of the first byte

    def at(self, off=0):
        return self.base + off


class _Tile:
    """Rows of 16 elements.  Small tiles (chunks = 0) hold `rows` <= 16 rows contiguously.  Otherwise element row
    64 c + 4 r + b lives in local row 64 c + 16 b + r, which is how one 64-lane load places it."""

    def __init__(self, k, temps, chunks, rows, off=0, tiny=False):
        self.k, self.temps, self.C, self.rows = k, temps, chunks, rows
        self.size = CHUNK * max(chunks, 1)
        self.nsets, self.off, self.tiny = 1024 // self.size, off, tiny
        self.ext: dict = {}
        self.loaded, self.dirty, self.read, self.cfg = set(), set(), set(), {}

    def base(self, s):
        return s * self.size + self.off

    # ---- hazards and configuration -----------------------------------------------------------------
    def fence(self):
        self.k.fence()
        self.loaded.clear()
        self.dirty.clear()
        self.read.clear()

    def _once(self, reg, key, emit):
        if self.cfg.get(reg) != key:
            emit()
            self.cfg[reg] = key

    def ld(self, id, stride, shrink=True, block=DIM):
        self._once(id, (stride, shrink, block), lambda: self.k.config_ld(stride, shrink=shrink, block_stride=block, id=id))

    def st(self, stride, act=0, scale=1.0, **pool):
        self._once("st", (stride, act, scale, tuple(pool.items())), lambda: self.k.config_st(stride, act=act, scale=scale, **pool))

    def claim(self, s, src=None):
        """Before a load into set s from buffer src: order it after pending loads, stores and DRAM writes."""
        if s in self.loaded or src in self.dirty:
            self.fence()
        self.loaded.add(s)
        if src is not None:
            self.read.add(src)

    def wrote(self, name):
        self.dirty.add(name)

    def before_write(self, name):
        if name in self.dirty or name in self.read:
            self.fence()

    def tmp(self, name, nbytes):
        b = self.temps.get(name)
        if b is None or b.nbytes < nbytes:
            b = self.temps[name] = self.k.temp(nbytes, "fl_" + name)
        return b

    def plane(self, name):
        if name in self.ext:                  # caller's storage: an address, already offset to this tile
            return self.ext[name]
        return self.tmp(name, 16 * self.size + 64 if self.C else 16 * DIM + 64)

    # ---- loads -------------------------------------------------------------------------------------
    def load(self, s, name, first=False):
        self.claim(s, name)
        base, src = self.base(s), self.plane(name)
        if not self.C:
            self.ld(1, DIM)
            self.k.mvin(src.at(), acc(base, not first), DIM, self.rows, id=1)
        for c in range(self.C):
            self.ld(1, 4 * DIM)
            self.k.mvin(src.at(1024 * c), acc(base + CHUNK * c, not first), 4 * DIM, DIM, id=1)

    def lit(self, s, v, first=False):
        """Accumulate a literal in every lane."""
        if not -128 <= v <= 127 and -256 <= v <= 254:
            self.lit(s, v // 2, first)
            self.lit(s, v - v // 2)
            return
        self.claim(s)
        base, wide = self.base(s), -128 <= v <= 127
        self.ld(2, 0, shrink=wide)
        if wide:
            row = self.k.const(struct.pack("b", v) * 64)
            if not self.C:
                self.k.mvin(row.at(), acc(base, not first), DIM, self.rows, id=2)
            for c in range(self.C):
                self.k.mvin(row.at(), acc(base + CHUNK * c, not first), 4 * DIM, DIM, id=2)
            return
        row = self.k.const(struct.pack("<I", v & 0xFFFFFFFF) * DIM)
        for r in range(0, self.size if self.C else 1, DIM):
            self.k.mvin(row.at(), acc(base + r, not first), DIM, DIM if self.C else self.rows, id=2)

    def sums(self, *targets):
        """targets: (set, [first literal, term, term, ...]); interleaved so one fence serves every set."""
        for i in range(max(len(t) for _, t in targets)):
            for s, terms in targets:
                if i < len(terms):
                    (self.lit if isinstance(terms[i], int) else self.load)(s, terms[i], first=i == 0)

    # ---- stores ------------------------------------------------------------------------------------
    def store(self, s, name, scale=1.0, relu=False, at=0, step=1):
        """Plane <- rounded, saturated set s.  step/at interleave `step` planes of 64-byte rows (16 when small)."""
        assert scale > 0 or not relu
        self.before_write((name, at) if step > 1 else name)
        base, dst = self.base(s), self.plane(name) if step == 1 else self.tmp(name, self.cube_bytes())
        if not self.C:
            self.st(DIM * step, int(relu), scale)
            self.k.mvout(dst.at(DIM * at), acc(base), DIM, self.rows)
        else:
            # A max window of one cell: the pooled store walks C x 16 local rows with one command.
            self.st(64 * step, int(relu), scale, pool_stride=1, pool_size=1, pool_out_dim=DIM, porows=self.C, pocols=DIM,
                    orows=self.C, ocols=CHUNK)
            for b in range(4):
                self.k.mvout(dst.at(64 * at + DIM * b), acc(base + DIM * b), DIM, DIM)
            self.loaded.add(s)                # order later writers of these rows after the whole pooled store
        self.wrote(name)
        if step > 1:
            self.dirty.add((name, at))

    def cube_bytes(self):
        return 9 * (1024 * self.C if self.C else DIM * DIM)

    def maxima(self, name, dst):
        """dst = elementwise maximum of the nine nonnegative planes interleaved in `name`."""
        self.fence()
        pool = dict(pool_stride=3, pool_size=3, pool_out_dim=1, pocols=1, ocols=3)
        if self.C:
            for c in range(self.C):
                self.ld(1, 64, block=9 * DIM)
                for i in range(9):
                    self.k.mvin(self.temps[name].at(9216 * c + 1024 * i), acc(DIM * i), 4 * DIM, DIM, id=1)
                self.st(64, 1, 1.0, porows=DIM, orows=3 * DIM, **pool)
                for b in range(4):
                    self.k.mvout(self.plane(dst).at(1024 * c + DIM * b), acc(9 * DIM * b), DIM, DIM)
                self.fence()
        else:
            if self.rows <= 4:                # one load puts row e of plane i at local row 9 e + i
                self.ld(1, DIM, block=9)
                for i in range(9):
                    self.k.mvin(self.plane(f"{name}{i}").at(), acc(i), DIM * self.rows, 1, id=1)
            else:
                self.ld(1, DIM)
                for r in range(0, 9 * self.rows, DIM):
                    self.k.mvin(self.temps[name].at(DIM * r), acc(r), DIM, min(DIM, 9 * self.rows - r), id=1)
            self.st(DIM, 1, 1.0, porows=self.rows, orows=3 * self.rows, **pool)
            self.k.mvout(self.plane(dst).at(), acc(0), DIM, DIM)
            self.fence()
        self.wrote(dst)

    def cube(self, s, name, i, scale):
        if self.C or self.rows > 4:
            self.store(s, name, scale, True, at=i, step=9)
        else:
            self.store(s, f"{name}{i}", scale, True)

    # ---- mesh --------------------------------------------------------------------------------------
    def weighted(self, s, terms):
        """acc[s] += sum of w * plane, one product per lane and pass; wide weights take several signed-byte passes."""
        k, n = self.k, self.rows if not self.C else DIM
        for i, (name, w) in enumerate(terms):
            if name in self.dirty:
                self.fence()
            self.ld(2, DIM)
            times, rest = divmod(abs(w), 127)
            digits = [(127, times), (rest, 1)]
            for j, (d, count) in enumerate(digits):
                if d and count:
                    data = bytes(((d if w > 0 else -d) & 0xFF) if r == c else 0 for r in range(DIM) for c in range(DIM))
                    k.mvin(k.const(data).at(), sp(DIM * (2 * i + j)), DIM, DIM, id=2)
            at = 64 + i * 256
            self.ld(1, 4 * DIM if self.C else DIM)
            for c in range(max(self.C, 1)):
                k.mvin(self.plane(name).at(1024 * c), sp(at + CHUNK * c), 4 * DIM if self.C else DIM, n, id=1)
            self.read.add(name)
            for j, (d, count) in enumerate(digits):
                for q in range(0, self.size if self.C else 1, DIM) if d else ():
                    for again in range(count):
                        fresh = not q and not again
                        k.preload(sp(DIM * (2 * i + j)) if fresh else GARBAGE, acc(self.base(s) + q, True), DIM, DIM, DIM, n)
                        k.compute(sp(at + q), DIM, n, reuse=not fresh)
        self.fence()                          # the next user reloads these scratchpad rows

    def product(self, s, x, y):
        """acc[s] += x * y elementwise: each 16-lane row of x times a diagonal matrix of the same row of y."""
        k, n = self.k, DIM if self.C else self.rows
        groups = [4] * DIM if self.C else [min(4, n - r) for r in range(0, n, 4)]
        apart = [self.temps[f"diag{m}"] for m in range(n)] if self.tiny else None
        step = DIM if self.tiny else 64
        for c in range(max(self.C, 1)):
            self.fence()
            for g, rows in enumerate(groups):  # lane 0 of 64 scratchpad rows <- 64 consecutive elements of y
                self.ld(1, 1)
                k.mvin(self.plane(y).at(1024 * c + 64 * g), sp(64 * g), DIM * rows, DIM, id=1)
                self.st(step + 1)
                for m in range(rows):         # a matrix holds element i at row i, lane i
                    k.mvout(apart[m].at() if apart else self.temps["diag"].at(1024 * g + DIM * m), sp(64 * g + DIM * m), 1, DIM)
            self.fence()
            self.ld(1, step)
            self.ld(2, 4 * DIM if self.C else DIM)
            k.mvin(self.plane(x).at(1024 * c), sp(2048), 4 * DIM if self.C else DIM, n, id=2)
            for g, rows in enumerate(groups):
                if apart:
                    for m in range(rows):
                        k.mvin(apart[m].at(), sp(1024 + 64 * g + DIM * m), DIM, DIM, id=1)
                else:
                    k.mvin(self.temps["diag"].at(1024 * g), sp(1024 + 64 * g), DIM * rows, DIM, id=1)
                for m in range(rows):
                    row = DIM * m + g if self.C else 4 * g + m
                    k.preload(sp(1024 + 64 * g + DIM * m), acc(self.base(s) + CHUNK * c + row, True), DIM, DIM, DIM, 1)
                    k.compute(sp(2048 + row), DIM, 1)
        self.fence()


class _Words:
    """`count` 32-bit words at local rows base.., in the tile's row order (chunks > 0) or contiguous."""

    def __init__(self, t: _Tile, chunks, count):
        self.t, self.C, self.count = t, chunks, count

    def blocks(self):
        """(local row, word row, rows, lanes) of every command."""
        full, tail = divmod(self.count, DIM)
        if not self.C:
            if full:
                yield 0, 0, full, DIM
            if tail:
                yield full, full, 1, tail
            return
        for c in range(self.C):
            for b in range(4):
                n = max(0, min(DIM, -(-(full - 64 * c - b) // 4)))
                if n:
                    yield 64 * c + 16 * b, 64 * c + b, n, DIM
        if tail:
            c, b, r = full // 64, full % 4, full % 64 // 4
            yield 64 * c + 16 * b + r, full, 1, tail

    def stride(self):
        return 256 if self.C else 64

    def load(self, base, src, first):
        """Lanes past the end are zero after a first load."""
        k, t = self.t.k, self.t
        t.ld(0, self.stride(), shrink=False)
        blocks = list(self.blocks())
        partial = first and self.count % (1024 * self.C if self.C else DIM)
        if partial:
            for r in range(0, CHUNK * self.C if self.C else 1, DIM):
                k.mvin(0, acc(base + r), DIM, DIM if self.C else -(-self.count // DIM), id=0)
            k.fence()
        for row, word, n, lanes in blocks:
            k.mvin(src + 64 * word, acc(base + row, bool(partial) or not first), lanes, n, id=0)

    def store(self, base, dst):
        self.t.st(self.stride())
        for row, word, n, lanes in self.blocks():
            self.t.k.mvout(dst + 64 * word, acc(base + row, full=True), lanes, n)


def _entry(t: _Tile, words, fmt, F, n):
    """Planes pos<n> = max(q, 0) and na<n> = -|q| of the entry code: q = 2 pos + na."""
    U = 1 << (fmt.mant + 1 + 32 - fmt.bits)
    n = str(n)
    words(0, True)
    t.loaded.add(0)
    t.store(0, "P" + n, 2.0 ** -16)           # 127 / -128 by sign for every word with a nonzero code
    t.store(0, "N" + n, -(2.0 ** -16))        # the opposite
    t.fence()
    words(0, False)                           # u = 2w
    t.loaded.add(0)
    e = fmt.bias - F                          # exponent field of g in [1, 2)
    steps = [((e + k - 1) * U, k + 1, 2.0 ** k / U) for k in range(-1, 7)]
    steps += [(fmt.bias * U + 1, 8, 2.0 ** -20), ((e + 6) * U + U // 128 * 127 - 2, None, 0.5)]
    cur = 0
    for c, i, scale in steps:
        t.lit(0, cur - c)
        cur = c
        if i is None:
            t.store(0, "T" + n, scale, True)  # |code| = 128 (or a NaN)
        else:
            t.cube(0, "L", i, scale)
    t.maxima("L", "a" + n)
    t.sums((1, [-127, "a" + n, "P" + n]), (2, [-254, "a" + n, "T" + n, "N" + n]))
    t.store(1, "pos" + n, 1.0, True)
    t.store(2, "top" + n, 1.0, True)          # >= 1 only for code -128
    t.sums((0, [0, "a" + n, "top" + n]))
    t.store(0, "na" + n, -1.0)


def _pieces(t: _Tile, m: PieceMap, given=None):
    """p = first + sum of rne((w (clip(z) - lo) + b) scale), each clip realized by byte saturation of a shifted store."""
    z, top = (given, 127) if given else ("na0", 0) if m.even else ("q0", 127)
    if not (m.even or given):
        t.sums((0, [0, "pos0", "pos0", "na0"]))
        t.store(0, z)
    width = t.nsets - 1
    for i0 in range(0, len(m.pieces), width):
        live = {i: (z, 0) for i in range(i0, min(i0 + width, len(m.pieces)))}       # piece -> (plane, offset)
        for hop in range(2):
            todo = []
            for i, (name, off) in live.items():
                c = m.pieces[i]
                if (c.hi < top) if hop == 0 else (c.lo > -128):
                    new = 127 - c.hi if hop == 0 else -128 - c.lo
                    todo.append((i, [new - off, name], new))
            if todo:
                t.sums(*((i - i0 + 1, terms) for i, terms, _ in todo))
            for i, _, new in todo:
                t.store(i - i0 + 1, f"c{hop}_{i - i0}")
                live[i] = (f"c{hop}_{i - i0}", new)
        t.sums(*((i - i0 + 1, [m.pieces[i].b - m.pieces[i].w * (off + m.pieces[i].lo)] + [name] * m.pieces[i].w)
                 for i, (name, off) in live.items()))
        for i in live:
            t.store(i - i0 + 1, f"f{i}", m.pieces[i].scale)
    t.sums((0, [m.first, *(f"f{i}" for i in range(len(m.pieces)))]))
    t.store(0, "p")


def _codes(t: _Tile, m):
    """Plane p, the result code."""
    if isinstance(m, PieceMap):
        return _pieces(t, m)
    if len(m.weights) == 1 and 0 <= m.weights[0] <= 3:
        t.sums((0, [m.bias] + ["pos0", "pos0", "na0"] * m.weights[0]))
    else:
        used = [i for i, w in enumerate(m.weights) if w or m.product]
        for i in used:
            t.sums((0, [0, f"pos{i}", f"pos{i}", f"na{i}"]))
            t.store(0, f"q{i}")
        t.lit(0, m.bias, first=True)
        if m.product:
            t.product(0, "q0", "q1")
        else:
            t.weighted(0, [(f"q{i}", w) for i, w in enumerate(m.weights) if w])
        t.loaded.discard(0)
    t.store(0, "p", m.scale, m.relu)


def _exit(t: _Tile, fmt, F):
    """Sets 0 and 1 <- the word field as low * unit + 256 * high, both nonnegative; returns unit."""
    t.sums((0, [0, "p"]))
    t.store(0, "pp", 1.0, True)
    t.lit(0, 1)
    t.store(0, "np", -1.0)                    # -p - 1, exact on every code
    t.sums((0, [1, "pp", "pp", "np"]), (1, [1, "np"]))          # a = |p|, and -p
    t.store(0, "some", 128.0, True)           # 127 where p != 0
    t.store(1, "minus", 128.0, True)          # 127 where p < 0
    cur = 0
    for j in range(7):
        t.lit(0, cur - (1 << j))
        cur = 1 << j
        t.store(0, f"t{j}", 2.0 ** (7 - j), True)
    e = fmt.bias - F                          # exponent field of code 1
    unit = 1 << (fmt.mant - 7) if fmt.bits == 16 else 1
    field = e * 128 * unit
    high, odd = field >> 8, field >> 7 & 1
    assert field == 256 * high + 128 * odd and 0 < high <= 127 and (unit == 1 or not odd)
    t.sums((0, [-63, *(f"t{j}" for j in range(7))]), (1, [0, "some"]), (2, [0, "minus"]))
    t.store(0, "k", 1 / 127)
    t.store(1, "e", high / 127)
    t.store(2, "s", 64 / 127)
    if odd:
        t.store(1, "h", 64 / 127)
    t.lit(0, 63)
    t.sums((1, [0, "e", "s", "s"]))
    for x in ["k"] + ["h", "h"] * odd:
        t.load(0, x)
    return unit


def _source16(t: _Tile, src, nbytes, size):
    """Left-justify 16-bit elements: buffer w0 (even elements) and w1 (odd), each in the high half of a word."""
    k, zero = t.k, 960
    buf = [t.tmp("w0", size), t.tmp("w1", size)]
    t.fence()
    t.ld(1, 64)
    k.mvin(0, sp(zero), DIM, DIM, id=1)
    n = (nbytes + 3) // 4
    if t.off:                                 # words start at byte 16, below a zero row; strides replace offsets
        k.mvin(0, sp(0), DIM, 2, id=1)
        t.fence()
        k.mvin(src, sp(1), nbytes, 1, id=1)
        for s in range(2):
            t.st(18 - 2 * s)
            k.mvout(buf[s].at(), sp(0), DIM, 2)
    else:
        full, rest = nbytes // 64, nbytes % 64
        for r0 in range(0, full, DIM):
            k.mvin(src + 64 * r0, sp(4 * r0), 64, min(DIM, full - r0), id=1)
        tail = 64 * -(-full // DIM)
        if rest:
            k.mvin(src + 64 * full, sp(tail), rest, 1, id=1)
        t.st(64)
        for s, off in ((0, 2), (1, 0)):
            for r0 in range(0, full, DIM):
                for q in range(4):
                    k.mvout(buf[s].at(off + 64 * r0 + DIM * q), sp(4 * r0 + DIM * q), DIM, min(DIM, full - r0))
            for q in range(0, rest, DIM):
                k.mvout(buf[s].at(off + 64 * full + q), sp(tail + q), min(DIM, rest - q), 1)
    t.fence()
    t.st(4)
    for w0 in range(0, n + 4 if t.off else n, DIM):      # clear the neighbour's half of every word
        for s in range(2):
            k.mvout(buf[s].at(4 * w0), sp(zero), 2, min(DIM, (n + 4 if t.off else n) - w0))
    t.fence()


class Geometry:
    """Tiling of one n-element floating kernel and the limb buffers its results pass through."""

    def __init__(self, k, n, half, writes=True, offs=None):
        self.k, self.n, self.half = k, n, half
        k.hoist_fields = True                 # tiles revisit the same scratch addresses (llvm_emit.field)
        self.streams = 2 if half else 1       # 16-bit elements: even and odd ones are separate streams
        self.one_row = n <= (8 if half else DIM)            # each stream is one accumulator row
        self.most = self.chunks(min(n, 4096)) // self.streams           # chunks of one stream
        self.temps: dict = {}
        self.offs = offs or ([(0, 1), (2, 3)] if half else [(2, 3)])      # byte shift of the (low, high) limb of each stream
        if not writes:
            return
        self.limbs = [[k.temp(4096 * max(self.most, 1) + 64, f"fl_l{s}{i}") for i in range(2)] for s in range(self.streams)]
        if not self.one_row:                  # the bytes before a shifted limb row must read as zero
            k.config_ld(0, id=0)
            k.config_st(0)
            k.mvin(0, acc(0), 1, 1, id=0)
            for s in range(self.streams):
                for i in range(2):
                    if self.offs[s][i]:
                        k.mvout(self.limbs[s][i].at(), acc(0, full=True), 1, 1)

    def chunks(self, count):
        return 0 if count <= 256 else -(-count // 1024) if not self.half else 2 if count <= 2048 else 4

    def tiles(self):
        """(loop trips, first element, elements) in order; only the last one may be partial."""
        big = (self.n - self.half * self.n % 2) // 4096     # an odd 16-bit element belongs to a partial tile
        if big:
            yield big, 0, 4096
        start = big * 4096
        if 256 < self.n - start <= 512:       # two contiguous small tiles need fewer addresses than a sparse one
            yield 1, start, 256
            start += 256
        if self.n - start:
            yield 1, start, self.n - start

    def run(self, body):
        """body(tile, first element, count) for every tile."""
        for trips, start, count in self.tiles():
            with self.k.loop(trips) as i:
                t = self.tile(count)
                body(t, i * 4096 + start if trips > 1 else start, count)
                self.k.fence()

    def tile(self, count) -> _Tile:
        chunks = self.chunks(count)
        rows = -(-(-(-count // self.streams)) // DIM)       # rows of one stream of a small tile
        t = _Tile(self.k, self.temps, chunks, 0 if chunks else self.streams * rows, 8 if self.one_row else 0, self.n <= 64)
        t.per, t.srows = chunks // self.streams, rows
        t.lanes = 1024 * t.per if chunks else DIM * rows    # padded elements of one stream
        t.fence()
        return t

    def part(self, t, s):
        """Local rows before stream s."""
        return s * (CHUNK * t.per if t.C else t.srows)

    def entry(self, t, src, fmt, start, count, tag):
        """Entry code planes pos<tag>, na<tag> of the storage words from element `start`."""
        k, half = self.k, self.half
        byte = start * (2 if half else 4)
        full = _Words(t, t.per, t.lanes)
        if half:
            _source16(t, src.at(byte), 2 * count, 4096 * max(self.most, 1) + 64)

        def words(at, first):
            if not half:
                return _Words(t, t.C, count).load(t.base(at), src.at(byte), first)
            if not self.one_row:
                for s in range(2):
                    full.load(t.base(at) + self.part(t, s), t.temps[f"w{s}"].at(), first)
                return
            if first:
                t.ld(0, DIM, shrink=False)
                k.mvin(0, acc(t.base(at) - 1), DIM, 3, id=0)
            for s in range(2):                # rows: 16 zero bytes, then the words
                t.fence()
                t.ld(0, DIM, shrink=False)
                k.mvin(t.temps[f"w{s}"].at(), acc(t.base(at) + s - 1, True), 4, 2, id=0)
        _entry(t, words, fmt, ENTRY_SHIFT, tag)

    def finish(self, t, dst, fmt, F, start, count):
        """Words of the code plane p at element `start` of dst."""
        k, half, limbs, offs = self.k, self.half, self.limbs, self.offs
        byte, streams = start * (2 if half else 4), self.streams
        unit = _exit(t, fmt, F)
        full = _Words(t, t.per, t.lanes)
        if self.one_row:                      # a zero row and a stride of 64 - shift replace the offsets
            t.ld(0, 0, shrink=False)
            t.st(64)
            for i in range(2):
                for s in range(streams):
                    k.mvin(0, acc(t.base(i) + s - 1), DIM, 1, id=0)
                    k.mvout(limbs[s][i].at(), acc(t.base(i) + s - 1, full=True), DIM, 2)
        else:
            for i in range(2):
                for s in range(streams):
                    full.store(t.base(i) + self.part(t, s), limbs[s][i].at(offs[s][i]))
        first = True
        for s in range(streams):
            for i in range(2):
                for _ in range(unit if i == 0 else 1):
                    t.fence()
                    if self.one_row:
                        t.ld(0, 64 - offs[s][i], shrink=False)
                        k.mvin(limbs[s][i].at(), acc(t.base(0) - 1, not first), DIM, 2, id=0)
                    else:
                        full.load(t.base(0), limbs[s][i].at(), first)
                    first = False
        if half and count % 2:                # the final word is only half inside the destination
            whole, rest = divmod(2 * count, 64)
            spill = t.tmp("spill", 64)
            _Words(t, t.per, whole * DIM).store(t.base(0), dst.at(byte))
            row = whole if not t.C else 64 * (whole // 64) + 16 * (whole % 4) + whole % 64 // 4
            t.st(64)
            k.mvout(spill.at(), acc(t.base(0) + row, full=True), DIM, 1)
            t.fence()
            t.ld(1, 64)
            k.mvin(spill.at(), sp(0), rest, 1, id=1)
            for q in range(0, rest, DIM):
                k.mvout(dst.at(byte + 64 * whole + q), sp(q), min(DIM, rest - q), 1)
        else:
            _Words(t, t.per, -(-count // streams)).store(t.base(0), dst.at(byte))


@lowers("float_map")
def _float_map(cx, op):
    a = op.attrs
    m, F = a["codes"], a["shift"]
    names = [op.operands[f"x{i}"] for i in range(a["n"])]
    types = {cx.tensor(n).dtype for n in names} | {cx.tensor(op.dst).dtype}
    n = cx.tensor(op.dst).size
    if n < 1 or not types <= set(FMT):
        raise Decline("floating map without elements or with an unsupported storage type", "linalg.generic")
    if len({FMT[t].bits for t in types}) != 1:
        raise Decline("floating map which changes the storage width", "linalg.generic")
    k, dst, srcs = cx.k, cx.buf(op.dst), [cx.buf(x) for x in names]
    copies = []
    for i, dims in enumerate(a["access"]):              # broadcast or permuted operands become dense first
        if dims is not None:
            es = cx.tensor(names[i]).elem
            dense = k.temp(n * es, "fl_dense")
            copies.append(Region(dense, 0, srcs[i], 0, tuple((c, d * es, s * es) for c, d, s in dims), es))
            srcs[i] = dense
    if copies:
        emit_copy(cx, copies)
        k.fence()
    fmts, out = [FMT[cx.tensor(x).dtype] for x in names], FMT[cx.tensor(op.dst).dtype]
    if admits(m) and F == ENTRY_SHIFT and types == {"f32"} and 0 < n % 4096 <= LIMIT:
        rest = n % 4096                                 # everything, or the small tile behind the full ones
        n -= rest
        emit_map(k, dst.at(4 * n), [x.at(4 * n) for x in srcs], m, rest)
        if not n:
            return
        k.fence()
    g = Geometry(k, n, out.bits == 16)
    if getattr(m, "product", 0):                        # zero background of the diagonal matrices
        if n <= 64:
            k.config_ld(0, id=1)
            k.config_st(DIM)
            k.mvin(0, sp(0), DIM, DIM, id=1)
            for i in range(g.streams * -(-(-(-n // g.streams)) // DIM)):
                g.temps[f"diag{i}"] = k.temp(256, "fl_diag")
                k.mvout(g.temps[f"diag{i}"].at(), sp(0), DIM, DIM)
        else:
            g.temps["diag"] = k.temp(16384 if n > 256 else 4096, "fl_diag")
            emit_copy(cx, [Region(g.temps["diag"], 0, None, 0, ((g.temps["diag"].nbytes, 1, 0),), 1)])
        k.fence()

    def body(t, start, count):
        for i, (src, f) in enumerate(zip(srcs, fmts)):
            g.entry(t, src, f, start, count, i)
        _codes(t, m)
        g.finish(t, dst, out, F, start, count)
    g.run(body)
