"""Wide-integer linear maps, sums and prefix sums, exact modulo the result width.

Everything runs on 32-bit words.  Unscaled int32 loads add modulo 2^32, so sums of words are accumulating loads.
What loads cannot do is done on raw bytes by `bytemap`, one mesh product per tile whose outputs are again raw
bytes:  widening (zero or sign bytes), truncation, complement (-x = ~x + 1) and byte moves.
A 64-bit element is two words, low first.  Each word is computed modulo 2^32 and the carry into the high word is
recovered afterwards:
  elementwise  carry = rne((sum w*top(lo_t) - top(lo)) / 256), top() being an int8 readout of a low word at 2^-24:
               the true quotient is an integer and the readout errors stay below one half (CARRY_WEIGHT);
  sums         the same words split in 16-bit halves are summed exactly beside, and their carries are byte moves.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from ..devir import ACC_ROWS, DIM, GARBAGE, acc, aff, sp, tiles
from ..program import DTYPE_BYTES, Decline, prod
from ..registry import lowers
from .affine import LANES, Term, _operands, digits, linear

LITERAL = 8192               # scratchpad rows of the literal matrices
CARRY_WEIGHT = 120           # multiplicities admitted by one carry readout: (120 + 1.5) / 256 < 1/2, see _add64
BATCH = 4096                 # words resident in the accumulator
I32 = (-(1 << 31), (1 << 31) - 1)


def signed(v: int, bits: int) -> int:
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


@dataclass(frozen=True)
class At:
    """A buffer seen from a byte offset."""
    buf: object
    delta: int

    def at(self, off=0):
        return self.buf.at(aff(off) + self.delta)


# ---- raw bytes ----------------------------------------------------------------------------------
@dataclass
class Bytes:
    """An operand of `bytemap`: `size` bytes per element, weights[(k, j)] of its signed byte k in output byte j."""
    buf: object
    size: int
    weights: dict


def bytemap(k, dst, out: int, n: int, srcs, seed=None, scale=1.0, full=False):
    """dst[e] lane j = saturate(rne(scale * (sum weight * signed source byte of element e + seed[j]))): int8 lanes, or the
    exact int32 sums when `full`."""
    seed, es = list(seed or [0] * out), 4 if full else 1
    per_tile, most = DIM // out, max(s.size for s in srcs)
    mats: dict[bytes, int] = {}

    def matrix(data) -> int:
        return mats.setdefault(bytes(data), LITERAL + DIM * len(mats))

    # Per source, output-tile phase and digit pass: [(input block relative to the tile's first byte, literal row)].
    plan = []
    for s in srcs:
        span = per_tile * s.size                                   # source bytes feeding one output tile
        phases = max(1, DIM // span)
        rows = []
        for ph in range(phases):
            blocks = []
            for b in range(max(1, span // DIM)):
                ds = {}
                for (kk, j), w in s.weights.items():
                    for i, d in enumerate(digits(w)):
                        ds.setdefault(i, []).append((kk, j, d))
                for i in sorted(ds):
                    m = bytearray(DIM * DIM)
                    for kk, j, d in ds[i]:
                        for e in range(per_tile):
                            at = ph * span + e * s.size + kk if span < DIM else e * s.size + kk - b * DIM
                            if 0 <= at < DIM:
                                m[at * DIM + e * out + j] = d & 0xFF
                    if any(m):
                        blocks.append((b, matrix(m)))
            rows.append(blocks)
        plan.append((s, span, phases, rows))
    passes = sum(max(len(r) for r in rows) for _, _, _, rows in plan)
    seeded = any(seed)

    # Elements per DRAM row: whole output tiles, a few loads per source row, output tiles within the accumulator.
    best = None
    for per_row in range(per_tile, min(256 // most, 1024 // out) + 1, per_tile) if n > per_tile else [n]:
        r, tail = divmod(n, per_row)
        groups = [(i * per_row, c, m, per_row) for i, c, m in tiles(r, DIM)] + ([(r * per_row, 1, 1, tail)] if tail else [])
        t = lambda els: -(-els * out // DIM)
        cost = sum(c * (sum(-(-els * s.size // LANES) for s in srcs) + t(els) * (1 + 2 * passes) + seeded * t(els)) for _, c, _, els in groups)
        if best is None or cost < best[0]:
            best = (cost, per_row, groups)
    _, per_row, groups = best

    room = -(-per_row * most // DIM) * DIM                             # scratchpad rows of one source tile
    k.fence()                                                          # literal rows may hold unread earlier matrices
    k.config_ld(DIM, id=2)
    for data, row in mats.items():
        k.mvin(k.const(data, "bytemap").at(0), sp(row), DIM, DIM, id=2)
    strides = {s.size * per_row for s in srcs}
    if len(strides) == 1:
        k.config_ld(strides.pop(), id=0)
    k.config_ld(0, id=1)
    pattern = k.const(struct.pack(f"<{out}i", *seed) * (LANES // out), "mapseed").at(0) if seeded else 0
    k.config_st(es * out * per_row, scale=scale)
    for first, count, rows, els in groups:
        with k.loop(count) as c:
            base = c * (DIM * per_row) + first
            lanes, nt = els * out, -(-els * out // DIM)
            for i, (s, *_) in enumerate(plan):
                if len({x.size for x in srcs}) > 1:
                    k.config_ld(s.size * per_row, id=0)
                for at in range(0, els * s.size, LANES):
                    k.mvin(s.buf.at(base * s.size + at), sp(i * room + at), min(LANES, els * s.size - at), rows, id=0)
            touched = [any(p[3][t % p[2]] for p in plan) for t in range(nt)]
            if seeded or not all(touched):
                for t in range(0, nt, 4):
                    k.mvin(pattern, acc(t * DIM), min(LANES, lanes - t * DIM), rows, id=1)
            for t in range(nt):
                w, live = min(DIM, lanes - t * DIM), seeded or not all(touched)
                for i, (s, span, phases, table) in enumerate(plan):
                    start = t * span // DIM
                    for b, row in table[t % phases]:
                        cols = min(DIM, els * s.size - (start + b) * DIM)
                        if cols <= 0:
                            continue
                        k.preload(sp(row), acc(t * DIM, accumulate=live), w, cols, w, rows)
                        k.compute(sp(i * room + (start + b) * DIM), cols, rows, GARBAGE, w, rows)
                        live = True
                k.mvout(dst.at((base * out + t * DIM) * es), acc(t * DIM, full=full), w, rows)


def move_bytes(k, dst, out: int, n: int, src, size: int, spec):
    """Raw output bytes, each one of: None (zero), ("b", i) source byte i, ("n", i) its complement,
    ("f", i) eight copies of its sign bit, ("g", i) their complement.

    Without sign bytes the readout is the identity.  With them it is 1/129: 129*s stays s, and
    rne((s - 64) / 129) is -1 for s < 0 and 0 for s >= 0, on every signed byte s."""
    fill = any(x and x[0] in "fg" for x in spec)
    one = 129 if fill else 1
    weights, seed = {}, [0] * out
    for j, x in enumerate(spec):
        if x is not None:
            w, c = {"b": (one, 0), "n": (-one, -one), "f": (1, -64), "g": (-1, -65)}[x[0]]
            weights[(x[1], j)], seed[j] = w, c
    bytemap(k, dst, out, n, [Bytes(src, size, weights)], seed, 1.0 / one)


def resize(cx, src, size, out, n, ext="s", negate=False, live=8):
    """The low `out` bytes of n elements extended by zeros ("u") or sign ("s"); complemented when `negate`.
    Bytes from `live` on do not matter to the caller and are zero."""
    b, f = ("n", "g") if negate else ("b", "f")
    spec = [None if j >= live else (b, j) if j < size else (f, size - 1) if ext == "s" else None for j in range(out)]
    if negate and ext == "u" and min(out, live) > size:
        raise ValueError("a complemented zero extension is not a byte move")
    dst = cx.k.temp(n * out, "bytes")
    move_bytes(cx.k, dst, out, n, src, size, spec)
    cx.k.fence()
    return dst


# ---- words --------------------------------------------------------------------------------------
@dataclass
class Array:
    """Operand of a wide map: `n` elements of `size` raw bytes, extended by `ext`, times `weight`."""
    buf: object
    size: int
    ext: str
    weight: int
    broadcast: bool = False


def _word_terms(terms, dtype="i32"):
    return [Term(b, 1, dtype, f) for b, m, f in terms for _ in range(m)]


def words(cx, dst, outer, inner, terms, bytes_=(), constant=0):
    """dst = sum(m * words) + sum(byte terms) + constant modulo 2^32, multiplicities m >= 0 below 2^32.

    Horner's rule in a power-of-two radix: one step replays the partial sum `radix` times and adds digits."""
    k, terms = cx.k, [t for t in terms if t[1]]
    if not terms:
        return linear(cx, dst, "i32", outer, inner, list(bytes_), constant)
    best = None
    for bits in (1, 2, 3, 4, 32):
        steps = max(1, -(-max(m.bit_length() for _, m, _ in terms) // bits))
        ds = [sum((m >> (bits * i)) & ((1 << bits) - 1) for _, m, _ in terms) for i in range(steps)]
        cost = sum(ds) + (steps - 1) * (1 << min(bits, 20)) + 4 * steps
        if (bits < 32 or cost < 64) and (best is None or cost < best[0]):
            best = (cost, bits, steps)
    _, bits, steps = best
    bufs, prev = [k.temp(4 * outer * inner, "words") for _ in range(min(steps - 1, 2))], None
    for i in range(steps - 1, -1, -1):
        now = [(b, (m >> (bits * i)) & ((1 << bits) - 1), f) for b, m, f in terms]
        ts = ([Term(prev, 1, "i32")] * (1 << bits) if prev else []) + _word_terms(now)
        if i == 0:
            return linear(cx, dst, "i32", outer, inner, ts + list(bytes_), constant)
        out = bufs[i % len(bufs)]
        linear(cx, out, "i32", outer, inner, ts)
        k.fence()
        prev = out


def _signed_words(cx, outer, inner, a: Array, bits: int, nw: int):
    """(word buffer, signed weight): the buffer holds x, or ~x when the weight is negative, modulo 2^bits."""
    w, n, live = signed(a.weight, bits), inner if a.broadcast else outer * inner, bits // 8
    size = 4 * nw
    if w >= 0:
        return (a.buf if a.size == size else resize(cx, a.buf, a.size, size, n, a.ext, live=live)), w
    if a.ext == "s" or a.size >= live:
        return resize(cx, a.buf, a.size, size, n, a.ext, True, live), w
    return resize(cx, resize(cx, a.buf, a.size, size, n, "u"), size, size, n, "s", True), w


def map32(cx, dst, outer, inner, arrays, constant, bits=32):
    """dst words = sum(weight * x) + constant modulo 2^bits, bits <= 32 (upper bits arbitrary)."""
    terms, raw = [], []
    for a in arrays:
        w = signed(a.weight, bits)
        if not w:
            continue
        if a.size == 1 and a.ext == "s" and len(digits(w)) <= 4:
            raw.append(Term(a.buf, w, "i8", a.broadcast))
            continue
        b, w = _signed_words(cx, outer, inner, a, bits, 1)
        constant += -w if w < 0 else 0                      # -x = ~x + 1
        terms.append((b, abs(w), a.broadcast))
    words(cx, dst, outer, inner, terms, raw, constant)


def _pair(value: int) -> tuple:
    """A 64-bit constant as (low word, high word), the period of a constant over word pairs."""
    value &= (1 << 64) - 1
    return value & 0xFFFFFFFF, value >> 32


def _top(cx, buf, n, flag, outer, inner):
    """rne((unsigned word - 2^31) / 2^24), saturated: the top byte of every word to within one unit."""
    q = cx.k.temp(n, "top")
    linear(cx, q, "i8", outer, 2 * inner, [Term(buf, 1, "i32", flag)], 1 << 31, 0, 2.0 ** -24)
    cx.k.fence()
    return q


def _add64(cx, dst, outer, inner, terms, constant):
    """dst = sum(m * pair) + constant modulo 2^64, sum(m) <= CARRY_WEIGHT.

    With u() a low word read unsigned, K = (sum m*u(lo_t) + u(c) - u(lo)) / 2^32 is an integer.  q = top(lo) differs
    from u(lo)/2^24 - 128 by at most 1/2, or by less than 1 where it saturates, so the readout below is within
    (sum m + 1.5) / 256 < 1/2 of K."""
    k, n, c = cx.k, outer * inner, _pair(constant)
    part = k.temp(8 * n, "pair")
    linear(cx, part, "i32", outer, 2 * inner, _word_terms(terms), c)
    k.fence()
    tops = [(_top(cx, b, 2 * n, f, outer, inner), m) for b, m, f in terms] + [(_top(cx, part, 2 * n, False, 1, n), -1)]
    carry = k.temp(2 * n, "carry")
    bias = 128 * sum(m for _, m in tops) + round(c[0] / (1 << 24))
    bytemap(k, carry, 2, n, [Bytes(q, 2, {(0, 1): m}) for q, m in tops], [0, bias], 2.0 ** -8)
    k.fence()
    linear(cx, dst, "i32", 1, 2 * n, [Term(part, 1, "i32"), Term(carry, 1)])


def _mesh64(cx, dst, n, arrays, constant):
    """map64 for weights of many bytes: every operand byte times every weight byte on the mesh.

    With p = 127 * [s < 0] (one relu readout) an unsigned byte is s + 256/127 * p, 1/127 taken modulo 2^64, so the
    sum is linear in the signed planes s and p.  Column j of weight 256^j is one exact int32 L_j; made nonnegative and
    below 2^24, L_(j+1) is added to L_j at weight 256 by a load three bytes ahead.  The four remaining columns of
    weight 2^(16k) are two 64-bit numbers by byte moves."""
    k, srcs, most = cx.k, [], 0
    third = pow(127, -1, 1 << 64) << 8
    for a in arrays:
        planes = [(a.buf, 1, a.size)]
        flips = a.size - (a.ext == "s")                               # the top byte of a signed operand is signed
        if flips:
            q = k.temp(n * a.size, "sign")
            k.fence()
            linear(cx, q, "i8", 1, n * a.size, [Term(a.buf, -1)], 0, 1, 127.0)
            planes.append((q, third, flips))
        for buf, unit, bytes_ in planes:
            table = {}
            for i in range(bytes_):
                w = signed((a.weight * unit) << (8 * i), 64)
                for j in range(8):
                    d = signed(w, 8)
                    w = (w - d) >> 8
                    if d:
                        table[(i, j)] = d
            most += 128 * 128 * bytes_
            srcs.append(Bytes(buf, a.size, table))
    if most >= 1 << 22:
        raise Decline("too many 64-bit operands in one linear map", "wide_linear")
    k.fence()
    cols, half = k.temp(32 * n + 64, "columns"), k.temp(32 * n, "columns")
    bytemap(k, cols, 8, n, srcs, [most] * 8, full=True)
    k.config_ld(0)
    k.config_st(0)
    k.mvin(0, acc(0), 1, 1)                                            # the word a shifted load reads past the end
    k.mvout(cols.at(32 * n), acc(0, full=True), 1, 1)
    k.fence()
    linear(cx, half, "i32", 1, 8 * n, [Term(cols, 1, "i32"), Term(At(cols, 3), 1, "i32")])
    k.fence()
    low, high = k.temp(8 * n, "pair"), k.temp(8 * n, "pair")
    move_bytes(k, low, 8, n, half, 32, [("b", 8 * (j // 2) + j % 2) for j in range(8)])
    move_bytes(k, high, 8, n, half, 32, [None, None] + [("b", 8 * (j // 2) + 2 + j % 2) for j in range(6)])
    k.fence()
    bias = most * sum(1 << (8 * j) for j in range(8))
    _add64(cx, dst, 1, n, [(low, 1, False), (high, 1, False)], constant - bias)


def map64(cx, dst, outer, inner, arrays, constant):
    """dst = sum(weight * x) + constant modulo 2^64."""
    k, terms = cx.k, []
    wide = max((abs(signed(a.weight, 64)) for a in arrays), default=0)
    odd = wide // max(1, wide & -wide)
    if odd.bit_length() > 24 and not (outer > 1 and any(a.broadcast for a in arrays)):
        return _mesh64(cx, dst, outer * inner, [a for a in arrays if signed(a.weight, 64)], constant)
    for a in arrays:
        if signed(a.weight, 64):
            b, w = _signed_words(cx, outer, inner, a, 64, 2)
            constant += -w if w < 0 else 0
            terms.append((b, abs(w), a.broadcast))
    if not terms:
        return linear(cx, dst, "i32", 1, 2 * outer * inner, [], _pair(constant))
    n = outer * inner
    tz = min((m & -m).bit_length() - 1 for _, m, _ in terms) // 8      # common whole-byte shift, a byte move
    if tz and max(m for _, m, _ in terms) >> (8 * tz):
        low = constant & ((1 << (8 * tz)) - 1)
        part = k.temp(8 * n, "pair")
        _horner64(cx, part, outer, inner, [(b, m >> (8 * tz), f) for b, m, f in terms], (constant - low) >> (8 * tz))
        k.fence()
        spec = [None] * tz + [("b", j) for j in range(8 - tz)]
        out = k.temp(8 * n, "pair") if low else dst
        move_bytes(k, out, 8, n, part, 8, spec)
        if low:                                                        # the cleared bytes take it without a carry
            k.fence()
            linear(cx, dst, "i32", 1, 2 * n, [Term(out, 1, "i32")], _pair(low))
        return
    _horner64(cx, dst, outer, inner, terms, constant)


def _horner64(cx, dst, outer, inner, terms, constant):
    k, n = cx.k, outer * inner
    if sum(m for _, m, _ in terms) <= CARRY_WEIGHT and max(m for _, m, _ in terms) <= 32:
        return _add64(cx, dst, outer, inner, terms, constant)
    bits = next((b for b in (5, 4, 3, 2, 1) if (1 << b) + len(terms) * ((1 << b) - 1) <= CARRY_WEIGHT), None)
    if bits is None:
        raise Decline("too many 64-bit operands in one linear map", "wide_linear")
    steps = -(-max(m.bit_length() for _, m, _ in terms) // bits)
    prev = None
    for i in range(steps - 1, -1, -1):
        ts = [(b, (m >> (bits * i)) & ((1 << bits) - 1), f) for b, m, f in terms]
        ts = ([(prev, 1 << bits, False)] if prev else []) + [t for t in ts if t[1]]
        out = k.temp(8 * n, "pair") if i else dst
        _add64(cx, out, outer, inner, ts, 0 if i else constant)
        if i:
            k.fence()
        prev = out


def _interval(arrays, constant):
    lo = hi = constant
    for a in arrays:
        b = 8 * a.size
        x, y = (-(1 << (b - 1)), (1 << (b - 1)) - 1) if a.ext == "s" else (0, (1 << b) - 1)
        w = signed(a.weight, 64)
        lo, hi = lo + min(w * x, w * y), hi + max(w * x, w * y)
    return lo, hi


def map_any(cx, dst, out: int, outer, inner, arrays, constant):
    """dst (`out` raw bytes per element) = sum(weight * x) + constant modulo 2^(8*out)."""
    k, n, bits = cx.k, outer * inner, 8 * out
    arrays = [a for a in arrays if signed(a.weight, bits)]
    constant = signed(constant, bits)
    if len(arrays) == 1 and not constant and signed(arrays[0].weight, bits) == 1 and not (arrays[0].broadcast and outer > 1) \
            and arrays[0].size != out:
        a = arrays[0]                                       # a bare extension or truncation
        spec = [("b", j) if j < a.size else ("f", a.size - 1) if a.ext == "s" else None for j in range(out)]
        return move_bytes(k, dst, out, n, a.buf, a.size, spec)
    if out == 4:
        return map32(cx, dst, outer, inner, arrays, constant)
    if out == 8:
        lo, hi = _interval(arrays, constant)
        if lo < I32[0] or hi > I32[1]:
            return map64(cx, dst, outer, inner, arrays, constant)
    t = k.temp(4 * n, "words")
    map32(cx, t, outer, inner, arrays, constant, min(bits, 32))
    k.fence()
    move_bytes(k, dst, out, n, t, 4, [("b", j) if j < 4 else ("f", 3) for j in range(out)])


@lowers("wide_linear")
def _wide_linear(cx, op):
    """attrs: weights, exts ("s"|"u"), constant; operands src0.. of any integer type, dst of any integer type."""
    names = [op.operands[f"src{i}"] for i in range(len(op.attrs["weights"]))]
    d = cx.tensor(op.dst)
    outer, inner, flags = _operands(cx, names)
    arrays = [Array(cx.buf(n), cx.tensor(n).elem, x, w, f)
              for n, x, w, f in zip(names, op.attrs["exts"], op.attrs["weights"], flags)]
    map_any(cx, cx.buf(d.name), d.elem, outer, inner, arrays, op.attrs["constant"])


@lowers("wide_relu")
def _wide_relu(cx, op):
    """dst = max(src, 0) of any integer width, on raw bytes.

    N = 127 * [byte < 0], so N of the top byte tells the sign of the element.  A byte b becomes
    clip(b + 3 N) - N:  b - 0 for a nonnegative element, and 127 - 127 = 0 for a negative one, as b + 381 > 127."""
    k, d = cx.k, cx.tensor(op.dst)
    src, size, n = cx.buf(op.operands["src"]), d.elem, d.size
    sign, part = k.temp(n * size, "sign"), k.temp(n * size, "bytes")
    linear(cx, sign, "i8", 1, n * size, [Term(src, -1)], 0, 1, 127.0)
    k.fence()
    top = lambda w: Bytes(sign, size, {(size - 1, j): w for j in range(size)})
    keep = {(j, j): 1 for j in range(size)}
    bytemap(k, part, size, n, [Bytes(src, size, keep), top(3)])
    k.fence()
    bytemap(k, cx.buf(d.name), size, n, [Bytes(part, size, keep), top(-1)])


# ---- sums and prefix sums over one axis ----------------------------------------------------------
class _Rows:
    """Accumulator tile set of rows of at most 64 words: `rows` rows of `width` words, then one row of `last`."""

    def __init__(self, k, rows, width, last=0):
        self.k, self.rows, self.width, self.last = k, rows, width, last
        self.local = -(-width // DIM) * DIM

    @staticmethod
    def flat(k, n):
        return _Rows(k, n // LANES, LANES, n % LANES)

    def groups(self):
        out = [(i, c, m, self.width) for i, c, m in tiles(self.rows, DIM)]
        return out + ([(self.rows, 1, 1, self.last)] if self.last else [])

    def at(self, row, c):
        return c * self.local + (row // DIM * self.local + row % DIM)

    def load(self, src, base, pitch, add):
        for row, count, m, w in self.groups():
            with self.k.loop(count) as c:
                self.k.mvin(src.at((aff(base) + c * (DIM * pitch) + row * pitch) * 4),
                            acc(self.at(row, c), accumulate=add), w, m, id=0)

    def store(self, dst, base, pitch):
        for row, count, m, w in self.groups():
            with self.k.loop(count) as c:
                for j in range(0, w, DIM):
                    self.k.mvout(dst.at((aff(base) + c * (DIM * pitch) + row * pitch + j) * 4),
                                 acc(self.at(row, c) + j, full=True), min(DIM, w - j), m)


def _layered(k, outer, width, src_pitch, dst_pitch, body, tail=0):
    """body(rows, tail rows, source base, source row pitch, destination base, destination row pitch) over
    accumulator batches covering `outer` rows of `width` words (`tail` words in the partial layer)."""
    grid = outer > 1 and width <= LANES
    k.config_ld(4 * (src_pitch if grid else LANES), id=0)
    k.config_st(4 * (dst_pitch if grid else LANES))
    if grid:
        cap = ACC_ROWS // (-(-width // DIM) * DIM) * DIM
        for first, count, size in tiles(outer, cap):
            with k.loop(count) as b:
                at = b * cap + first
                body(_Rows(k, size, width), _Rows(k, size, tail) if tail else None,
                     at * src_pitch, src_pitch, at * dst_pitch, dst_pitch)
        return
    if tail and width > BATCH:
        raise ValueError("a partial layer needs one accumulator batch")
    with k.loop(outer) as o:
        for first, count, size in tiles(width, BATCH):
            with k.loop(count) as b:
                at = b * BATCH + first
                body(_Rows.flat(k, size), _Rows.flat(k, tail) if tail else None,
                     o * src_pitch + at, LANES, o * dst_pitch + at, LANES)


def _sum_layers(cx, dst, src, outer, count, width, tail):
    """dst[o, i] = sum over l < count of src[o, l * width + i], plus a last layer of only `tail` words."""
    k, whole = cx.k, count * width + tail

    def body(rows, part, s0, sp_, d0, dp):
        rows.load(src, s0, sp_, False)
        if count > 1:
            with k.loop(count - 1) as l:
                k.fence()                            # accumulating loads of the same rows are not ordered
                rows.load(src, aff(s0) + l * width + width, sp_, True)
        if part:
            k.fence()
            part.local = rows.local                  # the resident placement, whatever lanes the tail fills
            part.load(src, aff(s0) + count * width, sp_, True)
        rows.store(dst, d0, dp)
    _layered(k, outer, width, whole, width, body, tail)


def _layer_cost(outer, count, width, tail):
    if outer > 1 and width <= LANES:
        t = -(-outer // DIM) * -(-width // DIM)
        return (count + bool(tail)) * (t + 1) + t
    t = -(-width // (DIM * DIM))
    return outer * ((count + bool(tail)) * (t + 1) + t + 2)


def _fold_plan(outer, r, inner):
    """Extents the summed axis is folded to, ending in 1, by least total commands."""
    limit = (BATCH if outer == 1 else LANES) // inner
    options = [m for m in [1, *(1 << i for i in range(1, 13))] if m == 1 or m <= limit]
    best = {1: (0, [])}

    def solve(x):
        if x not in best:
            cost, m = min((_layer_cost(outer, x // m, m * inner, x % m * inner) + solve(m)[0], m) for m in options if m < x)
            best[x] = (cost, [m] + best[m][1])
        return best[x]
    return solve(r)[1]


def sum_words(cx, dst, src, outer, r, inner):
    """dst[o, i] = sum over r of src[o, r, i] modulo 2^32, contiguous word arrays."""
    if r == 1:
        return linear(cx, dst, "i32", 1, outer * inner, [Term(src, 1, "i32")])
    cur, x, plan = src, r, _fold_plan(outer, r, inner)
    for j, m in enumerate(plan):
        out = dst if j == len(plan) - 1 else cx.k.temp(4 * outer * m * inner, "fold")
        _sum_layers(cx, out, cur, outer, x // m, m * inner, x % m * inner)
        if j < len(plan) - 1:
            cx.k.fence()
        cur, x = out, m


def scan_words(cx, dst, src, outer, r, inner):
    """dst[o, r, i] = sum over s <= r of src[o, s, i] modulo 2^32."""
    k, whole = cx.k, r * inner
    if r == 1:
        return linear(cx, dst, "i32", 1, outer * inner, [Term(src, 1, "i32")])
    grid = outer > 1 and inner <= LANES
    lanes = lambda w: -(-w // DIM)
    running = 2 * r * (-(-outer // DIM) * lanes(inner) if grid else outer * -(-inner // (DIM * DIM)))
    levels = (r - 1).bit_length()
    row = 4 * (-(-outer // DIM) * lanes(whole) if whole <= LANES else outer * -(-whole // (DIM * DIM)))
    if running <= levels * row:                       # the accumulator holds the running sum, stored at every step
        def body(rows, _, s0, sp_, d0, dp):
            rows.load(src, s0, sp_, False)
            rows.store(dst, d0, dp)
            with k.loop(r - 1) as i:
                rows.load(src, aff(s0) + i * inner + inner, sp_, True)
                rows.store(dst, aff(d0) + i * inner + inner, dp)
        return _layered(k, outer, inner, whole, whole, body)
    cur = src                                         # doubling: after step s every value covers 2s predecessors
    bufs = [k.temp(4 * outer * whole, "scan") for _ in range(min(levels - 1, 2))]
    for j in range(levels):
        s, out = (1 << j) * inner, dst if j == levels - 1 else bufs[j % len(bufs)]
        linear(cx, out, "i32", outer, s, [Term(cur, 1, "i32")], pitch=whole)
        linear(cx, At(out, 4 * s), "i32", outer, whole - s, [Term(At(cur, 4 * s), 1, "i32"), Term(cur, 1, "i32")], pitch=whole)
        if j < levels - 1:
            k.fence()
        cur = out


HALVES = [("b", 0), ("b", 1), None, None, ("b", 2), ("b", 3), None, None]
MAX_EXACT = 1 << 15          # 16-bit halves summed exactly below 2^31


def _pairs(cx, dst, src, outer, r, inner, combine, results):
    """A sum or scan of word pairs modulo 2^64: words modulo 2^32 beside exact sums of the low word's halves."""
    k = cx.k
    halves = k.temp(8 * outer * r * inner, "halves")
    move_bytes(k, halves, 8, outer * r * inner, src, 8, HALVES)
    raw, h, up, mid = (k.temp(8 * results, x) for x in ("raw", "half", "carry", "half"))
    k.fence()
    combine(cx, h, halves, outer, r, 2 * inner)
    k.fence()
    combine(cx, raw, src, outer, r, 2 * inner)
    k.fence()
    high = lambda at: [None] * 4 + [("b", at), ("b", at + 1), None, None]
    move_bytes(k, up, 8, results, h, 8, high(2))                       # H0 >> 16 beside H1
    k.fence()
    linear(cx, mid, "i32", 1, 2 * results, [Term(h, 1, "i32"), Term(up, 1, "i32")])
    k.fence()
    carry = k.temp(8 * results, "carry")
    move_bytes(k, carry, 8, results, mid, 8, high(6))                  # (H1 + (H0 >> 16)) >> 16 beside the high word
    k.fence()
    linear(cx, dst, "i32", 1, 2 * results, [Term(raw, 1, "i32"), Term(carry, 1, "i32")])


TOP_SUM = 120                # operands of one carry readout over a sum, see _sum_tops


def _sum_tops(cx, dst, src, outer, r, inner, lanes, ext):
    """Pairs dst[o, i] = sum over r <= TOP_SUM of 64-bit pairs (lanes 2) or of extended int32 words (lanes 1).

    The low words are summed modulo 2^32.  Their true sum is 2^32 K + that word; with top bytes read to within one
    unit each, (sum of tops - top of the result) / 256 is within (r + 1) / 256 < 1/2 of the integer K."""
    k, n, results = cx.k, outer * r * inner * lanes, outer * inner * lanes
    bias = ext == "u" or lanes == 2
    q, t, part, up, plane = (k.temp(b, h) for b, h in ((n, "top"), (4 * results, "tops"), (4 * results, "sum"),
                                                       (results, "carry"), (2 * outer * inner, "carry")))
    linear(cx, q, "i8", 1, n, [Term(src, 1, "i32")], 1 << 31 if bias else 0, 0, 2.0 ** -24)
    k.fence()
    from .window import emit_reduce_sum
    width = inner * lanes
    emit_reduce_sum(cx, q.at(0), (outer, r, width), (r * width, width, 1), {1}, t.at(0))
    k.fence()
    sum_words(cx, part, src, outer, r, width)
    k.fence()
    top = k.temp(results, "top")
    linear(cx, top, "i8", 1, results, [Term(part, 1, "i32")], 1 << 31, 0, 2.0 ** -24)
    k.fence()
    linear(cx, up, "i8", 1, results, [Term(t, 1, "i32"), Term(top, -1)], (128 * r if bias else 0) - 128, 0, 2.0 ** -8)
    k.fence()
    move_bytes(k, plane, 2, outer * inner, up, lanes, [None, ("b", 0)])
    k.fence()
    low = part if lanes == 2 else resize(cx, part, 4, 8, outer * inner, "u")
    linear(cx, dst, "i32", 1, 2 * outer * inner, [Term(low, 1, "i32"), Term(plane, 1)])


def _sum_wide(cx, dst, src, outer, r, inner, lanes, ext):
    """A 64-bit sum in groups of at most TOP_SUM operands, whose partial sums are summed again."""
    k = cx.k
    if r <= TOP_SUM:
        return _sum_tops(cx, dst, src, outer, r, inner, lanes, ext)
    size = TOP_SUM if outer == 1 else next((d for d in range(TOP_SUM, 7, -1) if r % d == 0), None)
    if size is None:                                                   # no equal groups: exact sums of 16-bit halves
        n = outer * r * inner
        return _sum_pairs(cx, dst, src if lanes == 2 else resize(cx, src, 4, 8, n, ext), outer, r, inner)
    groups, rest = divmod(r, size)
    level = k.temp(8 * outer * (groups + bool(rest)) * inner, "level")
    _sum_tops(cx, level, src, outer * groups, size, inner, lanes, ext)
    k.fence()
    if rest:
        _sum_tops(cx, At(level, 8 * groups * inner), At(src, 4 * lanes * groups * size * inner), 1, rest, inner, lanes, ext)
        k.fence()
    _sum_wide(cx, dst, level, outer, groups + bool(rest), inner, 2, "s")


def _sum_pairs(cx, dst, src, outer, r, inner):
    k = cx.k
    if r <= MAX_EXACT:
        return _pairs(cx, dst, src, outer, r, inner, sum_words, outer * inner)
    if outer > 64:
        raise Decline("a 64-bit sum over more than 32768 elements in many rows", "wide_sum")
    parts = -(-r // MAX_EXACT)
    level = k.temp(8 * outer * parts * inner, "level")
    for o in range(outer):
        for first, count, size in tiles(r, MAX_EXACT):
            for c in range(count):
                q = first // MAX_EXACT + c
                _pairs(cx, At(level, 8 * (o * parts + q) * inner), At(src, 8 * (o * r + first + c * MAX_EXACT) * inner),
                       1, size, inner, sum_words, inner)
                k.fence()
    _sum_pairs(cx, dst, level, outer, parts, inner)


def _scan_pairs(cx, dst, src, outer, r, inner):
    if r > MAX_EXACT:
        raise Decline("a 64-bit prefix sum over more than 32768 elements", "wide_scan")
    _pairs(cx, dst, src, outer, r, inner, scan_words, outer * r * inner)


def _to_words(cx, buf, size, ext, n, nw):
    return buf if size == 4 * nw else resize(cx, buf, size, 4 * nw, n, ext)


def _fits(size, ext, count):
    """Every partial sum of `count` operands is an exact int32."""
    return count * ((1 << (8 * size - 1)) if ext == "s" else (1 << (8 * size)) - 1) <= I32[1]


def _finish(cx, dst, out, n, nw, compute):
    """Run compute(word buffer) into dst directly, or through words and a final resize."""
    if out == 4 * nw:
        return compute(dst)
    t = cx.k.temp(4 * nw * n, "words")
    compute(t)
    cx.k.fence()
    move_bytes(cx.k, dst, out, n, t, 4 * nw, [("b", j) if j < 4 * nw else ("f", 4 * nw - 1) for j in range(out)])


@lowers("wide_sum")
def _wide_sum(cx, op):
    """dst = sum of src over `dims` (kept extents in order); attrs: dims, ext."""
    s, d, ext = cx.tensor(op.operands["src"]), cx.tensor(op.dst), op.attrs["ext"]
    dims, runs = set(op.attrs["dims"]), []            # runs of adjacent kept / summed axes
    for i, n in enumerate(s.shape):
        if n == 1:
            continue
        if runs and runs[-1][1] == (i in dims):
            runs[-1][0] *= n
        else:
            runs.append([n, i in dims])
    count = prod(n for n, x in runs if x)
    nw = 2 if d.elem == 8 and not _fits(s.elem, ext, count) else 1

    def compute(out):
        first = nw == 2 and s.elem == 4 and count > 1                  # int32 operands enter a 64-bit sum as they are
        cur = cx.buf(s.name) if first else _to_words(cx, cx.buf(s.name), s.elem, ext, s.size, nw)
        todo = list(runs)
        while True:
            at = max((i for i, x in enumerate(todo) if x[1]), key=lambda i: todo[i][0], default=None)
            if at is None:
                return linear(cx, out, "i32", 1, nw * d.size, [Term(cur, 1, "i32")])
            outer, inner = prod(n for n, _ in todo[:at]), prod(n for n, _ in todo[at + 1:])
            last = sum(x for _, x in todo) == 1
            res = out if last else cx.k.temp(4 * nw * outer * inner, "partial")
            if nw == 1:
                sum_words(cx, res, cur, outer, todo[at][0], inner)
            else:
                _sum_wide(cx, res, cur, outer, todo[at][0], inner, 1 if first else 2, ext if first else "s")
                first = False
            if last:
                return
            cx.k.fence()
            todo.pop(at)
            cur = res
    _finish(cx, cx.buf(d.name), d.elem, d.size, nw, compute)


@lowers("wide_scan")
def _wide_scan(cx, op):
    """dst = inclusive prefix sum of src along `axis`; attrs: axis, ext."""
    s, d, ext, ax = cx.tensor(op.operands["src"]), cx.tensor(op.dst), op.attrs["ext"], op.attrs["axis"]
    outer, r, inner = prod(s.shape[:ax]), s.shape[ax], prod(s.shape[ax + 1:])
    nw = 2 if d.elem == 8 and not _fits(s.elem, ext, r) else 1

    def compute(out):
        x = _to_words(cx, cx.buf(s.name), s.elem, ext, s.size, nw)
        (scan_words if nw == 1 else _scan_pairs)(cx, out, x, outer, r, inner)
    _finish(cx, cx.buf(d.name), d.elem, d.size, nw, compute)
