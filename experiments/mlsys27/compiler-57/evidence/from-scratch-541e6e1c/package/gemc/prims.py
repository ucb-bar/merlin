"""Exact device primitives over two-dimensional DRAM views.

Every primitive reads and writes DRAM and keeps nothing resident for its caller, so primitives compose by
naming buffers. `Prims` separates a DRAM write from a later read of the same buffer with a fence, and an
overlapping load after a load likewise (the reservation station orders neither).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import isa
from .isa import ACC, ACCUMULATE, DIM, FULL_ROW
from .kir import Expr, Kernel

SIZE = {"i8": 1, "i32": 4}


@dataclass(frozen=True)
class View:
    """rows x cols elements of `dtype` (i8 or i32); consecutive rows are `stride` bytes apart (0 repeats)."""
    base: Expr
    rows: int
    cols: int
    stride: int
    dtype: str = "i8"

    def at(self, r=0, c=0):
        return self.base + r * self.stride + c * SIZE[self.dtype]

    def bytes(self):
        return replace(self, cols=self.cols * SIZE[self.dtype], dtype="i8")

    def sub(self, r0, rows, c0=0, cols=None):
        return replace(self, base=self.at(Expr.of(r0), Expr.of(c0)), rows=rows, cols=self.cols if cols is None else cols)


def _split_weights(w: np.ndarray):
    """Additive int8 planes of an integer weight matrix."""
    w = np.asarray(w, dtype=np.int64)
    planes = []
    while True:
        p = np.clip(w, -128, 127)
        planes.append(p.astype(np.int8))
        w = w - p
        if not w.any():
            return planes


class Prims:
    def __init__(self, k: Kernel):
        self.k = k
        self._dirty = False

    # ---- buffers ------------------------------------------------------------------------------------------
    def temp(self, rows, cols, dtype="i8", tag="tmp"):
        stride = cols * SIZE[dtype]
        return View(self.k.temp(rows * stride, tag), rows, cols, stride, dtype)

    def const(self, a: np.ndarray):
        """A literal int8 / int32 matrix (row major, dense)."""
        a = np.ascontiguousarray(a)
        dt = {"int8": "i8", "int32": "i32"}[a.dtype.name]
        return View(self.k.constant(a.tobytes()), a.shape[0], a.shape[1], a.shape[1] * SIZE[dt], dt)

    def splat(self, value, rows, cols, dtype="i32"):
        """A constant matrix whose rows all read the same literal row; loads span at most 64 bytes."""
        n = min(cols, 64 // SIZE[dtype])
        t = {"i8": np.int8, "i32": np.int32}[dtype]
        lit = np.full((1, n), ((int(value) + (1 << (8 * SIZE[dtype] - 1))) % (1 << (8 * SIZE[dtype])))
                      - (1 << (8 * SIZE[dtype] - 1)), dtype=t)
        return Splat(self.k.constant(lit.tobytes()), rows, cols, 0, dtype)

    def sync(self):
        """Complete outstanding DRAM writes before the next primitive reads."""
        if self._dirty:
            self.k.fence()
            self._dirty = False

    # ---- movement -----------------------------------------------------------------------------------------
    def copy(self, dst: View, src: View):
        """dst[r, c] = src[r, c], bit exact, for any storage type and any nonnegative source stride."""
        k, d, s = self.k, dst.bytes(), src.bytes()
        assert (d.rows, d.cols) == (s.rows, s.cols), (d, s)
        self.sync()
        k.config_ld(s.stride)
        k.config_st(d.stride)
        for r, nr in k.tiles(d.rows, DIM):
            for c, nc in k.tiles(d.cols, isa.MAX_LOAD_BYTES):
                k.mvin(s.at(r, c), 0, nr, nc)
                for c2, n2 in k.tiles(nc, DIM):
                    k.mvout(d.at(r, c + c2), c2, nr, n2)
        self._dirty = True

    def fill(self, dst: View, value: int):
        """Every element of dst is the literal `value` (its storage bits)."""
        self.copy(dst, self.splat(value, dst.rows, dst.cols, dst.dtype))

    # ---- accumulation -------------------------------------------------------------------------------------
    def accumulate(self, dst: View, terms, act=0, scale_bits=isa.ONE):
        """dst = readout(sum of terms), wrapping in int32; terms are i8 or i32 views, broadcast rows by stride 0.

        An i32 dst receives the raw accumulator. An i8 dst receives sat8(rne(relu?(acc) * scale)).
        """
        k = self.k
        self.sync()
        full = dst.dtype == "i32"
        for i, dt in enumerate(("i8", "i32")):
            strides = {t.stride for t in terms if t.dtype == dt}
            if len(strides) == 1:
                k.config_ld(strides.pop(), state=i, shrink=int(dt == "i8"))
        many = {dt: len({t.stride for t in terms if t.dtype == dt}) > 1 for dt in SIZE}
        k.config_st(dst.stride, scale_bits=scale_bits, act=act)
        # 32 accumulator tiles per batch: every load of one term completes before the next term overlaps it
        for r, nr in k.tiles(dst.rows, 8 * DIM):
            for c, nc in k.tiles(dst.cols, 4 * DIM):
                for n, t in enumerate(terms):
                    if n:
                        k.fence()
                    state = 0 if t.dtype == "i8" else 1
                    if many[t.dtype]:
                        k.config_ld(t.stride, state=state, shrink=int(t.dtype == "i8"))
                    for r2, n2 in k.tiles(nr, DIM):
                        for c2, m2 in k.tiles(nc, DIM):
                            k.mvin(t.at(r + r2, c + c2), self._acc(r2, c2, nr, bool(n)), n2, m2, state)
                for r2, n2 in k.tiles(nr, DIM):
                    for c2, m2 in k.tiles(nc, DIM):
                        k.mvout(dst.at(r + r2, c + c2), self._acc(r2, c2, nr, False, full), n2, m2)
        self._dirty = True

    @staticmethod
    def _acc(r, c, nr, accumulate=False, full=False):
        """Accumulator address of tile (r, c) in a batch of nr rows; columns of 16 are stacked."""
        rows = -(-nr // DIM) * DIM
        return Expr(ACC | (ACCUMULATE if accumulate else 0) | (FULL_ROW if full else 0)) + r + (c * (rows // DIM))

    # ---- contraction --------------------------------------------------------------------------------------
    def matmul(self, dst: View, products, seeds=(), act=0, scale_bits=isa.ONE):
        """dst = readout(sum(seeds) + sum(A @ B for (A, B) in products)), exact modulo 2**32.

        A and B are int8 views. Each compute reduces over at most 16 products, so a mesh partial sum is at
        most 16 * 2**14 = 2**18 for every int8 operand and never reaches the 20-bit mesh limit.
        """
        k = self.k
        self.sync()
        M, N, full = dst.rows, dst.cols, dst.dtype == "i32"
        KB = 128  # rows of B held per block; A block is MB x KB
        MB, NB = 64, 64
        k.config_ex()
        k.config_st(dst.stride, scale_bits=scale_bits, act=act)
        for n0, nn in k.tiles(N, NB):
            for m0, nm in k.tiles(M, MB):
                for i, s in enumerate(seeds):
                    if i:
                        k.fence()
                    k.config_ld(s.stride, state=2, shrink=int(s.dtype == "i8"))
                    for r, nr in k.tiles(nm, DIM):
                        for c, nc in k.tiles(nn, DIM):
                            k.mvin(s.at(m0 + r, n0 + c), self._acc(r, c, nm, bool(i)), nr, nc, 2)
                first = not seeds
                for A, B in products:
                    K = A.cols
                    assert B.rows == K and A.rows in (M,) and B.cols == N, (A, B, dst)
                    k.config_ld(A.stride, state=0)
                    k.config_ld(B.stride, state=1, block_stride=KB)
                    blocks = [(0, min(K, KB))] if first else []
                    done = blocks[0][1] if first else 0
                    for k0, nk in blocks:
                        self._block(A, B, m0, nm, n0, nn, Expr(k0), nk, KB, True)
                    if K > done:
                        rest = K - done
                        for k0, nk in k.tiles(rest, KB):
                            self._block(A, B, m0, nm, n0, nn, k0 + done, nk, KB, False)
                    first = False
                for r, nr in k.tiles(nm, DIM):
                    for c, nc in k.tiles(nn, DIM):
                        k.mvout(dst.at(m0 + r, n0 + c), self._acc(r, c, nm, False, full), nr, nc)
        self._dirty = True

    def _block(self, A, B, m0, nm, n0, nn, k0, nk, KB, fresh):
        """One MB x KB x NB block: load B and A, then compute every tile (weight stationary)."""
        k = self.k
        a_base, b_base = 0, isa.SPAD_ROWS // 2
        for kk, n1 in k.tiles(nk, DIM):
            k.mvin(B.at(k0 + kk, n0), Expr(b_base) + kk, n1, nn, 1)
        for r, nr in k.tiles(nm, DIM):
            for kk, n1 in k.tiles(nk, 4 * DIM):
                k.mvin(A.at(m0 + r, k0 + kk), Expr(a_base) + r * (KB // DIM) + kk, nr, n1, 0)
        for c, nc in k.tiles(nn, DIM):
            def step(kk, n1, accumulate):
                for r, nr in k.tiles(nm, DIM):
                    k.preload(Expr(b_base) + c * (KB // DIM) + kk, self._acc(r, c, nm, accumulate), n1, nc, nr, nc)
                    k.compute(Expr(a_base) + r * (KB // DIM) + kk, nr, n1)
            if fresh:
                step(Expr(0), min(nk, DIM), False)
                if nk > DIM:
                    for kk, n1 in k.tiles(nk - DIM, DIM):
                        step(kk + DIM, n1, True)
            else:
                for kk, n1 in k.tiles(nk, DIM):
                    step(kk, n1, True)

    # ---- derived ------------------------------------------------------------------------------------------
    def linear(self, dst: View, src: View, weights: np.ndarray, bias=None, act=0, scale_bits=isa.ONE):
        """dst[r] = readout(src[r] @ weights + bias): a literal integer map applied to every row.

        src rows hold int8 features; weights may exceed int8 (additive planes are accumulated).
        """
        w = np.asarray(weights)
        assert w.shape == (src.cols, dst.cols), (w.shape, src, dst)
        prods = [(src, self.const(p)) for p in _split_weights(w)]
        seeds = []
        if bias is not None and np.any(bias):
            b = np.asarray(bias, dtype=np.int64)
            row = np.ascontiguousarray(((b + 2**31) % 2**32 - 2**31).astype(np.int32)).reshape(1, -1)
            seeds = [View(self.k.constant(row.tobytes()), src.rows, dst.cols, 0, "i32")]
        self.matmul(dst, prods, seeds, act, scale_bits)

    def remap(self, dst: View, src: View, source_byte):
        """dst.bytes[r, j] = src.bytes[r, source_byte[j]] (or 0 where source_byte[j] is None), 16-row blocks.

        A 0/1 selection matrix on the mesh; the pattern repeats per `len(source_byte)` destination bytes and
        `period` source bytes, given by the ratio of the views' widths.
        """
        d, s = dst.bytes(), src.bytes()
        n = len(source_byte)
        assert d.cols % n == 0
        reps = d.cols // n
        per = s.cols // reps
        assert s.cols == per * reps
        w = np.zeros((per, n), np.int8)
        for j, b in enumerate(source_byte):
            if b is not None:
                w[b, j] = 1
        W = self.const(w)
        if reps == 1:
            self.matmul(d, [(s, W)])
        elif d.stride == d.cols and s.stride == s.cols:  # dense: the repetition is more rows
            self.matmul(View(d.base, d.rows * reps, n, n), [(View(s.base, s.rows * reps, per, per), W)])
        else:
            self.sync()
            with self.k.loop(reps) as q:
                self.matmul(View(d.base + q * n, d.rows, n, d.stride),
                            [(View(s.base + q * per, s.rows, per, s.stride), W)])
                self._dirty = False
            self._dirty = True

    def wrap8(self, dst: View, src: View):
        """dst (i8) = low byte of src (i32): two's-complement truncation, by selecting the stored low byte."""
        assert dst.dtype == "i8" and src.dtype == "i32"
        e = min(DIM, src.cols)
        if src.cols % e == 0:
            self.remap(dst, src, [4 * j for j in range(e)])
        else:
            q = src.cols // e * e
            self.remap(dst.sub(0, dst.rows, 0, q), src.sub(0, src.rows, 0, q), [4 * j for j in range(e)])
            self.remap(dst.sub(0, dst.rows, q, src.cols - q), src.sub(0, src.rows, q, src.cols - q),
                       [4 * j for j in range(src.cols - q)])

    def transpose(self, dst: View, src: View):
        """dst[j, i] = src[i, j] for int8 elements, through the mesh's operand transposer."""
        assert dst.dtype == src.dtype == "i8" and (dst.rows, dst.cols) == (src.cols, src.rows)
        k = self.k
        self.sync()
        eye = self.const(np.eye(DIM, dtype=np.int8))
        ident = isa.SPAD_ROWS // 2
        k.config_ex(a_transpose=1)
        k.config_ld(DIM, state=1)
        k.mvin(eye.base, ident, DIM, DIM, 1)
        k.config_ld(src.stride)
        k.config_st(dst.stride)
        for i, ni in k.tiles(src.rows, DIM):
            for j, nj in k.tiles(src.cols, DIM):
                k.mvin(src.at(i, j), 0, ni, nj)
                k.preload(Expr(ident), Expr(ACC), DIM, DIM, nj, ni)
                k.compute(Expr(0), nj, ni)  # extents of the operand after transposition
                k.mvout(dst.at(j, i), Expr(ACC), nj, ni)
        k.config_ex()
        self._dirty = True


class Splat(View):
    """A view whose every row and every 64-byte span reads the same literal bytes."""

    def at(self, r=0, c=0):
        return self.base

    def bytes(self):
        return Splat(self.base, self.rows, self.cols * SIZE[self.dtype], 0, "i8")

    def sub(self, r0, rows, c0=0, cols=None):
        return Splat(self.base, rows, self.cols if cols is None else cols, 0, self.dtype)
