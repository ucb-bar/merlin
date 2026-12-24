"""Byte-plane circuits (planes.py) on the device, in tiles of up to 256 elements held as rows of 16 lanes.

Operand bytes are split into planes, and result planes joined into words, by mesh passes against 0/1 matrices, so every
DMA transfer is an aligned byte row: no int32 word is ever loaded from or stored to a shifted address.  Between them
each circuit node is an accumulator set: accumulating loads, then one readout.  Nodes of equal depth share fences.
"""
from __future__ import annotations

import struct

import numpy as np

from ..devir import DIM, acc, sp
from ..planes import Plane
from ..promote import by_position
from ..registry import lowers

TILE = DIM * DIM
SETS = 1024 // DIM               # accumulator sets of one tile
SPLIT, JOIN, JOINED = 64, 64 + TILE, 64 + 2 * TILE       # scratchpad rows; the operand occupies rows 0..63


def _matrix(entry) -> bytes:
    return bytes(int(entry(r, c)) for r in range(DIM) for c in range(DIM))


def _weights(k, split):
    """Row block 4 g + j of each family concerns elements 4 g .. 4 g + 3 and byte j of their words."""
    k.config_ld(DIM, id=1)
    for g in range(4):
        for j in range(4):
            if split:
                k.mvin(k.const(_matrix(lambda r, c: c - 4 * g in range(4) and r == 4 * (c - 4 * g) + j)).at(),
                       sp(SPLIT + DIM * (4 * g + j)), DIM, DIM, id=1)
            k.mvin(k.const(_matrix(lambda r, c: r - 4 * g in range(4) and c == 4 * (r - 4 * g) + j)).at(),
                   sp(JOIN + DIM * (4 * g + j)), DIM, DIM, id=1)


class _Tile:
    def __init__(self, k, rows, temps):
        self.k, self.rows, self.temps = k, rows, temps
        self.free = list(temps)                   # plane buffers without a live plane
        self.at: dict = {}                        # plane id -> buffer
        self.states: dict = {}

    def buffer(self, plane):
        if not self.free:
            self.temps.append(self.k.temp(TILE, "pl"))
            self.free.append(self.temps[-1])
        self.at[plane] = self.free.pop()
        return self.at[plane]

    def ld(self, id, *config):
        if self.states.get(id) != config:
            self.states[id] = config
            stride, shrink, scale = config
            self.k.config_ld(stride, scale=scale, shrink=shrink, id=id)

    def st(self, *config):
        if self.states.get("st") != config:
            self.states["st"] = config
            stride, relu, scale = config
            self.k.config_st(stride, act=int(relu), scale=scale)

    def literal(self, v, laddr):
        """Every lane of `laddr` (a first accumulator write) = v."""
        narrow = -128 <= v <= 127
        self.ld(2, 0, narrow, 1.0)
        data = struct.pack("b" if narrow else "<i", v) * (64 if narrow else DIM)
        self.k.mvin(self.k.const(data).at(), laddr, DIM, self.rows, id=2)

    # ---- operand and result --------------------------------------------------------------------------
    def split(self, src, count, width, planes):
        """The bytes of `count` elements at src become the planes; lanes past the end hold arbitrary bytes."""
        k, (full, rest) = self.k, divmod(count, DIM)
        self.ld(1, DIM * width, False, 1.0)
        if full:
            k.mvin(src, sp(0), DIM * width, full, id=1)
        if rest:
            k.mvin(src + DIM * width * full, sp(full), rest * width, 1, id=1)
        self.st(DIM, False, 1.0)
        if width == 1:
            k.mvout(self.buffer(planes[0].id).at(), sp(0), DIM, self.rows)
        else:
            for j, p in enumerate(planes):
                for g in range(4):
                    k.preload(sp(SPLIT + DIM * (4 * g + j)), acc(DIM * j, g > 0), DIM, DIM, DIM, self.rows)
                    k.compute(sp(DIM * g), DIM, self.rows)
                k.mvout(self.buffer(p.id).at(), acc(DIM * j), DIM, self.rows)
        k.fence()

    def join(self, planes, dst, count):
        k, (full, rest) = self.k, divmod(count, DIM)
        for j, p in enumerate(planes):
            row = sp(JOINED + DIM * j)
            if isinstance(p, Plane):
                self.ld(1, DIM, False, 1.0)
                k.mvin(self.at[p.id].at(), row, DIM, self.rows, id=1)
            else:
                self.ld(2, 0, False, 1.0)
                k.mvin(k.const(struct.pack("b", p) * 64).at(), row, DIM, self.rows, id=2)
        self.st(64, False, 1.0)
        for g in range(4):
            for j in range(4):
                k.preload(sp(JOIN + DIM * (4 * g + j)), acc(DIM * g, j > 0), DIM, DIM, DIM, self.rows)
                k.compute(sp(JOINED + DIM * j), DIM, self.rows)
            if full:
                k.mvout(dst + DIM * g, acc(DIM * g), DIM, full)
            if rest > 4 * g:
                k.mvout(dst + 64 * full + DIM * g, acc(DIM * g + full), 4 * min(4, rest - 4 * g), 1)
        k.fence()

    # ---- circuit -------------------------------------------------------------------------------------
    def nodes(self, batch):
        """Independent nodes, one accumulator set each.  Loads into one set are ordered by fences."""
        k = self.k
        for s, n in enumerate(batch):
            if n.bias:
                self.literal(n.bias, acc(DIM * s))
        queues = [([None] if n.bias else []) + list(n.loads) for n in batch]
        for i in range(max(map(len, queues))):
            turn = [(q[i][1] / q[i][0].amp, s, q[i][0]) for s, q in enumerate(queues) if i < len(q) and q[i]]
            for scale, s, plane in sorted(turn, key=lambda t: t[:2]):
                self.ld(0, DIM, True, scale)
                k.mvin(self.at[plane.id].at(), acc(DIM * s, i > 0), DIM, self.rows, id=0)
            if any(len(q) > i + 1 for q in queues):
                k.fence()
        for relu, scale, s in sorted((n.relu, n.scale, s) for s, n in enumerate(batch)):
            self.st(DIM, relu, scale)
            k.mvout(self.buffer(batch[s].out.id).at(), acc(DIM * s), DIM, self.rows)
        k.fence()

    def run(self, nodes, keep):
        """All nodes in batches of equal depth; a plane's buffer is reused after its last reader's batch."""
        depth: dict = {}
        for n in nodes:
            depth[n.out.id] = 1 + max(depth.get(x.id, 0) for x, _ in n.loads)
        order = sorted(nodes, key=lambda n: depth[n.out.id])
        batches = []
        for n in order:
            if not batches or len(batches[-1]) == SETS or depth[batches[-1][0].out.id] != depth[n.out.id]:
                batches.append([])
            batches[-1].append(n)
        last = {x.id: i for i, b in enumerate(batches) for n in b for x, _ in n.loads}
        for i, b in enumerate(batches):
            self.nodes(b)
            for p in [p for p in self.at if p not in keep and last.get(p, -1) <= i]:
                self.free.append(self.at.pop(p))


def _runs(which):
    """(first element, tiles, arm of each element of a tile) of runs of equal tiles."""
    out = []
    for at in range(0, len(which), TILE):
        arm = tuple(int(a) for a in which[at:at + TILE])
        if out and out[-1][2] == arm:
            out[-1][1] += 1
        else:
            out.append([at, 1, arm])
    return out


@lowers("promoted_map")
def _promoted_map(cx, op):
    c, arms = op.attrs["circuit"], op.attrs["arms"]
    source, n = cx.tensor(op.operands["src"]), cx.tensor(op.dst).size
    if n < 1:
        return
    k, src, dst, width = cx.k, cx.buf(op.operands["src"]), cx.buf(op.dst), source.elem
    k.hoist_fields = True
    _weights(k, split=width == 4)
    k.fence()
    which = np.zeros(n, int) if op.attrs["which"] is None else op.attrs["which"]
    temps, operand = [], tuple(c.inputs)
    flags, chosen = by_position(c, arms) if which.any() else ((), arms[0])
    for start, trips, arm in _runs(which):
        mixed = len(set(arm)) > 1
        planes = chosen if mixed else arms[arm[0]]
        keep = {p.id for p in planes if isinstance(p, Plane)} | {f.id for f in flags}
        with k.loop(trips) as i:
            at = i * TILE + start
            t = _Tile(k, -(-len(arm) // DIM), temps)
            if mixed:
                for a, f in enumerate(flags):
                    t.at[f.id] = k.const(bytes(127 * int(x == a) for x in arm).ljust(TILE, b"\0"))
            t.split(src.at(at * width), len(arm), width, operand)
            t.run(c.live(planes), keep)
            t.join(planes, dst.at(at * 4), len(arm))
