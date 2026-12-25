"""Functional model of the commands a lowered kernel issues: weight-stationary mesh, DMA, scaled readout.

    run(program_text, inputs) -> [output arrays]

DRAM and local memories start as garbage, so a result which depends on unwritten storage is wrong here too.
Command ordering is not modelled."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gemmini_oot import devir as D, lower  # noqa: E402,F401
from gemmini_oot.driver import parse_program  # noqa: E402
from gemmini_oot.program import INPUT_ROLES  # noqa: E402
from gemmini_oot.registry import lower_program  # noqa: E402

NP = {"f32": np.float32, "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64}


def _f32(bits):
    return np.float32(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


class Machine:
    def __init__(self, kernel):
        rng = np.random.default_rng(1)
        self.base, top = {}, 64
        for b in kernel.args + kernel.temps + [c for c, _ in kernel.consts.values()]:
            self.base[b.name], top = top, (top + b.nbytes + 191) // 64 * 64
        self.mem = rng.integers(-128, 128, top, dtype=np.int8)
        self.sp = rng.integers(-128, 128, (D.SP_ROWS, D.DIM)).astype(np.int64)
        self.acc = rng.integers(-1 << 31, 1 << 31, (D.ACC_ROWS, D.DIM))
        self.ld, self.weights, self.out, self.device, self.relu, self.turn = {}, None, None, 0, False, (0, 0)
        for b, data in kernel.consts.values():
            self.write(b.name, np.frombuffer(data, np.int8))

    def write(self, name, a):
        raw = np.frombuffer(a.tobytes(), np.int8)
        self.mem[self.base[name]:self.base[name] + raw.size] = raw

    def read(self, name, dtype, shape):
        n = int(np.prod(shape)) * NP[dtype]().itemsize
        return np.frombuffer(self.mem[self.base[name]:self.base[name] + n].tobytes(), NP[dtype]).reshape(shape)

    def value(self, a, env):
        if isinstance(a, D.ScalarWord):
            at = self.value(a.ptr, env)
            return int.from_bytes(self.mem[at:at + 4].tobytes(), "little") << 32 | a.low
        return a.const + sum(c * env[v.id] for v, c in a.terms) + (self.base[a.base.name] if a.base else 0)

    def run(self, nodes, env):
        for n in nodes:
            if isinstance(n, D.Loop):
                for i in range(n.var.count):
                    self.run(n.body, {**env, n.var.id: i})
            elif isinstance(n, D.HostCode):
                raise AssertionError("tensor work on the host")
            elif isinstance(n, D.Cmd):
                self.device += 1
                self.step(n.funct, self.value(n.rs1, env), self.value(n.rs2, env))

    def step(self, f, x, y):
        rows, cols, at = y >> 48 & 0xFFFF, y >> 32 & 0xFFFF, y & 0xFFFFFFFF
        row = at & 0x3FFF
        if f == D.F_CONFIG and x & 3 == 0:
            assert x >> 2 & 1, "only the weight-stationary dataflow is modelled"
            self.relu, self.turn = bool(x >> 3 & 1), (x >> 8 & 1, x >> 9 & 1)
        elif f == D.F_CONFIG and x & 3 == 1:
            self.ld[x >> 3 & 3] = (y, x >> 16 & 0xFFFF, x >> 2 & 1, _f32(x >> 32))
        elif f == D.F_CONFIG and x & 3 == 2:
            self.st = (y & 0xFFFFFFFF, x >> 2 & 3, _f32(y >> 32))
        elif f in (D.F_MVIN, D.F_MVIN2, D.F_MVIN3):
            stride, block, shrink, scale = self.ld[(D.F_MVIN, D.F_MVIN2, D.F_MVIN3).index(f)]
            wide = at & D.ACC_BIT and not shrink
            assert cols * (4 if wide else 1) <= D.DMA_BYTES
            for r in range(rows):
                p = x + r * stride
                raw = self.mem[p:p + cols * (4 if wide else 1)]
                v = np.zeros(cols, np.int64) if x == 0 else np.frombuffer(raw.tobytes(), np.int32 if wide else np.int8).astype(np.int64)
                if not at & D.ACC_BIT and scale != 1:
                    v = np.clip(np.rint(v.astype(np.float32) * scale), -128, 127).astype(np.int64)
                for j in range(0, cols, D.DIM):
                    part, to = v[j:j + D.DIM], row + r + j // D.DIM * block
                    if at & D.ACC_BIT:
                        self.put(to, part, at & D.ACCUMULATE_BIT)
                    else:
                        self.sp[to, :part.size] = part
        elif f == D.F_MVOUT:
            stride, act, scale = self.st
            for r in range(rows):
                p = x + r * stride
                if not at & D.ACC_BIT:
                    v = self.sp[row + r, :cols].astype(np.int8)
                elif at & D.FULL_BIT:
                    v = self.acc[row + r, :cols].astype(np.int32)
                else:
                    v = np.maximum(self.acc[row + r, :cols], 0) if act == 1 else self.acc[row + r, :cols]
                    v = np.clip(np.rint(v.astype(np.float32) * scale), -128, 127).astype(np.int8)
                raw = np.frombuffer(v.tobytes(), np.int8)
                self.mem[p:p + raw.size] = raw
        elif f == D.F_PRELOAD:
            br, bc, b = x >> 48 & 0xFFFF, x >> 32 & 0xFFFF, x & 0xFFFFFFFF
            if b != D.GARBAGE:
                self.weights = np.zeros((D.DIM, D.DIM), np.int64)
                self.weights[:br, :bc] = self.sp[b:b + br, :bc]
                self.weights = self.weights.T if self.turn[1] else self.weights
            self.out = (at, rows, cols)
        elif f in (D.F_COMPUTE_PRE, D.F_COMPUTE_ACC):
            r, c, a = x >> 48 & 0xFFFF, x >> 32 & 0xFFFF, x & 0xFFFFFFFF
            to, orows, ocols = self.out
            left = self.sp[a:a + r, :c].T if self.turn[0] else self.sp[a:a + r, :c]
            v = left @ self.weights[:left.shape[1], :ocols]
            if at != D.GARBAGE:
                v = v + self.sp[at:at + r, :ocols]
            for i in range(orows):
                if to & D.ACC_BIT:
                    self.put((to & 0x3FFF) + i, v[i], to & D.ACCUMULATE_BIT)
                else:
                    self.sp[to + i, :ocols] = np.clip(v[i], 0 if self.relu else -128, 127)
        else:
            assert f in (D.F_FLUSH, D.F_CONFIG), f

    def put(self, row, v, add):
        v = v + (self.acc[row, :v.size] if add else 0)
        self.acc[row, :v.size] = (v + (1 << 31)) % (1 << 32) - (1 << 31)


def run(text, inputs):
    cx = lower_program(parse_program(text))
    m, p = Machine(cx.k), cx.p
    names = [n for n, t in p.tensors.items() if t.role in INPUT_ROLES and t.data is None]
    for n, a in zip(names, inputs, strict=True):
        assert (p.tensors[n].shape, NP[p.tensors[n].dtype]) == (a.shape, a.dtype.type)
        m.write(n, a)
    m.run(cx.k.body, {})
    assert m.device, "no device command"
    return [m.read(n, p.tensors[n].dtype, p.tensors[n].shape) for n in p.outputs]
