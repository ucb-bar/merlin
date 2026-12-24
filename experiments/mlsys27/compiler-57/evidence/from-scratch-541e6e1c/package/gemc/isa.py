"""RoCC command encodings (fields from the RTL register layouts, functs from the RTL decode table)."""
from __future__ import annotations

import struct

DIM = 16
SPAD_ROWS = 4 * 4096
ACC_ROWS = 2 * 512
MAX_LOAD_BYTES = 64  # one scratchpad load spans up to four 16-byte blocks
MESH_BITS = 20

CONFIG, MVIN2, MVIN, MVOUT, COMPUTE_PRELOADED, COMPUTE_ACCUMULATE, PRELOAD, FLUSH, MVIN3 = 0, 1, 2, 3, 4, 5, 6, 7, 14
LOAD_FUNCT = {0: MVIN, 1: MVIN2, 2: MVIN3}

ACC = 1 << 31
ACCUMULATE = 1 << 30
FULL_ROW = 1 << 29
GARBAGE = 0xFFFFFFFF

WS, OS = 1, 0


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


ONE = f32_bits(1.0)


def config_ex(dataflow=WS, act=0, a_stride=1, c_stride=1, a_transpose=0, b_transpose=0, shift=0):
    rs1 = (ONE << 32) | (a_stride << 16) | (b_transpose << 9) | (a_transpose << 8) | (act << 3) | (dataflow << 2)
    return rs1, (c_stride << 48) | shift


def config_ld(state=0, shrink=0, scale_bits=ONE, block_stride=DIM, repeats=1):
    """rs1 of a load configuration; rs2 is the DRAM row stride in bytes."""
    return (scale_bits << 32) | (block_stride << 16) | (repeats << 8) | (state << 3) | (shrink << 2) | 1


def config_st(act=0, pool=None):
    """rs1 of a store configuration; rs2 is (scale_bits << 32) | row stride in bytes.

    pool = dict(size, stride, out_dim, porows, pocols, orows, ocols, upad, lpad).
    """
    rs1 = (act << 2) | 2
    if pool:
        rs1 |= (pool["stride"] << 4) | (pool["size"] << 6) | (pool["upad"] << 8) | (pool["lpad"] << 10)
        rs1 |= (pool["out_dim"] << 24) | (pool["porows"] << 32) | (pool["pocols"] << 40)
        rs1 |= (pool["orows"] << 48) | (pool["ocols"] << 56)
    return rs1


def local(addr, rows, cols):
    return (rows << 48) | (cols << 32) | addr
