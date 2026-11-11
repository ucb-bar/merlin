#!/usr/bin/env python3
"""Generate one immutable-weight phase of the M64-padded pretrained SmolVLA gate."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream

INPUT_BASE = 0x1000
INPUT_M_BLOCK_BYTES = 23 * 2048
WEIGHT_BASE = 0x18000
WEIGHT_N_TILE_BYTES = 23 * 1024
OUTPUT_BASE = 0xB9000
OUTPUT_M_BLOCK_BYTES = 64 * 2048
PHASE_N_TILES = (28, 28, 8)
PHASE_FIRST_N_TILE = (0, 28, 56)


def generate(phase: int, timed: bool = True) -> str:
    if phase not in (0, 1, 2):
        raise ValueError("gate has three immutable-weight phases")
    s = Stream(35)
    if not timed:
        s.delay = lambda _cycles: None
    s.lines[0] = f"// SmolVLA gate phase {phase}: M64 padded, N{PHASE_N_TILES[phase] * 32}, K720, zero DMA/DRAM."

    def address(register: int, byte: int) -> None:
        if byte % 4:
            raise ValueError("VMEM address must be word aligned")
        word = byte // 4
        upper = (word + 2048) // 4096
        low = word - upper * 4096
        s.op("upper", f'kind = "lui", dst = {register} : i32, immediate = {upper} : i32')
        if low:
            s.addi(register, register, low)

    def output_group() -> None:
        s.delay(96)
        for unit, acc_slot, dst in ((0, 0, 6), (0, 1, 8), (1, 0, 26), (1, 1, 28)):
            s.op(
                "mxu_pop",
                f'format = "bf16", unit = {unit} : i32, dst = {dst} : i32, slot = {acc_slot} : i32, scale_reg = 0 : i32',
            )
            s.delay(35)
        for lhs, dst in ((6, 12), (8, 14), (26, 30), (28, 32)):
            s.op("vpu_binary", f'kind = "mul", dst = {dst} : i32, lhs = {lhs} : i32, rhs = 20 : i32')
            s.delay(65)
        for register in (12, 13, 14, 15, 30, 31, 32, 33):
            s.op("vstore", f'src = {register} : i32, base = 11 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(11, 11, 256)

    s.op("csr", 'kind = "rrs", dst = 24 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 25 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 20 : i32, immediate = 14208 : i32')

    for m_block in (0, 1):
        for n_local in range(0, PHASE_N_TILES[phase], 4):
            address(6, INPUT_BASE + m_block * INPUT_M_BLOCK_BYTES)
            for offset, register in enumerate((7, 8, 9, 10)):
                address(register, WEIGHT_BASE + (n_local + offset) * WEIGHT_N_TILE_BYTES)
            n_global = PHASE_FIRST_N_TILE[phase] + n_local
            address(11, OUTPUT_BASE + m_block * OUTPUT_M_BLOCK_BYTES + n_global * 2048)
            for panel in range(23):
                for register in (0, 1):
                    s.op("vload", f'dst = {register} : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
                    s.delay(35)
                    s.addi(6, 6, 256)
                s.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
                for base, register, slot in ((7, 4, 0), (8, 5, 1)):
                    s.op("vload", f'dst = {register} : i32, base = {base} : i32, offset = 0 : i32, format = "raw"')
                    s.delay(35)
                    s.addi(base, base, 256)
                    s.op(
                        "mxu_push", f'kind = "weight_fp8", unit = 0 : i32, src = {register} : i32, slot = {slot} : i32'
                    )
                s.op(
                    "mxu_matmul",
                    f"unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, "
                    f"accumulate = {'true' if panel else 'false'}",
                )
                s.op("vload", 'dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
                s.delay(35)
                s.addi(9, 9, 256)
                s.op("mxu_push", 'kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32')
                s.op(
                    "mxu_matmul",
                    f"unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, "
                    f"accumulate = {'true' if panel else 'false'}",
                )
                s.op("vload", 'dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"')
                s.delay(35)
                s.addi(10, 10, 256)
                s.op("mxu_push", 'kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32')
                s.op(
                    "mxu_matmul",
                    f"unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, "
                    f"accumulate = {'true' if panel else 'false'}",
                )
                s.delay(32)
                s.op(
                    "mxu_matmul",
                    f"unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, "
                    f"accumulate = {'true' if panel else 'false'}",
                )
            output_group()

    s.op("csr", 'kind = "rrs", dst = 26 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("csr", 'kind = "rrs", dst = 27 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("alu_reg", 'kind = "sub", dst = 28 : i32, lhs = 27 : i32, rhs = 24 : i32')
    s.op("alu_reg", 'kind = "sub", dst = 29 : i32, lhs = 26 : i32, rhs = 25 : i32')
    s.op("csr", 'kind = "rrw", dst = 0 : i32, source = 28 : i32, address = 3088 : i32')
    s.op("csr", 'kind = "rrw", dst = 0 : i32, source = 29 : i32, address = 3089 : i32')
    s.op("trap", 'kind = "ecall"')
    return s.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--untimed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    args.out.write_text(generate(args.phase, timed=not args.untimed))


if __name__ == "__main__":
    main()
