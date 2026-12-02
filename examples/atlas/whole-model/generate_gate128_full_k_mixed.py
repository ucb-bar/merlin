#!/usr/bin/env python3
"""Generate four distinct-N K720 gate tiles using both MXUs and one VPU pack."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream


def generate(k_panels: int) -> str:
    if k_panels not in (2, 23):
        raise ValueError("milestones are K64 and padded K720")
    s = Stream(35)
    s.lines[0] = "// Source-derived gate M32/N128, MXU0+MXU1, one runtime pack/K32, no DMA."
    s.op("csr", 'kind = "rrs", dst = 24 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 25 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 20 : i32, immediate = 14208 : i32')
    s.addi(6, 0, 1024)
    s.op("upper", 'kind = "lui", dst = 7 : i32, immediate = 3 : i32')
    s.addi(7, 7, 512)
    s.op("upper", 'kind = "lui", dst = 8 : i32, immediate = 5 : i32')
    s.addi(8, 8, -1792)
    s.op("upper", 'kind = "lui", dst = 9 : i32, immediate = 6 : i32')
    s.op("upper", 'kind = "lui", dst = 10 : i32, immediate = 7 : i32')
    s.addi(10, 10, 1792)
    s.op("upper", 'kind = "lui", dst = 11 : i32, immediate = 9 : i32')
    s.addi(11, 11, -512)  # outputs 0x23800

    for panel in range(k_panels):
        for register in (0, 1):
            s.op("vload", f'dst = {register} : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(6, 6, 256)
        s.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        for base, register, unit, slot in ((7, 4, 0, 0), (8, 5, 0, 1)):
            s.op("vload", f'dst = {register} : i32, base = {base} : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(base, base, 256)
            s.op("mxu_push", f'kind = "weight_fp8", unit = {unit} : i32, src = {register} : i32, slot = {slot} : i32')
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
    parser.add_argument("--k-panels", type=int, required=True, choices=(2, 23))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    args.out.write_text(generate(args.k_panels))


if __name__ == "__main__":
    main()
