#!/usr/bin/env python3
"""Generate two distinct-N pretrained gate tiles reusing each on-device FP8 pack."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream


def generate(k_panels: int) -> str:
    if k_panels not in (2, 23):
        raise ValueError("milestones are K64 and padded K720")
    s = Stream(35)
    s.lines[0] = "// Source-derived pretrained gate M32/N64, distinct K panels, no DMA/DRAM."
    s.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 10 : i32, immediate = 14208 : i32')
    s.addi(6, 0, 1024)  # activation 0x1000 in word units
    s.op("upper", 'kind = "lui", dst = 7 : i32, immediate = 3 : i32')
    s.addi(7, 7, 512)  # weight N0 at 0xc800
    s.op("upper", 'kind = "lui", dst = 8 : i32, immediate = 5 : i32')
    s.addi(8, 8, -1792)  # weight N1 at 0x12400
    s.op("upper", 'kind = "lui", dst = 9 : i32, immediate = 6 : i32')  # outputs at 0x18000

    for panel in range(k_panels):
        for register in (0, 1):
            s.op("vload", f'dst = {register} : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(6, 6, 256)
        s.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        s.op("vload", 'dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(7, 7, 256)
        s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
        s.op("vload", 'dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(8, 8, 256)
        s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32')
        for acc_slot, weight_slot in ((0, 0), (1, 1)):
            s.op(
                "mxu_matmul",
                f"unit = 0 : i32, src = 2 : i32, weight_slot = {weight_slot} : i32, "
                f"acc_slot = {acc_slot} : i32, accumulate = {'true' if panel else 'false'}",
            )
            if acc_slot == 0:
                s.delay(32)

    s.delay(96)
    for acc_slot, dst in ((0, 6), (1, 8)):
        s.op(
            "mxu_pop",
            f'format = "bf16", unit = 0 : i32, dst = {dst} : i32, slot = {acc_slot} : i32, scale_reg = 0 : i32',
        )
        s.delay(35)
    for lhs, dst in ((6, 12), (8, 14)):
        s.op("vpu_binary", f'kind = "mul", dst = {dst} : i32, lhs = {lhs} : i32, rhs = 10 : i32')
        s.delay(65)
    for register in (12, 13, 14, 15):
        s.op("vstore", f'src = {register} : i32, base = 9 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(9, 9, 256)
    s.op("csr", 'kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("csr", 'kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("alu_reg", 'kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32')
    s.op("alu_reg", 'kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32')
    s.op("csr", 'kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32')
    s.op("csr", 'kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32')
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
