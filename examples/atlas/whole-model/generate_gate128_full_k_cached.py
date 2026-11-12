#!/usr/bin/env python3
"""Generate four distinct-N gate tiles with one runtime activation pack per K panel."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream


def generate(k_panels: int) -> str:
    if k_panels not in (2, 23):
        raise ValueError("milestones are K64 and padded K720")
    s = Stream(35)
    s.lines[0] = "// Pretrained gate M32/N128; packed activation cached in VMEM; zero DMA/DRAM."
    s.op("csr", 'kind = "rrs", dst = 24 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 25 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 20 : i32, immediate = 14208 : i32')
    s.addi(6, 0, 1024)  # BF16 activation 0x1000
    s.op("upper", 'kind = "lui", dst = 7 : i32, immediate = 3 : i32')
    s.addi(7, 7, 512)  # weight N0 0xc800
    s.op("upper", 'kind = "lui", dst = 8 : i32, immediate = 5 : i32')
    s.addi(8, 8, -1792)  # weight N1 0x12400
    s.op("upper", 'kind = "lui", dst = 9 : i32, immediate = 6 : i32')  # weight N2 0x18000
    s.op("upper", 'kind = "lui", dst = 10 : i32, immediate = 7 : i32')
    s.addi(10, 10, 1792)  # weight N3 0x1dc00
    s.op("upper", 'kind = "lui", dst = 11 : i32, immediate = 9 : i32')
    s.addi(11, 11, -512)  # packed activation cache 0x23800
    s.op("upper", 'kind = "lui", dst = 12 : i32, immediate = 10 : i32')
    s.addi(12, 12, 1280)  # outputs 0x29400

    def weight_pair(left_base: int, right_base: int) -> None:
        s.op("vload", f'dst = 4 : i32, base = {left_base} : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(left_base, left_base, 256)
        s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
        s.op("vload", f'dst = 5 : i32, base = {right_base} : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(right_base, right_base, 256)
        s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32')

    def matmul_pair(panel: int) -> None:
        for acc_slot in (0, 1):
            s.op(
                "mxu_matmul",
                f"unit = 0 : i32, src = 2 : i32, weight_slot = {acc_slot} : i32, "
                f"acc_slot = {acc_slot} : i32, accumulate = {'true' if panel else 'false'}",
            )
            if acc_slot == 0:
                s.delay(32)

    def output_pair() -> None:
        s.delay(96)
        for acc_slot, dst in ((0, 6), (1, 8)):
            s.op(
                "mxu_pop",
                f'format = "bf16", unit = 0 : i32, dst = {dst} : i32, slot = {acc_slot} : i32, scale_reg = 0 : i32',
            )
            s.delay(35)
        for lhs, dst in ((6, 12), (8, 14)):
            s.op("vpu_binary", f'kind = "mul", dst = {dst} : i32, lhs = {lhs} : i32, rhs = 20 : i32')
            s.delay(65)
        for register in (12, 13, 14, 15):
            s.op("vstore", f'src = {register} : i32, base = 12 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(12, 12, 256)

    # First two N tiles consume the BF16 input and create one FP8 cache panel.
    for panel in range(k_panels):
        s.op("vload", 'dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(6, 6, 256)
        s.op("vload", 'dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(6, 6, 256)
        s.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        weight_pair(7, 8)
        matmul_pair(panel)
        s.delay(35)
        s.op("vstore", 'src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(11, 11, 256)
    output_pair()

    # Rewind the device-side packed cache; no second BF16 pack occurs.
    s.op("upper", 'kind = "lui", dst = 11 : i32, immediate = 9 : i32')
    s.addi(11, 11, -512)
    for panel in range(k_panels):
        weight_pair(9, 10)
        s.op("vload", 'dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(11, 11, 256)
        matmul_pair(panel)
    output_pair()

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
