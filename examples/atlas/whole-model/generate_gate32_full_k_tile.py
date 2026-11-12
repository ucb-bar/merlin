#!/usr/bin/env python3
"""Generate one source-derived gate M32/N32 with distinct K32 accumulation panels."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream


def generate(k_panels: int, bias: bool = False) -> str:
    if k_panels not in (2, 23):
        raise ValueError("milestones are K64 and padded K720")
    s = Stream(35)
    s.lines[0] = "// Source-derived pretrained gate M32/N32, distinct K panels, no DMA/DRAM."
    s.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 8 : i32, immediate = 14208 : i32')
    s.addi(6, 0, 1024)  # activation byte address 0x1000, in word units
    s.op("upper", 'kind = "lui", dst = 7 : i32, immediate = 3 : i32')
    s.addi(7, 7, 512)  # weight byte address 0xc800, in word units
    s.op("upper", 'kind = "lui", dst = 9 : i32, immediate = 5 : i32')
    s.addi(9, 9, -1792)  # output byte address 0x12400

    for panel in range(k_panels):
        for register in (0, 1):
            s.op("vload", f'dst = {register} : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(6, 6, 256)
        s.op("vload", 'dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        s.delay(35)
        s.addi(7, 7, 256)
        s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
        s.delay(33)
        s.op("vpu_pack", 'direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32')
        s.delay(64)
        s.op(
            "mxu_matmul",
            "unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, "
            f"accumulate = {'true' if panel else 'false'}",
        )
        s.delay(96)

    s.op("mxu_pop", 'format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32')
    s.delay(35)
    s.op("vpu_binary", 'kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32')
    s.delay(65)
    output_regs = (10, 11)
    if bias:
        # Bias is staged as a row-broadcast BF16 tile after the output and guards.
        s.op("upper", 'kind = "lui", dst = 10 : i32, immediate = 5 : i32')
        s.addi(10, 10, -1024)  # bias byte address 0x13000
        for register in (12, 13):
            s.op("vload", f'dst = {register} : i32, base = 10 : i32, offset = 0 : i32, format = "raw"')
            s.delay(35)
            s.addi(10, 10, 256)
        s.op("vpu_binary", 'kind = "add", dst = 14 : i32, lhs = 10 : i32, rhs = 12 : i32')
        s.delay(65)
        output_regs = (14, 15)
    for register in output_regs:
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
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    args.out.write_text(generate(args.k_panels, args.bias))


if __name__ == "__main__":
    main()
