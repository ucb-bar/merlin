#!/usr/bin/env python3
"""Generate a VMEM-only repeated pretrained gate tile stream for model profiling."""

from __future__ import annotations

import argparse
from pathlib import Path


class Stream:
    def __init__(self, store_delay: int) -> None:
        self.lines = ["// Reuse one prepacked 32x32x32 gate panel; hand-scheduled model diagnostic.", "module {"]
        self.index = 0
        self.store_delay = store_delay
        self.lines.append('  %s0 = "atlas.start"() : () -> !atlas.state')

    def op(self, name: str, attrs: str) -> None:
        before = self.index
        self.index += 1
        self.lines.append(f'  %s{self.index} = "atlas.{name}"(%s{before}) {{{attrs}}} : (!atlas.state) -> !atlas.state')

    def delay(self, cycles: int) -> None:
        self.op("delay", f"cycles = {cycles} : i32")

    def addi(self, dst: int, src: int, immediate: int) -> None:
        self.op("alu_imm", f'kind = "addi", dst = {dst} : i32, src = {src} : i32, immediate = {immediate} : i32')

    def vstore(self, src: int) -> None:
        self.op("vstore", f'src = {src} : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
        self.delay(self.store_delay)
        self.addi(6, 6, 256)

    def finish(self) -> str:
        self.lines.append("}\n")
        return "\n".join(self.lines)


def generate(
    panels: int,
    mode: str,
    store_delay: int = 64,
    matrix_wait: int = 160,
    pop_wait: int = 64,
    vpu_wait: int = 128,
    unit: int = 0,
) -> str:
    if (
        panels not in (2, 4, 8)
        or mode not in ("serial", "interleaved")
        or store_delay not in (1, 8, 16, 32, 48, 64)
        or matrix_wait not in (64, 80, 96, 112, 128, 144, 160)
        or pop_wait not in (16, 32, 48, 64)
        or vpu_wait not in (32, 48, 64, 96, 128)
        or unit not in (0, 1)
    ):
        raise ValueError("expected 2, 4, or 8 panels and a known schedule")
    s = Stream(store_delay)
    s.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    s.addi(7, 0, 1024)
    s.op("vload", 'dst = 0 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
    s.delay(64)
    s.addi(7, 0, 1280)
    s.op("vload", 'dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
    s.delay(64)
    s.op("mxu_push", f'kind = "weight_fp8", unit = {unit} : i32, src = 4 : i32, slot = 0 : i32')
    s.delay(64)
    s.op("vli", 'mode = "all", dst = 4 : i32, immediate = 14208 : i32')
    s.delay(128)
    s.addi(6, 0, 1536)
    matmul_attrs = f"unit = {unit} : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false"
    for _ in range(panels // 2):
        s.op("mxu_matmul", matmul_attrs)
        s.delay(matrix_wait)
        s.op("mxu_pop", f'format = "bf16", unit = {unit} : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32')
        s.delay(pop_wait)
        if mode == "serial":
            s.op("vpu_binary", 'kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32')
            s.delay(vpu_wait)
        s.op("mxu_matmul", matmul_attrs)
        if mode == "interleaved":
            s.delay(1)
            s.op("vpu_binary", 'kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32')
        s.delay(matrix_wait)
        s.op("mxu_pop", f'format = "bf16", unit = {unit} : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32')
        s.delay(pop_wait)
        s.op("vpu_binary", 'kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32')
        s.delay(vpu_wait)
        for register in (6, 7, 14, 15):
            s.vstore(register)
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
    parser.add_argument("--panels", type=int, required=True, choices=(2, 4, 8))
    parser.add_argument("--mode", required=True, choices=("serial", "interleaved"))
    parser.add_argument("--store-delay", type=int, default=64, choices=(1, 8, 16, 32, 48, 64))
    parser.add_argument("--matrix-wait", type=int, default=160, choices=(64, 80, 96, 112, 128, 144, 160))
    parser.add_argument("--pop-wait", type=int, default=64, choices=(16, 32, 48, 64))
    parser.add_argument("--vpu-wait", type=int, default=128, choices=(32, 48, 64, 96, 128))
    parser.add_argument("--unit", type=int, default=0, choices=(0, 1))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    args.out.write_text(
        generate(args.panels, args.mode, args.store_delay, args.matrix_wait, args.pop_wait, args.vpu_wait, args.unit)
    )


if __name__ == "__main__":
    main()
