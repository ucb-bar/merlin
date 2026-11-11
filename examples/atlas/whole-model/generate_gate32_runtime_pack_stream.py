#!/usr/bin/env python3
"""Generate a no-DMA BF16-pack/MXU0/VPU gate tile reuse stream."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_gate32_reuse_stream import Stream


def generate(
    panels: int,
    pack_wait: int = 96,
    pop_wait: int = 32,
    scale_wait: int = 64,
    schedule: str = "baseline",
    matrix_gap: int = 32,
    store_wait: int = 32,
) -> str:
    if (
        panels not in (8, 16, 32)
        or pack_wait not in (64, 80, 96)
        or pop_wait not in (32, 48)
        or scale_wait not in (64, 80)
        or schedule not in ("baseline", "deferred_stores", "overlapped_stores")
        or matrix_gap not in (0, 1, 16, 32)
        or store_wait not in (24, 28, 32)
    ):
        raise ValueError("unsupported bounded runtime-pack stream shape or wait")
    s = Stream(32)
    s.lines[0] = "// Pretrained gate32 BF16 activation -> VPU FP8 pack -> MXU0 -> VPU scale; no DMA."
    s.op("csr", 'kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32')
    s.op("csr", 'kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32')
    s.op("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
    s.op("vli", 'mode = "all", dst = 8 : i32, immediate = 14208 : i32')
    s.addi(6, 0, 1024)
    s.op("vload", 'dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
    s.delay(35)
    s.addi(6, 0, 1280)
    s.op("vload", 'dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
    s.delay(35)
    s.addi(6, 0, 1536)
    s.op("vload", 'dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"')
    s.delay(35)
    s.op("mxu_push", 'kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32')
    s.addi(7, 0, 1792)

    def pack(dst: int) -> None:
        s.op("vpu_pack", f'direction = "bf16_to_fp8", dst = {dst} : i32, src = 0 : i32, scale_reg = 3 : i32')

    def matmul(src: int) -> None:
        s.op(
            "mxu_matmul",
            f"unit = 0 : i32, src = {src} : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false",
        )

    def pop(dst: int) -> None:
        s.op("mxu_pop", f'format = "bf16", unit = 0 : i32, dst = {dst} : i32, slot = 0 : i32, scale_reg = 0 : i32')

    def scale(dst: int, lhs: int) -> None:
        s.op("vpu_binary", f'kind = "mul", dst = {dst} : i32, lhs = {lhs} : i32, rhs = 8 : i32')

    def store(src: int) -> None:
        s.op("vstore", f'src = {src} : i32, base = 7 : i32, offset = 0 : i32, format = "raw"')
        s.delay(store_wait)
        s.addi(7, 7, 256)

    if schedule == "baseline":
        for _ in range(panels // 2):
            pack(2)
            s.delay(pack_wait)
            matmul(2)
            s.delay(1)
            pack(4)
            s.delay(pack_wait)
            pop(6)
            s.delay(pop_wait)
            matmul(4)
            s.delay(1)
            scale(10, 6)
            s.delay(scale_wait)
            store(10)
            store(11)
            pop(12)
            s.delay(pop_wait)
            scale(14, 12)
            s.delay(scale_wait)
            store(14)
            store(15)
    elif schedule == "deferred_stores":
        pack(2)
        s.delay(pack_wait)
        matmul(2)
        s.delay(1)
        pack(4)
        s.delay(pack_wait)
        for pair in range(panels // 2):
            pop(6)
            s.delay(pop_wait)
            matmul(4)
            s.delay(1)
            scale(10, 6)
            s.delay(scale_wait)
            s.delay(matrix_gap)
            pop(12)
            s.delay(pop_wait)
            scale(14, 12)
            s.delay(scale_wait)
            if pair + 1 == panels // 2:
                for register in (10, 11, 14, 15):
                    store(register)
            else:
                pack(2)
                store(10)
                store(11)
                matmul(2)
                s.delay(1)
                pack(4)
                store(14)
                store(15)
                s.delay(matrix_gap)
    else:
        pack(2)
        s.delay(pack_wait)
        matmul(2)
        s.delay(1)
        pack(4)
        s.delay(pack_wait)
        for pair in range(panels // 2):
            if pair == 0:
                pop(6)
                s.delay(pop_wait)
            matmul(4)
            s.delay(1)
            scale(10, 6)
            s.delay(scale_wait)
            if pair + 1 == panels // 2:
                pop(12)
                s.delay(pop_wait)
                scale(14, 12)
                store(10)
                store(11)
                store(14)
                store(15)
            else:
                pack(2)
                pop(12)
                s.delay(pop_wait)
                s.delay(pack_wait - pop_wait)
                scale(14, 12)
                matmul(2)
                store(10)
                store(11)
                pop(6)
                pack(4)
                store(14)
                store(15)
                s.delay(matrix_gap)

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
    parser.add_argument("--panels", type=int, required=True, choices=(8, 16, 32))
    parser.add_argument("--pack-wait", type=int, default=96, choices=(64, 80, 96))
    parser.add_argument("--pop-wait", type=int, default=32, choices=(32, 48))
    parser.add_argument("--scale-wait", type=int, default=64, choices=(64, 80))
    parser.add_argument("--schedule", choices=("baseline", "deferred_stores", "overlapped_stores"), default="baseline")
    parser.add_argument("--matrix-gap", type=int, default=32, choices=(0, 1, 16, 32))
    parser.add_argument("--store-wait", type=int, default=32, choices=(24, 28, 32))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    args.out.write_text(
        generate(
            args.panels, args.pack_wait, args.pop_wait, args.scale_wait, args.schedule, args.matrix_gap, args.store_wait
        )
    )


if __name__ == "__main__":
    main()
