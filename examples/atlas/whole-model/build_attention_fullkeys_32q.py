#!/usr/bin/env python3
"""Build a 32-query, all-163-key masked head-0 attention program."""

from pathlib import Path

from build_attention64_masked_two_key_tiles import Stream


def main() -> None:
    s = Stream()
    s.op("start")
    for dst, addr in ((20, 3072), (21, 3073)):
        s.op("csr", kind='"rrs"', dst=f"{dst} : i32", source="0 : i32", address=f"{addr} : i32")
    s.op("scalar_load", kind='"seli"', dst="3 : i32", base="0 : i32", offset="121 : i32")
    for part in range(2):
        s.vload(0x12800 + part * 0x800, 40)
        s.vload(0x12C00 + part * 0x800, 41)
        s.op("vpu_pack", direction='"bf16_to_fp8"', dst="42 : i32", src="40 : i32", scale_reg="3 : i32")
        s.delay(127)
        s.vstore(0x1000 + part * 0x400, 42)
    s.vload(0x1000, 0)
    s.vload(0x1400, 2)
    s.op("vli", mode='"all"', dst="34 : i32", immediate="14720 : i32")  # 2^-12
    s.delay()
    # Pass 1: full-K QK, apply source mask, update global row max.
    for tile in range(6):
        for part in range(2):
            s.vload(0x1800 + (tile * 2 + part) * 0x400, 4)
            s.matmul(0, 0 if part == 0 else 2, 4, part != 0)
        s.op("mxu_pop", format='"bf16"', unit="0 : i32", dst="8 : i32", slot="0 : i32", scale_reg="0 : i32")
        s.delay(64)
        s.binary("mul", 16, 8, 34)
        s.vload(0x6000 + tile * 0x800, 10)
        s.vload(0x6400 + tile * 0x800, 11)
        s.binary("add", 20, 16, 10)
        s.reduce("row_max", 24, 20)
        s.binary("max", 28, 24 if tile == 0 else 28, 24)
        s.vstore(0x9000 + tile * 0x800, 20)
        s.vstore(0x9400 + tile * 0x800, 21)
    # Pass 2: exponentiate against global max and collect global row sum.
    s.op("vli", mode='"all"', dst="34 : i32", immediate="15929 : i32")  # BF16 log2(e)/8
    s.delay()
    s.op("vli", mode='"all"', dst="46 : i32", immediate="0 : i32")
    s.delay()
    for tile in range(6):
        s.vload(0x9000 + tile * 0x800, 20)
        s.vload(0x9400 + tile * 0x800, 21)
        s.binary("sub", 30, 20, 28)
        s.binary("mul", 36, 30, 34)
        s.unary("exp2", 40, 36)
        s.reduce("row_sum", 44, 40)
        s.binary("add", 48, 44 if tile == 0 else 48, 46 if tile == 0 else 44)
        s.vstore(0xC000 + tile * 0x800, 40)
        s.vstore(0xC400 + tile * 0x800, 41)
    # Pass 3: normalize once, pack, relayout, and accumulate all PV tiles.
    s.unary("recip", 50, 48)
    s.op("scalar_load", kind='"seli"', dst="3 : i32", base="0 : i32", offset="117 : i32")
    for tile in range(6):
        s.vload(0xC000 + tile * 0x800, 40)
        s.vload(0xC400 + tile * 0x800, 41)
        s.binary("mul", 52, 40, 50)
        s.op("vpu_pack", direction='"bf16_to_fp8"', dst="56 : i32", src="52 : i32", scale_reg="3 : i32")
        s.delay(127)
        s.vstore(0xF000 + tile * 0x400, 56)
        s.relayout(0xF000 + tile * 0x400, 0x10800 + tile * 0x400)
        s.vload(0x10800 + tile * 0x400, 56)
        s.vload(0x4800 + tile * 0x400, 4)
        s.matmul(1, 56, 4, tile != 0)
    s.op("mxu_pop", format='"bf16"', unit="1 : i32", dst="60 : i32", slot="0 : i32", scale_reg="0 : i32")
    s.delay(64)
    s.op("vli", mode='"all"', dst="62 : i32", immediate="14208 : i32")  # 2^-16
    s.delay()
    s.binary("mul", 36, 60, 62)
    s.vstore(0x12000, 36)
    s.vstore(0x12400, 37)
    for dst, addr in ((22, 3073), (23, 3072)):
        s.op("csr", kind='"rrs"', dst=f"{dst} : i32", source="0 : i32", address=f"{addr} : i32")
    s.op("alu_reg", kind='"sub"', dst="24 : i32", lhs="23 : i32", rhs="20 : i32")
    s.op("alu_reg", kind='"sub"', dst="25 : i32", lhs="22 : i32", rhs="21 : i32")
    s.op("csr", kind='"rrw"', dst="0 : i32", source="24 : i32", address="3088 : i32")
    s.op("csr", kind='"rrw"', dst="0 : i32", source="25 : i32", address="3089 : i32")
    s.op("trap", kind='"ecall"')
    text = (
        s.render(runtime_q=True)
        .replace(
            "// Q rows 0:32, full K=64, keys 96:160, output columns 0:32.",
            "// Q rows 0:32, full K=64, all 163 keys, output columns 0:32.",
        )
        .replace(
            "// This 64-key partial head is not the full 163-key source attention.",
            "// The first 32 query rows and first 32 output columns are source-shape partials.",
        )
    )
    Path(__file__).with_name("attention_fullkeys_32q.mlir").write_text(text)


if __name__ == "__main__":
    main()
