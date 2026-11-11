#!/usr/bin/env python3
"""Generate a bounded 32-query, 64-reduction, 64-key Atlas attention stream."""

import argparse
from pathlib import Path


class Stream:
    def __init__(self):
        self.ops = []

    def op(self, name, **kwargs):
        attrs = ", ".join(f"{key} = {value}" for key, value in kwargs.items())
        self.ops.append((name, attrs))

    def delay(self, cycles=64):
        self.op("delay", cycles=f"{cycles} : i32")

    def base(self, address, register=6):
        upper = (address + 0x800) >> 12
        lower = address - (upper << 12)
        self.op("upper", kind='"lui"', dst=f"{register} : i32", immediate=f"{upper} : i32")
        if lower:
            self.op(
                "alu_imm", kind='"addi"', dst=f"{register} : i32", src=f"{register} : i32", immediate=f"{lower} : i32"
            )

    def vload(self, address, dst):
        self.base(address // 4)
        self.op("vload", dst=f"{dst} : i32", base="6 : i32", offset="0 : i32", format='"raw"')
        self.delay(64)

    def vstore(self, address, src):
        self.base(address // 4)
        self.op("vstore", src=f"{src} : i32", base="6 : i32", offset="0 : i32", format='"raw"')
        self.delay(64)

    def unary(self, kind, dst, src):
        self.op("vpu_unary", kind=f'"{kind}"', dst=f"{dst} : i32", src=f"{src} : i32")
        self.delay()

    def binary(self, kind, dst, lhs, rhs):
        self.op("vpu_binary", kind=f'"{kind}"', dst=f"{dst} : i32", lhs=f"{lhs} : i32", rhs=f"{rhs} : i32")
        self.delay()

    def reduce(self, kind, dst, src):
        self.op("vpu_reduce", kind=f'"{kind}"', dst=f"{dst} : i32", src=f"{src} : i32")
        self.delay()

    def matmul(self, unit, src, weight, accumulate):
        self.op("mxu_push", kind='"weight_fp8"', unit=f"{unit} : i32", src=f"{weight} : i32", slot="0 : i32")
        self.delay(31)
        self.op(
            "mxu_matmul",
            unit=f"{unit} : i32",
            src=f"{src} : i32",
            weight_slot="0 : i32",
            acc_slot="0 : i32",
            accumulate=str(accumulate).lower(),
        )
        self.delay(95)

    def relayout(self, packed_address, rowmajor_address):
        """Join two 32x16 packed FP8 halves into 32x32 row-major source."""
        for reg, address in ((10, packed_address), (11, packed_address + 512), (12, rowmajor_address)):
            self.base(address, reg)
        self.op("alu_imm", kind='"addi"', dst="13 : i32", src="0 : i32", immediate="0 : i32")
        self.op("alu_imm", kind='"addi"', dst="14 : i32", src="0 : i32", immediate="32 : i32")
        for word in range(4):
            self.op("scalar_load", kind='"lw"', dst="16 : i32", base="10 : i32", offset=f"{word * 4} : i32")
            self.delay(4)
            self.op("scalar_store", kind='"sw"', src="16 : i32", base="12 : i32", offset=f"{word * 4} : i32")
            self.op("scalar_load", kind='"lw"', dst="17 : i32", base="11 : i32", offset=f"{word * 4} : i32")
            self.delay(4)
            self.op("scalar_store", kind='"sw"', src="17 : i32", base="12 : i32", offset=f"{16 + word * 4} : i32")
        for reg, step in ((10, 16), (11, 16), (12, 32), (13, 1)):
            self.op("alu_imm", kind='"addi"', dst=f"{reg} : i32", src=f"{reg} : i32", immediate=f"{step} : i32")
        self.op("branch", kind='"blt"', lhs="13 : i32", rhs="14 : i32", offset_bytes="-56 : i32")
        self.op("alu_imm", kind='"addi"', dst="0 : i32", src="0 : i32", immediate="0 : i32")
        self.delay(4)

    def render(self, runtime_q=False):
        lines = [
            "// BF16 Q producer, prepacked K/V; device QK->mask->cross-key softmax->PV."
            if runtime_q
            else "// Prepacked Q/K/V fixture input; device QK->mask->cross-key softmax->PV.",
            "// Q rows 0:32, full K=64, keys 96:160, output columns 0:32.",
            "// This 64-key partial head is not the full 163-key source attention.",
            "module {",
        ]
        for index, (name, attrs) in enumerate(self.ops):
            if name == "start":
                lines.append('  %s0 = "atlas.start"() : () -> !atlas.state')
            else:
                lines.append(
                    f'  %s{index} = "atlas.{name}"(%s{index - 1}) {{{attrs}}} : (!atlas.state) -> !atlas.state'
                )
        lines.append("}")
        return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-q", action="store_true")
    args = parser.parse_args()
    s = Stream()
    s.op("start")
    for dst, addr in ((20, 3072), (21, 3073)):
        s.op("csr", kind='"rrs"', dst=f"{dst} : i32", source="0 : i32", address=f"{addr} : i32")
    if args.runtime_q:
        s.op("scalar_load", kind='"seli"', dst="3 : i32", base="0 : i32", offset="121 : i32")
        for part in range(2):
            s.vload(0x5800 + part * 0x800, 40)
            s.vload(0x5C00 + part * 0x800, 41)
            s.op("vpu_pack", direction='"bf16_to_fp8"', dst="42 : i32", src="40 : i32", scale_reg="3 : i32")
            s.delay(127)
            s.vstore(0x1000 + part * 0x400, 42)
    # Each vector pair holds one 32x32 FP8 matrix or BF16 matrix.
    s.vload(0x1000, 0)  # Q[:, :32]
    s.vload(0x1400, 2)  # Q[:, 32:]
    for tile in range(2):
        for kpart in range(2):
            s.vload(0x1800 + (tile * 2 + kpart) * 0x400, 4)
            s.matmul(0, 0 if kpart == 0 else 2, 4, kpart != 0)
        s.op(
            "mxu_pop", format='"bf16"', unit="0 : i32", dst=f"{8 + tile * 4} : i32", slot="0 : i32", scale_reg="0 : i32"
        )
        s.delay(64)
    s.op("vli", mode='"all"', dst="34 : i32", immediate="14720 : i32")  # 2^-12
    s.delay()
    for tile in range(2):
        score = 8 + tile * 4
        s.binary("mul", 16 + tile * 2, score, 34)
        s.vload(0x3000 + tile * 0x800, 10 + tile * 4)  # BF16 additive mask
        s.vload(0x3400 + tile * 0x800, 11 + tile * 4)
        s.binary("add", 20 + tile * 2, 16 + tile * 2, 10 + tile * 4)
        s.reduce("row_max", 24 + tile * 2, 20 + tile * 2)
    s.binary("max", 28, 24, 26)
    s.op("vli", mode='"all"', dst="34 : i32", immediate="15929 : i32")  # BF16 log2(e)/sqrt(64)
    s.delay()
    for tile in range(2):
        s.binary("sub", 30 + tile * 2, 20 + tile * 2, 28)
        s.binary("mul", 36 + tile * 2, 30 + tile * 2, 34)
        s.unary("exp2", 40 + tile * 2, 36 + tile * 2)
        s.reduce("row_sum", 44 + tile * 2, 40 + tile * 2)
    s.binary("add", 48, 44, 46)
    s.unary("recip", 50, 48)
    s.op("scalar_load", kind='"seli"', dst="3 : i32", base="0 : i32", offset="117 : i32")
    for tile in range(2):
        s.binary("mul", 52 + tile * 2, 40 + tile * 2, 50)
        s.op(
            "vpu_pack",
            direction='"bf16_to_fp8"',
            dst=f"{56 + tile * 2} : i32",
            src=f"{52 + tile * 2} : i32",
            scale_reg="3 : i32",
        )
        s.delay(127)
        s.vstore(0x4800 + tile * 0x400, 56 + tile * 2)
    for tile in range(2):
        s.relayout(0x4800 + tile * 0x400, 0x5000 + tile * 0x400)
        s.vload(0x5000 + tile * 0x400, 56 + tile * 2)
    for tile in range(2):
        s.vload(0x2800 + tile * 0x400, 4)
        s.matmul(1, 56 + tile * 2, 4, tile != 0)
    s.op("mxu_pop", format='"bf16"', unit="1 : i32", dst="60 : i32", slot="0 : i32", scale_reg="0 : i32")
    s.delay(64)
    s.op("vli", mode='"all"', dst="62 : i32", immediate="14208 : i32")  # 2^-16
    s.delay()
    s.binary("mul", 36, 60, 62)
    s.vstore(0x4000, 36)
    s.vstore(0x4400, 37)
    for dst, addr in ((22, 3073), (23, 3072)):
        s.op("csr", kind='"rrs"', dst=f"{dst} : i32", source="0 : i32", address=f"{addr} : i32")
    s.op("alu_reg", kind='"sub"', dst="24 : i32", lhs="23 : i32", rhs="20 : i32")
    s.op("alu_reg", kind='"sub"', dst="25 : i32", lhs="22 : i32", rhs="21 : i32")
    s.op("csr", kind='"rrw"', dst="0 : i32", source="24 : i32", address="3088 : i32")
    s.op("csr", kind='"rrw"', dst="0 : i32", source="25 : i32", address="3089 : i32")
    s.op("trap", kind='"ecall"')
    filename = (
        "attention64_masked_two_key_tiles_runtime_q.mlir" if args.runtime_q else "attention64_masked_two_key_tiles.mlir"
    )
    Path(__file__).with_name(filename).write_text(s.render(args.runtime_q))


if __name__ == "__main__":
    main()
