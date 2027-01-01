"""Tile storage and ordered micro-op addressing from hardware/xilinx/src/vta.cc."""

from dataclasses import replace

from merlin.contracts.architecture import Compute, PacketArchitecture, Storage
from merlin.contracts.isa.microcode import AddressProgram, AddressTable, Broadcast
from merlin.contracts.kernels import Kernel
from merlin.contracts.programming import Memory

from .config import VtaConfig
from .isa import VtaISA
from .isa_encoding import IMMEDIATE_BITS, VtaEncoding
from .nums import ARITHMETIC, WRITEBACK, arithmetic, product


def microcode(table: AddressTable, *operands: str) -> AddressProgram:
    """For each outer and inner iteration, visit [begin, end) in ascending order."""
    return AddressProgram("microcode", table, "begin", "end", table.strides("outer", "inner"), operands)


class VtaSoftware(PacketArchitecture[VtaConfig, VtaISA]):
    name = "vta"
    unresolved = ("Global DMA visibility, pipeline overlap and completion timing require execution evidence.",)

    def storage(self) -> Storage:
        cfg = self.cfg
        tile, weights = cfg.batch * cfg.block, cfg.block ** 2
        return Storage((
            Memory("input", cfg.input_bytes, tile, tile, "byte", banks=1),
            Memory("weight", cfg.weight_bytes, weights, weights, "byte", banks=1),
            Memory("acc", cfg.acc_bytes, 4 * tile, tile, "word"),
            Memory("output", cfg.acc_bytes // 4, tile, tile, "byte", banks=1),
            Memory("microcode", cfg.uop_bytes, 4, 1, "word"),
        ))

    def compute(self) -> Compute:
        gemm = microcode(VtaEncoding.addresses, "src", "weight", "dst")
        alu = microcode(VtaEncoding.pair, "dst", "src")
        immediate = Broadcast("src", "use_immediate", "immediate_bits", IMMEDIATE_BITS, signed=True, reads_row=True)
        update = Kernel("tile_update", product(self.cfg), "GEMM", ("input", "weight", "acc"), "acc", WRITEBACK, gemm)
        lanes = []
        for code, equation in arithmetic(self.cfg).items():
            program = replace(alu, select=("function", code), broadcast=immediate)
            lanes.append(Kernel(equation.op, equation, "ALU", ("acc", "acc"), "acc", ARITHMETIC, program))
        return Compute(indexed=(update, *lanes))
