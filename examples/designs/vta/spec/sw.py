"""Tile storage and ordered micro-op addressing from hardware/xilinx/src/vta.cc."""

from functools import partial

from merlin.contracts.architecture import Compute, PacketArchitecture, Storage
from merlin.contracts.formulas import Symbols
from merlin.contracts.indexed import Equation
from merlin.contracts.isa.microcode import MicrocodeWalk
from merlin.contracts.kernels import Kernel
from merlin.contracts.programming import Memory

from .config import VtaConfig
from .isa import VtaISA
from .isa_encoding import IMMEDIATE_BITS, VtaEncoding
from .nums import ARITHMETIC, WRITEBACK, arithmetic, product


def multiply(equation: Equation, packet: Symbols, walk: MicrocodeWalk) -> None:
    for outer in walk.repeat(packet.outer):
        for inner in walk.repeat(packet.inner):
            for uop in walk.rows("microcode", packet.begin, packet.end):
                A = walk.tile("input",  uop.src    + outer * packet.src_outer    + inner * packet.src_inner)
                B = walk.tile("weight", uop.weight + outer * packet.weight_outer + inner * packet.weight_inner)
                C = walk.tile("acc",    uop.dst    + outer * packet.dst_outer    + inner * packet.dst_inner)
                C.write(equation, A, B, C)


def update(equation: Equation, packet: Symbols, walk: MicrocodeWalk) -> None:
    for outer in walk.repeat(packet.outer):
        for inner in walk.repeat(packet.inner):
            for uop in walk.rows("microcode", packet.begin, packet.end):
                x = walk.tile("acc", uop.dst + outer * packet.dst_outer + inner * packet.dst_inner)
                y = walk.tile("acc", uop.src + outer * packet.src_outer + inner * packet.src_inner)
                # The source row is read even when the immediate replaces it.
                y = y.or_immediate(packet.immediate_bits, when=packet.use_immediate,
                                   bits=IMMEDIATE_BITS, signed=True, reads_row=True)
                x.write(equation, x, y)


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
        table, pair = VtaEncoding.addresses, VtaEncoding.pair
        return Compute(indexed=(
            Kernel.microcoded("tile_update", "GEMM", table, partial(multiply, product(self.cfg)), WRITEBACK),
            *(Kernel.microcoded(eq.op, "ALU", pair, partial(update, eq), ARITHMETIC, select=("function", code))
              for code, eq in arithmetic(self.cfg).items()),
        ))
