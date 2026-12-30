"""Tile storage and ordered micro-op addressing from hardware/xilinx/src/vta.cc."""

from merlin.contracts.architecture import Architecture, Compute, Execution, Interface, PacketStream, Storage, Transfers
from merlin.contracts.dataflow import Dataflow, Engine, dataflow
from merlin.contracts.isa.microcode import AddressProgram, Broadcast
from merlin.contracts.kernels import Kernel
from merlin.contracts.programming import Memory

from .config import VtaConfig
from .isa import VtaISA
from .isa_encoding import VtaEncoding
from .nums import ARITHMETIC, WRITEBACK, arithmetic, product

# Each micro-op addresses (accumulator, input, weight), with outer then inner offsets.
PRODUCT = AddressProgram(
    "microcode", VtaEncoding.addresses, "begin", "end",
    operands=("src", "weight", "dst"),
    loops=(("outer", ("dst_outer", "src_outer", "weight_outer")),
           ("inner", ("dst_inner", "src_inner", "weight_inner"))),
)


def lane_update(function: int) -> AddressProgram:
    return AddressProgram(
        "microcode", VtaEncoding.pair, "begin", "end",
        operands=("dst", "src"), select=("function", function),
        broadcast=Broadcast("src", "use_immediate", "immediate_bits", bits=16, signed=True, reads_row=True),
        loops=(("outer", ("dst_outer", "src_outer")), ("inner", ("dst_inner", "src_inner"))),
    )


class VtaSoftware(Architecture[VtaConfig, VtaISA]):
    name = "vta"
    unresolved = ("Global DMA visibility, pipeline overlap and completion timing require execution evidence.",)

    def storage(self) -> Storage:
        cfg = self.cfg
        n, w = cfg.batch * cfg.block, cfg.block ** 2
        return Storage((
            Memory("input", cfg.input_bytes, n, n, "byte"),
            Memory("weight", cfg.weight_bytes, w, w, "byte"),
            Memory("acc", cfg.acc_bytes, 4 * n, n, "word"),
            Memory("output", cfg.acc_bytes // 4, n, n, "byte"),
            Memory("microcode", cfg.uop_bytes, 4, 1, "word"),
        ))

    def compute(self) -> Compute:
        update = Kernel("tile_update", product(self.cfg), "GEMM", ("input", "weight", "acc"), "acc", WRITEBACK, PRODUCT)
        lanes = tuple(
            Kernel(eq.op, eq, "ALU", ("acc", "acc"), "acc", ARITHMETIC, lane_update(function))
            for function, eq in arithmetic(self.cfg).items()
        )
        return Compute(indexed=(update, *lanes))

    def dataflow(self) -> Dataflow:
        return dataflow(Engine("compute", tuple(k.name for k in self.engines.indexed)))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution.packet_queues(self.isa.pipeline)

    def interface(self) -> Interface:
        return PacketStream()
