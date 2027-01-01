"""Tile storage and ordered micro-op addressing from hardware/xilinx/src/vta.cc."""

from merlin.contracts.architecture import Compute, PacketArchitecture, Storage
from merlin.contracts.isa.microcode import AddressProgram, Broadcast
from merlin.contracts.kernels import Kernel
from merlin.contracts.programming import Memory

from .config import VtaConfig
from .isa import VtaISA
from .isa_encoding import VtaEncoding
from .nums import ARITHMETIC, WRITEBACK, arithmetic, product


class VtaSoftware(PacketArchitecture[VtaConfig, VtaISA]):
    name = "vta"
    unresolved = ("Global DMA visibility, pipeline overlap and completion timing require execution evidence.",)
    engine = "compute"

    def storage(self) -> Storage:
        cfg = self.cfg
        elements = cfg.batch * cfg.block
        weights = cfg.block ** 2

        # hls.tcl splits wide tiles across the row. All slices take one row address.
        def byte_tiles(name: str, capacity: int, lanes: int) -> Memory:
            return Memory(name, capacity, lanes, lanes, "byte", banks=1)

        return Storage((
            byte_tiles("input", cfg.input_bytes, elements),
            byte_tiles("weight", cfg.weight_bytes, weights),
            Memory("acc", cfg.acc_bytes, 4 * elements, elements, "word"),
            byte_tiles("output", cfg.acc_bytes // 4, elements),
            Memory("microcode", cfg.uop_bytes, 4, 1, "word"),
        ))

    def compute(self) -> Compute:
        update = Kernel(
            "tile_update", product(self.cfg), "GEMM", inputs=("input", "weight", "acc"), output="acc",
            writeback=WRITEBACK, program=PRODUCT,
        )
        lanes = tuple(
            Kernel(
                eq.op, eq, "ALU", inputs=("acc", "acc"), output="acc",
                writeback=ARITHMETIC, program=lane_update(function),
            )
            for function, eq in arithmetic(self.cfg).items()
        )
        return Compute(indexed=(update, *lanes))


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
