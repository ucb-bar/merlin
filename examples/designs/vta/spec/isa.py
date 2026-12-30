"""Dependency projection of hardware/xilinx/src/vta.cc. Token depth follows vta.h."""

from merlin.contracts.hardware.channels import ChannelTrace, Handshake
from merlin.contracts.isa.packets import InstructionCatalog
from merlin.contracts.isa.pipeline import Pipeline, Route, TileDMA

from .config import CONFIG
from .isa_encoding import VtaEncoding


class VtaISA(InstructionCatalog):
    encoding = VtaEncoding

    def __init__(self) -> None:
        self.family(self.encoding.port)

    pipeline = Pipeline(
        engines=("load", "compute", "store"),
        token_depth=CONFIG.stream_depth, queue_depth=CONFIG.stream_depth,
        waits=("pop_prev", "pop_next"), signals=("push_prev", "push_next"),
        dma=TileDMA("sram", "dram", "columns", "rows", "stride", "little", ("top", "bottom", "left", "right")),
        routes=(
            Route("LOAD", "load", "read", "input", ("memory", 2), "padded"),
            Route("LOAD", "load", "read", "weight", ("memory", 1)),
            Route("LOAD", "compute", "read", "microcode", ("memory", 0), "linear"),
            Route("LOAD", "compute", "read", "acc", ("memory", 3), "padded"),
            Route("GEMM", "compute", "execute"),
            Route("ALU", "compute", "execute"),
            Route("STORE", "store", "write", "output"),
            Route("FINISH", "compute", "complete"),
        ),
    )

    @classmethod
    def trace(cls) -> ChannelTrace:
        return cls.pipeline.trace()

    @classmethod
    def dependencies(cls, packet: bytes) -> Handshake:
        return cls.pipeline.route(*cls.encoding.port.unpack(packet))[1]


CATALOG = VtaISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "GEMM follows the Xilinx implementation. The C++ simulator uses different reset readout semantics.",
    "Select only min, max, add and signed shift. Fetch stalls and physical timing are unqualified.",
)
