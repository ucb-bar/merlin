"""The Xilinx fetch, load, compute and store pipeline wired by vivado.tcl."""

from merlin.contracts.isa.packets import InstructionCatalog
from merlin.contracts.isa.pipeline import Pipeline, Route, TileDMA

from .config import CONFIG
from .isa_encoding import VtaEncoding


class VtaISA(InstructionCatalog):
    configuration = CONFIG
    encoding = VtaEncoding
    port = encoding.port

    pipeline = Pipeline(
        engines=("load", "compute", "store"),
        queue_depth=CONFIG.queue_depth, token_depth=CONFIG.token_depth,
        waits=("pop_prev", "pop_next"), signals=("push_prev", "push_next"),
        dma=TileDMA(
            local="sram", external="dram", columns="columns", rows="rows", stride="stride",
            byteorder="little", padding=("top", "bottom", "left", "right"),
        ),
        routes=(
            # LOAD of microcode or accumulator data goes through the compute queue.
            Route("LOAD", "load",    "read", "input",     select=encoding.inputs, layout="padded"),
            Route("LOAD", "load",    "read", "weight",    select=encoding.weights),
            Route("LOAD", "compute", "read", "microcode", select=encoding.microcode, layout="linear"),
            Route("LOAD", "compute", "read", "acc",       select=encoding.sums, layout="padded"),

            Route("GEMM", "compute", "execute"),
            Route("ALU",  "compute", "execute"),

            Route("STORE", "store", "write", "output"),
            Route("FINISH", "compute", "complete"),
        ),
    )


CATALOG = VtaISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "GEMM follows the Xilinx implementation. The C++ simulator uses different reset readout semantics.",
    "Select only min, max, add and signed shift. Fetch stalls and physical timing are unqualified.",
)
