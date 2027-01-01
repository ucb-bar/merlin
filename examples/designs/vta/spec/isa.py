"""Packet issue order, queue selection and DMA effects of the Xilinx interface."""

from merlin.contracts.isa.packets import InstructionCatalog
from merlin.contracts.isa.pipeline import Pipeline, Queue, TileDMA

from .config import CONFIG
from .isa_encoding import SIGNALS, WAITS, VtaEncoding


class VtaISA(InstructionCatalog):
    configuration = CONFIG
    encoding = VtaEncoding
    port = encoding.port

    load, compute, store = Queue("load"), Queue("compute"), Queue("store")
    pipeline = Pipeline(
        engines=(load.name, compute.name, store.name),
        queue_depth=CONFIG.queue_depth, token_depth=CONFIG.token_depth,
        waits=WAITS, signals=SIGNALS,
        dma=TileDMA(
            local="sram", external="dram", columns="columns", rows="rows", stride="stride",
            byteorder="little", padding=("top", "bottom", "left", "right"),
        ),
        routes=(
            load.read("LOAD", "input", select=encoding.inputs, layout="padded"),
            load.read("LOAD", "weight", select=encoding.weights),
            compute.read("LOAD", "microcode", select=encoding.microcode, layout="linear"),
            compute.read("LOAD", "acc", select=encoding.sums, layout="padded"),

            compute.execute("GEMM"),
            compute.execute("ALU"),
            store.write("STORE", "output"),
            compute.complete("FINISH"),
        ),
    )


UNRESOLVED = (
    "GEMM follows the Xilinx implementation. The C++ simulator uses different reset readout semantics.",
    "Select only min, max, add and signed shift. Fetch stalls and physical timing are unqualified.",
)
