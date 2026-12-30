"""One isolated core. A containing system can replicate it without changing the ISA."""

from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.systems import BlockCallback
from merlin.contracts.model import Design

from .config import CONFIG


def systems(design: Design) -> tuple[System, ...]:
    # muon-mlir include/Muon/MuonOps.td and runtime/muon_mlir_runtime.cpp.
    callback = BlockCallback(
        engine="threads", launch="launch", arguments=("arg", "thread_id", "threads_per_block", "block_id"),
        index_bits=32, barrier="barrier", fences=(("fence", "global"), ("smem_fence", "shared")),
    )
    limits = (("max_warps_per_core", CONFIG.warps), ("stack_word_stride", CONFIG.stack_word_stride))
    return (System.single(design, "simt", parameters=limits, callback=callback),)
