"""One isolated core. A containing system can replicate it without changing the ISA."""

from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.systems import BlockCallback
from merlin.contracts.model import Design

from .config import CONFIG


def systems(design: Design) -> tuple[System, ...]:
    # muon-mlir tools/muon-compile.py accepts only a 16-lane warp for this callback.
    occupancy = ("max_warps_per_core", CONFIG.warps)
    if CONFIG.threads != 16:
        return (System.single(design, "simt", parameters=(occupancy,)),)
    if CONFIG.stack_word_stride not in (1, 16):
        raise ValueError("the compiler accepts stack strides of 1 or 16 words")
    limits = (occupancy, ("stack_word_stride", CONFIG.stack_word_stride))
    callback = BlockCallback(
        engine="threads", launch="launch", arguments=("arg", "thread_id", "threads_per_block", "block_id"),
        index_bits=32, barrier="barrier", fences=(("fence", "global"), ("smem_fence", "shared")),
    )
    return (System.single(design, "simt", parameters=limits, callback=callback),)
