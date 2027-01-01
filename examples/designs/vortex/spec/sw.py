"""One SIMT engine. SIMD width and logical thread count are independent."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware.divergence import (
    BlockLimits,
    LanePredicate,
    SharedPool,
    Warp,
)
from merlin.contracts.hardware.lanes import SIMD

from .config import VortexConfig
from .isa import VortexISA
from .nums import WORDS


class VortexSoftware(LaneArchitecture[VortexConfig, VortexISA]):
    name = "vortex"
    unresolved = ("Operand views describe distinct registers of one warp. Issue rate and arbitration are unknown.",)
    port = DirectPort(registers="scalar_register")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        assert cfg.shared_bytes is not None and cfg.lanes is not None
        shared = SharedPool(cfg.shared_bytes, alignment=cfg.shared_alignment)
        block = BlockLimits(cfg.warps, cfg.barrier_slots, max_participants=cfg.warps, shared=shared)
        warp = Warp(
            cfg.threads, cfg.stack_depth, block=block,
            simd=SIMD(cfg.lanes), selection=LanePredicate(bit=0, fallback=True),
            first="smaller", leader="last",
        )
        return Lanes.threads(warp, WORDS, feedback=True)
