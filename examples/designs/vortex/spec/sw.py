"""One SIMT engine. SIMD width and logical thread count are independent."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware import divergence as simt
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
        shared = simt.SharedPool(cfg.shared_bytes, alignment=cfg.shared_alignment)
        block = simt.BlockLimits(cfg.warps, cfg.barrier_slots, max_participants=cfg.warps, shared=shared)
        warp = simt.Warp(
            cfg.threads, cfg.stack_depth, block=block, selection=simt.LanePredicate(bit=0, fallback=True),
            first="smaller", leader="last", simd=SIMD(cfg.lanes),
        )
        return Lanes.threads(warp, WORDS, feedback=True)
