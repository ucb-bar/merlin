"""One SIMT engine. SIMD width and logical thread count are independent."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware.divergence import SharedPool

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
        return Lanes.simt(
            WORDS, threads=cfg.threads, lanes=cfg.lanes, warps=cfg.warps,
            shared=SharedPool(cfg.shared_bytes, alignment=cfg.shared_alignment),
            divergence_stack=cfg.stack_depth, first_path="smaller", leader="last",
            predicate_bit=0, fallback=True, feedback=True,
            barriers=cfg.barrier_slots, participants=cfg.warps, barrier_scope="core",
        )
