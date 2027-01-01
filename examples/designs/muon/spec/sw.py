"""One warp, with integer and floating views of the same register operands."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware.divergence import BlockLimits, LanePredicate, Warp
from merlin.contracts.kernels import Kernel

from .config import MuonConfig
from .isa import MuonISA
from .nums import WORDS


class MuonSoftware(LaneArchitecture[MuonConfig, MuonISA]):
    name = "muon"
    unresolved = (
        "Integer and floating views share physical registers. Their capacities cannot be added.",
        "Global address translation, cache coherence and physical execution timing require separate evidence.",
    )
    port = DirectPort(registers="scalar_register")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        # Rename.scala reserves x0 and signals overflow on the final counter value.
        block = BlockLimits(
            cfg.warps, rename_slots=cfg.physical_registers - 2,
            barrier_scope="cluster", barrier_ids=16, max_participants=16,
        )
        warp = Warp(
            cfg.threads, cfg.stack_depth,
            first="taken", uniform_frame=True,
            branch="any", leader="first",
            selection=LanePredicate(bit=0, fallback=True), block=block,
        )
        floating = Kernel.pointwise(self.isa, FADD_S="add_float32", FSUB_S="sub_float32", FMUL_S="mul_float32")
        return Lanes.threads(warp, WORDS, feedback=True, suffix="_int32", extra=floating)
