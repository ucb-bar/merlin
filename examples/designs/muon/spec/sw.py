"""One warp, with integer and floating views of the same register operands."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware import divergence as simt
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
        block = simt.BlockLimits(
            cfg.warps, barrier_ids=16, max_participants=16, barrier_scope="cluster", rename_slots=cfg.rename_slots,
        )
        warp = simt.Warp(
            cfg.threads, cfg.stack_depth, block=block, selection=simt.LanePredicate(bit=0, fallback=True),
            first="taken", leader="first", branch="any", uniform_frame=True,
        )
        floating = Kernel.pointwise(self.isa, FADD_S="add_float32", FSUB_S="sub_float32", FMUL_S="mul_float32")
        return Lanes.threads(warp, WORDS, feedback=True, suffix="_int32", extra=floating)
