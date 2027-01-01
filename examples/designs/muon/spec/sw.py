"""One warp, with integer and floating views of the same register operands."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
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
        floating = Kernel.pointwise(self.isa, FADD_S="add_float32", FSUB_S="sub_float32", FMUL_S="mul_float32")
        return Lanes.simt(
            WORDS, threads=cfg.threads, warps=cfg.warps, rename_slots=cfg.rename_slots,
            divergence_stack=cfg.stack_depth, first_path="taken", leader="first",
            branch="any", uniform_frame=True, predicate_bit=0, fallback=True,
            barriers=16, participants=16, barrier_scope="cluster",
            feedback=True, suffix="_int32", extra=floating,
        )
