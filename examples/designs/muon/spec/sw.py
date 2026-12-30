"""One warp, with integer and floating views of the same register operands."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware.divergence import BlockLimits, LanePredicate, Warp
from merlin.contracts.kernels import Kernel

from .config import MuonConfig
from .isa import MuonISA
from .nums import WORDS, floating, multiply_add


class MuonSoftware(LaneArchitecture[MuonConfig, MuonISA]):
    name = "muon"
    unresolved = (
        "Integer and floating views share physical registers. Their capacities cannot be added.",
        "Address translation, cache coherence and physical execution timing require separate evidence.",
    )
    port = DirectPort(registers="scalar_register")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        # Synchronizer.scala shares the same counters across the cluster.
        block = BlockLimits(cfg.warps, barrier_ids=16, max_participants=16, barrier_scope="cluster")
        warp = Warp(
            cfg.threads, cfg.stack_depth,
            first="taken", leader="first", uniform_frame=True,
            selection=LanePredicate(bit=0, fallback=True), block=block,
        )
        add, sub, mul = floating(cfg)
        fp = (
            Kernel.lanes("add_float32", add, self.isa["FADD_S"]),
            Kernel.lanes("sub_float32", sub, self.isa["FSUB_S"]),
            Kernel.lanes("mul_float32", mul, self.isa["FMUL_S"]),
            Kernel.lanes("fmadd_s", multiply_add(cfg, dynamic=False), self.isa["FMADD_S"]),
            Kernel.lanes("fmadd_s_dyn", multiply_add(cfg, dynamic=True), self.isa["FMADD_S_DYN"]),
        )
        return Lanes(
            "threads", warp, bits=WORDS.word.bits, words=WORDS.threads(warp.width),
            feedback=True, suffix="_int32", extra=fp,
        )
