"""One warp, with integer and floating views of the same register operands."""

from merlin.contracts.architecture import (
    Architecture,
    Compute,
    DirectPort,
    Execution,
    Interface,
    Storage,
    Transfers,
)
from merlin.contracts.dataflow import Dataflow, Engine, dataflow
from merlin.contracts.hardware.divergence import BlockLimits, LanePredicate, Warp
from merlin.contracts.kernels import Kernel

from .config import MuonConfig
from .isa import MuonISA
from .nums import floating, integer, multiply_add


class MuonSoftware(Architecture[MuonConfig, MuonISA]):
    name = "muon"
    unresolved = (
        "Integer and floating views share physical registers. Their capacities cannot be added.",
        "Address translation, cache coherence and physical execution timing require separate evidence.",
    )

    def storage(self) -> Storage:
        return Storage.registers(self.engines.indexed, bits=32)

    def compute(self) -> Compute:
        add, sub, mul = floating(self.cfg)
        return Compute(indexed=(
            *Kernel.words(self.isa, integer(self.cfg), suffix="_int32"),
            Kernel.lanes("add_float32", add, self.isa["FADD_S"]),
            Kernel.lanes("sub_float32", sub, self.isa["FSUB_S"]),
            Kernel.lanes("mul_float32", mul, self.isa["FMUL_S"]),
            Kernel.lanes("fmadd_s", multiply_add(self.cfg, dynamic=False), self.isa["FMADD_S"]),
            Kernel.lanes("fmadd_s_dyn", multiply_add(self.cfg, dynamic=True), self.isa["FMADD_S_DYN"]),
        ))

    def dataflow(self) -> Dataflow:
        modes = tuple(k.name for k in self.engines.indexed)
        # Synchronizer.scala shares the same counters across the cluster.
        limits = BlockLimits(max_warps=self.cfg.warps, barrier_ids=16, max_participants=16, barrier_scope="cluster")
        threads = Warp(self.cfg.threads, self.cfg.stack_depth, first="taken", leader="first", uniform_frame=True,
                       selection=LanePredicate(bit=0, fallback=True), block=limits)
        unit = Engine("threads", modes).on(threads)
        return dataflow(unit.feeds(unit))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({})

    def interface(self) -> Interface:
        return DirectPort(registers="scalar_register")
