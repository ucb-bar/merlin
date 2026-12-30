"""One SIMT engine. SIMD width and logical thread count are independent."""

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
from merlin.contracts.hardware.divergence import (
    BlockLimits,
    LanePredicate,
    SharedPool,
    Warp,
)
from merlin.contracts.hardware.lanes import SIMD
from merlin.contracts.kernels import Kernel

from .config import VortexConfig
from .isa import VortexISA
from .nums import arithmetic


class VortexSoftware(Architecture[VortexConfig, VortexISA]):
    name = "vortex"
    unresolved = ("Operand views describe distinct registers of one warp. Issue rate and arbitration are unknown.",)

    def storage(self) -> Storage:
        return Storage.registers(self.engines.indexed, bits=32)

    def compute(self) -> Compute:
        return Compute(indexed=Kernel.words(self.isa, arithmetic(self.cfg)))

    def dataflow(self) -> Dataflow:
        cfg = self.cfg
        pool = SharedPool(cfg.shared_bytes, alignment=cfg.shared_alignment)
        limits = BlockLimits(cfg.warps, cfg.barrier_slots, max_participants=cfg.warps, shared=pool)
        threads = Warp(cfg.threads, cfg.stack_depth, first="smaller", leader="last", simd=SIMD(cfg.lanes),
                       selection=LanePredicate(bit=0, fallback=True), block=limits)
        unit = Engine("threads", tuple(k.name for k in self.engines.indexed)).on(threads)
        return dataflow(unit.feeds(unit))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({})

    def interface(self) -> Interface:
        return DirectPort(registers="scalar_register")
