"""Storage views for an active strip. Enclosing systems select VLEN."""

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
from merlin.contracts.kernels import Kernel

from .config import RVV, RvvConfig
from .isa import RvvISA
from .nums import arithmetic


class RvvSoftware(Architecture[RvvConfig, RvvISA]):
    name = "rvv"
    unresolved = ("Physical vector register banking and completion are unknown.",)

    def storage(self) -> Storage:
        return Storage.registers(self.engines.indexed, bits=self.cfg.sew)

    def compute(self) -> Compute:
        return Compute(indexed=Kernel.words(self.isa, arithmetic(self.cfg), prefix="vector_"))

    def dataflow(self) -> Dataflow:
        modes = tuple(k.name for k in self.engines.indexed)
        unit = Engine("vector", modes).on(RVV)
        return dataflow(unit.feeds(unit))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({})

    def interface(self) -> Interface:
        return DirectPort(registers="host")
