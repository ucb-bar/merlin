"""Any thread may update one of its two input cells in place."""

from merlin.contracts.architecture import Architecture, Compute, DirectPort, Execution, Interface, Storage, Transfers
from merlin.contracts.dataflow import Dataflow, Engine, dataflow
from merlin.contracts.hardware.divergence import Warp
from merlin.contracts.kernels import Kernel

from .config import RelayConfig
from .isa import RelayISA
from .nums import arithmetic


class RelaySoftware(Architecture[RelayConfig, RelayISA]):
    name = "relay"
    unresolved = ("The interface has no declared memory operations.",)

    def storage(self) -> Storage:
        return Storage.registers(self.engines.indexed, bits=self.cfg.bits)

    def compute(self) -> Compute:
        return Compute(indexed=Kernel.words(self.isa, arithmetic(self.cfg)))

    def dataflow(self) -> Dataflow:
        operations = tuple(k.name for k in self.engines.indexed)
        return dataflow(Engine("team", operations).on(Warp(self.cfg.threads)))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({})

    def interface(self) -> Interface:
        return DirectPort(registers="cells")
