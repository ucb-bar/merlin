"""Issue-to-retirement paths over the queues and memories instantiated in sys.build."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from lib.ips.processors import HostCPU
from lib.protocols.rocc import payloads
from .isa_encoding import XLEN

if TYPE_CHECKING:
    from .sys import Gemmini


RoCCCommand, RoCCResponse = payloads(xlen=XLEN)


@dataclass(frozen=True)
class GemminiArchitecture:
    system: "Gemmini"
    host: HostCPU
    host_interface = "RoCC custom-3"

    @classmethod
    def bind(cls, system, platform):
        if system.dma.local is not system.local or system.execute_controller.local is not system.local:
            raise ValueError("DMA and mesh must share local memory")
        if system.lsu.reader is not system.dma.reader or system.lsu.writer is not system.dma.writer:
            raise ValueError("LSU requests and credits must use the DMA row ports")
        return cls(system, HostCPU.select(platform, HostCPU.Rocket, HostCPU.BOOM))

    @property
    def rocc(self):
        """Custom instruction word and rs1/rs2 payloads supplied by the host."""
        return self.system.isa

    @property
    def dispatch(self):
        """(producer, command FIFO, consumer, completion FIFO, recipient) for each engine."""
        s = self.system
        return {name: (s.issue, s.requests[name], consumer, s.replies[name], s.issue)
                for name, consumer in (("load", s.lsu), ("execute", s.execute_controller), ("store", s.lsu))}

    @property
    def storage(self):
        s = self.system
        return {"host_memory": s.dma.host, "scratchpad": s.local.scratchpad, "accumulator": s.local.accumulator}

    @property
    def memory_ports(self):
        return {"ptw": self.system.dma.translation, "tilelink": self.system.dma.bus}

    @property
    def row_ports(self):
        """LSU issues on each request FIFO. DMA reports per-command credits on its return FIFOs."""
        return {"load": self.system.dma.reader, "store": self.system.dma.writer}
