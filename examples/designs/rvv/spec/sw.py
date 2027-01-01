"""Storage views for an active strip. Enclosing systems select VLEN."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes

from .config import RVV, RvvConfig
from .isa import RvvISA
from .nums import RvvMath


class RvvSoftware(LaneArchitecture[RvvConfig, RvvISA]):
    name = "rvv"
    unresolved = ("Register banking depends on the system. Completion timing remains open.",)
    port = DirectPort(registers="host")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        words = RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)
        return Lanes("vector", RVV, bits=cfg.sew, words=words, feedback=True, prefix="vector_")
