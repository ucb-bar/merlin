"""Any thread may update one of its two input cells in place."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes
from merlin.contracts.hardware.divergence import Warp

from .config import RelayConfig
from .isa import RelayISA
from .nums import arithmetic


class RelaySoftware(LaneArchitecture[RelayConfig, RelayISA]):
    name = "relay"
    unresolved = ("The interface has no declared memory operations.",)
    port = DirectPort(registers="cells")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        return Lanes("team", Warp(cfg.threads), bits=cfg.bits, words=arithmetic(cfg), feedback=False)
