"""Each operation reads both old values before committing its result."""

from merlin.contracts.isa.lane_ops import LaneEquation
from merlin.contracts.isa.rv32 import InstructionCatalog
from merlin.contracts.numerics.words import WordOp

from .config import CONFIG
from .isa_encoding import RelayEncoding


class RelayISA(InstructionCatalog):
    encoding = RelayEncoding

    def __init__(self) -> None:
        super().__init__()
        word = self.family(self.encoding.arithmetic)
        for name, op in (("LOW", WordOp.MIN), ("SCALE", WordOp.MUL), ("DISTANCE", WordOp.SUB),
                         ("COMBINE", WordOp.ADD), ("HIGH", WordOp.MAX)):
            word(name, f"Write the {op.value} result to the selected cell.")
            self.issue.lanes(name, LaneEquation(op, "south", "north", "east", CONFIG.bits))


CATALOG = RelayISA()
ISA = CATALOG.build()
UNRESOLVED = ("No instruction timing or external memory model.",)
