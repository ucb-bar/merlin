"""Each operation reads both old values before committing its result."""

from merlin.contracts.isa.rv32 import InstructionCatalog
from merlin.contracts.isa.vector_ops import Lane

from .config import CONFIG
from .isa_encoding import RelayEncoding

north, south, east = Lane(RelayEncoding.north), Lane(RelayEncoding.south), Lane(RelayEncoding.east)


class RelayISA(InstructionCatalog, encoding=RelayEncoding):
    lane_bits = CONFIG.bits

    class Arithmetic:
        LOW      = south.write(north.minimum(east, signed=True))
        SCALE    = south.write(north * east)
        DISTANCE = south.write(north - east)
        COMBINE  = south.write(north + east)
        HIGH     = south.write(north.maximum(east, signed=True))


UNRESOLVED = ("No instruction timing or external memory model.",)
