"""Little-endian Xilinx packet ABI from include/vta/hw_spec{,_const}.h."""

from merlin.contracts.isa.fields import bits, packed
from merlin.contracts.isa.microcode import AddressTable
from merlin.contracts.isa.packets import Packet, PacketPort

from .config import ACC, INPUT, UOP, WEIGHT


def packet(name: str, opcode: int, **payload: int) -> Packet:
    # The C interface packs whole bitfields into successive uint64_t words.
    fields = packed("pop_prev", "pop_next", "push_prev", "push_next", width=1, offset=3, word_bits=64, **payload)
    return Packet(name, opcode, fields, ignored="padding")


def micro_op(**indices: int) -> AddressTable:
    unused = (1 << 32) - (1 << sum(indices.values()))
    return AddressTable(32, "little", packed(**indices), ignored=unused)


MEMORY = {
    "memory": 3, "sram": 16, "dram": 32, "rows": 16, "columns": 16, "stride": 16,
    "top": 4, "bottom": 4, "left": 4, "right": 4,
}
PROGRAM = {
    "reset": 1, "begin": UOP, "end": UOP + 1, "outer": 14, "inner": 14,
    "dst_outer": ACC, "dst_inner": ACC,
}


class VtaEncoding:
    immediate_bits = 16

    # LOAD selects both the destination and its issue queue.
    microcode = ("memory", 0)
    weights   = ("memory", 1)
    inputs    = ("memory", 2)
    sums      = ("memory", 3)

    port = PacketPort(128, "little", bits("opcode", 2, 0), (
        packet("LOAD",   0, **MEMORY),
        packet("STORE",  1, **MEMORY),
        packet("GEMM",   2, **PROGRAM, src_outer=INPUT, src_inner=INPUT, weight_outer=WEIGHT, weight_inner=WEIGHT),
        packet("FINISH", 3),
        packet("ALU",    4, **PROGRAM, src_outer=ACC, src_inner=ACC, function=3, use_immediate=1, immediate_bits=immediate_bits),
    ))

    # Only the product consumes the third micro-op address.
    addresses = micro_op(dst=ACC, src=INPUT, weight=WEIGHT)
    pair = micro_op(dst=ACC, src=INPUT)

    # The header also names multiply (4), absent from the Xilinx ALU implementation.
    minimum, maximum, add, shift = 0, 1, 2, 3
