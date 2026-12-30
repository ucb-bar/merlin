"""Little-endian sim image from include/vta/hw_spec{,_const}.h."""

from merlin.contracts.isa.fields import bits, packed
from merlin.contracts.isa.microcode import AddressTable
from merlin.contracts.isa.packets import Packet, PacketPort

from .config import ACC, INPUT, UOP, WEIGHT


class VtaEncoding:
    # LOAD selects both the destination and its issue queue.
    microcode = ("memory", 0)
    weights   = ("memory", 1)
    inputs    = ("memory", 2)
    sums      = ("memory", 3)

    flags = packed("pop_prev", "pop_next", "push_prev", "push_next", width=1, offset=3)
    memory = (
        *flags, *packed(offset=7, memory=3, sram=16, dram=32),
        *packed(offset=64, rows=16, columns=16, stride=16, top=4, bottom=4, left=4, right=4),
    )
    program = (*flags, *packed(offset=7, reset=1, begin=UOP, end=UOP + 1, outer=14, inner=14))
    destination = packed(offset=64, dst_outer=ACC, dst_inner=ACC)
    source = 64 + 2 * ACC
    gemm = (
        *program, *destination,
        *packed(offset=source, src_outer=INPUT, src_inner=INPUT, weight_outer=WEIGHT, weight_inner=WEIGHT),
    )
    alu = (
        *program, *destination,
        *packed(offset=source, src_outer=ACC, src_inner=ACC, function=3, use_immediate=1, immediate_bits=16),
    )

    # Only the product consumes the third micro-op address.
    pair = AddressTable(32, "little", packed(dst=ACC, src=INPUT), ignored=(1 << 32) - (1 << (ACC + INPUT)))
    addresses = AddressTable(32, "little", packed(dst=ACC, src=INPUT, weight=WEIGHT))

    # The header also names multiply (4), absent from the Xilinx ALU implementation.
    minimum, maximum, add, shift = 0, 1, 2, 3

    port = PacketPort(128, "little", bits("opcode", 2, 0), (
        Packet("LOAD", 0, memory, ignored=0x3F << 58),
        Packet("STORE", 1, memory, ignored=0x3F << 58),
        Packet("GEMM", 2, gemm, ignored=1 << 63),
        Packet("FINISH", 3, flags, ignored=(1 << 128) - 128),
        Packet("ALU", 4, alu, ignored=1 << 63),
    ))
