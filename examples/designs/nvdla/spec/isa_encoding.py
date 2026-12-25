"""NVDLA register accesses as CSB request words.

NVDLA fetches no instructions. The host drives it with single register accesses, and the RTL
packs each one into a 50-bit request (NV_NVDLA_csb_master.v):

    {nposted, write, data[31:0], address[15:0]}

The address counts 32-bit registers, so it is the byte offset divided by four.
"""

from dataclasses import dataclass

REQUEST_BITS = 50
DATA_OFFSET, WRITE_BIT = 16, 48


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of a 32-bit register."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    step: int = 1

    def record(self):
        """The field inside the request word."""
        extra = {"unit": self.unit} if self.unit else {}
        return {"name": self.name, "offset": DATA_OFFSET + self.offset, "width": self.width, "step": self.step, **extra}


def bits(name, high, low=None, *, unit=None, step=1):
    """Inclusive (high, low) bits of the register. A single bit omits low."""
    low = high if low is None else low
    return OperandField(name, low, high - low + 1, unit, step)


def minus_one(name, high, low=0):
    """A size stored as its value minus one."""
    return bits(name, high, low, unit="count_minus_1")


def aligned(name, atom_bytes, high=31):
    """A byte address or byte stride that is a multiple of the memory atom."""
    return bits(name, high, 0, unit="byte", step=atom_bytes)


def request(offset, operands, *, write, data=0):
    """Mask and match of one access. Every bit that is not an operand is fixed."""
    free = 0
    for field in operands:
        free |= ((1 << field.width) - 1) << (DATA_OFFSET + field.offset)
    mask = ((1 << REQUEST_BITS) - 1) & ~free
    return mask, int(write) << WRITE_BIT | data << DATA_OFFSET | offset >> 2
