"""NVDLA register accesses as CSB request words.

NVDLA fetches no instructions. The host drives it with single register accesses, and the RTL packs each one into a 50-bit
request (NV_NVDLA_csb_master.v)::

    {nposted, write, data[31:0], address[15:0]}


The address counts 32-bit registers, so it is the byte offset divided by four. The hardware ignores the data of a read.
"""

from dataclasses import dataclass

REQUEST_BITS = 50
DATA_OFFSET, WRITE_BIT = 16, 48


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of a 32-bit register. The name is the one in NVIDIA's register file, in lower case."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    step: int = 1

    @property
    def mask(self):
        return ((1 << self.width) - 1) << self.offset

    def value(self, register):
        """The field in the value of its register."""
        return register >> self.offset & (1 << self.width) - 1

    def record(self):
        """The field inside the request word."""
        extra = {"unit": self.unit} if self.unit else {}
        return {"name": self.name, "offset": DATA_OFFSET + self.offset, "width": self.width, "step": self.step, **extra}


def bits(name, high, low=None, *, unit=None, step=1):
    """Inclusive (high, low) bits of the register. A single bit omits low."""
    low = high if low is None else low
    return OperandField(name, low, high - low + 1, unit, step)


def word(name, unit=None):
    """A field that takes the whole register."""
    return bits(name, 31, 0, unit=unit)


def minus_one(name, high, low=0):
    """A size stored as its value minus one."""
    return bits(name, high, low, unit="count_minus_1")


def aligned(name, step):
    """A byte address or byte stride that is a multiple of the memory atom."""
    return bits(name, 31, 0, unit="byte", step=step)


def flags(high, *names):
    """Single bits next to each other, the last name at the highest bit."""
    return tuple(bits(name, high - len(names) + 1 + place) for place, name in enumerate(names))


def request(offset, operands, *, write):
    """Mask and match of one access. Every bit that is not an operand is fixed to 0."""
    free = 0
    for field in operands:
        free |= field.mask << DATA_OFFSET
    return ((1 << REQUEST_BITS) - 1) & ~free, int(write) << WRITE_BIT | offset >> 2
