"""The BF16 view and the three bank services share their backing SRAM declarations."""

from spec import ppa
from dataclasses import dataclass

from spec import MemoryInterface
from lib.blocks.bank_service import BankService


@dataclass(frozen=True)
class MatrixRegisterView:
    """BF16 lane i occupies byte lanes 2i and 2i+1 of the same physical MREG row."""
    memory: MemoryInterface
    rows: int

    read_row = ppa.Profile.SRAM_READ
    write_row = ppa.Profile.SRAM_WRITE

    def __post_init__(self):
        if self.rows < 1 or self.memory.depth % self.rows or self.memory.data_bits % 16:
            raise ValueError("a register must have whole rows and whole BF16 lanes")

    @property
    def lanes(self):
        return self.memory.data_bits // 16

    def location(self, register, row):
        """For B banks and T tile rows, (g,r) maps to (g % B, T * (g // B) + r)."""
        group, bank = divmod(register, self.memory.banks)
        if register < 0 or not 0 <= row < self.rows or (group + 1) * self.rows > self.memory.depth:
            raise IndexError((register, row))
        return bank, group * self.rows + row

    @ppa.observe(read_row)
    def load(self, bank, addr):
        bank, row = self.location(bank, addr)
        raw = self.memory.load(bank=bank, addr=row)
        return [raw[2 * i] | (raw[2 * i + 1] << 8) for i in range(self.lanes)]

    @ppa.observe(write_row)
    def store(self, bank, addr, value):
        bank, row = self.location(bank, addr)
        if len(value) != self.lanes:
            raise ValueError("a BF16 write fills one physical MREG row")
        raw = [byte for lane in value for byte in (lane & 255, (lane >> 8) & 255)]
        return self.memory.store(bank=bank, addr=row, value=raw)


class InstructionMemoryService(BankService):
    arbitration = ppa.Profile.CONTROL

    @ppa.observe(arbitration)
    def grants(self, pending):
        if "fetch" in pending and "host" in pending and pending["host"].data is None:
            return ("fetch",)
        return tuple(pending)


class MatrixRegisterService(BankService):
    arbitration = ppa.Profile.CONTROL

    @ppa.observe(arbitration)
    def grants(self, pending):
        reads = sum(req.data is None for req in pending.values())
        assert reads <= 1 and len(pending) - reads <= 1
        return tuple(pending)


class VectorMemoryService(BankService):
    priority = ("scalar.write", "vector.write", "scalar.read", "vector.read", "dma.write", "dma.read", "host.a")

    arbitration = ppa.Profile.CONTROL

    @ppa.observe(arbitration)
    def grants(self, pending):
        local = ("scalar.write", "vector.write", "scalar.read", "vector.read")
        assert sum(port in pending for port in local) <= 1
        return tuple(port for port in self.panel.port_priority if port in pending)[:1]
