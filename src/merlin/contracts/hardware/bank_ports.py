"""Port reservations and write queues for contiguous memory banks."""

from __future__ import annotations

from dataclasses import dataclass

from ..views import Record
from .storage import BankedMemory


@dataclass(frozen=True)
class RowWriters:
    """Each unit has a write queue feeding a shared port per bank.

    Row dependencies serialize commands. A read-bank interlock can serialize
    even disjoint rows. The arbiter need not grant a particular writer a turn.
    """

    command: str
    memory: str
    units: int
    depth: int
    stall_at: int
    in_flight: int
    interlock_read_banks: bool

    def __post_init__(self) -> None:
        if (not all(isinstance(s, str) and s.isidentifier() for s in (self.command, self.memory))
                or type(self.interlock_read_banks) is not bool
                or any(type(n) is not int or n < 1 for n in (self.units, self.depth, self.stall_at))
                or type(self.in_flight) is not int or self.in_flight < 0 or self.stall_at > self.depth):
            raise ValueError("invalid banked row writers")

    @classmethod
    def read(cls, raw: Record) -> RowWriters:
        try:
            return cls(**raw)
        except TypeError as error:
            raise ValueError("expected row writer queue geometry") from error

    def bank_rows(self, memories: Record, commands: set[str]) -> int:
        storage = memories.get(self.memory, {})
        if self.command not in commands or storage.get("bank_mapping") != "contiguous_rows":
            raise ValueError("row writers require a known command and contiguous banks")
        width = storage["address_unit"]["bytes"]
        rows, remainder = divmod(storage["bytes"], storage["banks"] * width)
        if remainder or not rows:
            raise ValueError("row writer banks must contain whole rows")
        return rows

    def contend(self, bank_rows: int, first: tuple[range, range], second: tuple[range, range]) -> bool:
        """Could a blocked writer fill its queue before all its pipeline stages stop?"""
        if self.units == 1 or self.stall_at + self.in_flight <= self.depth:
            return False
        a, b = first
        c, d = second
        if max(len(b), len(d)) <= self.depth:
            return False

        def overlaps(x: range, y: range) -> bool:
            return x.start < y.stop and y.start < x.stop

        def banks(rows: range) -> range:
            return range(rows.start // bank_rows, (rows.stop - 1) // bank_rows + 1)

        if overlaps(b, c) or overlaps(b, d) or overlaps(a, d):
            return False
        if self.interlock_read_banks and overlaps(banks(a), banks(c)):
            return False
        return overlaps(banks(b), banks(d))


@dataclass(frozen=True)
class Occupancy:
    """A half-open port reservation relative to instruction issue."""

    after: int
    cycles: int = 1

    def __post_init__(self) -> None:
        if type(self.after) is not int or self.after < 0 or type(self.cycles) is not int or self.cycles < 1:
            raise ValueError("expected a nonnegative start and positive port occupancy")


@dataclass(frozen=True)
class BankPort:
    """One shared read/write port per contiguous bank. Each access fits one bank."""

    memory: str
    banks: int
    bank_rows: int
    row_bytes: int
    uses: dict[str, Occupancy]
    wrap_scalar: bool = False
    align_scalar_down: bool = False

    def __post_init__(self) -> None:
        if type(self.wrap_scalar) is not bool or type(self.align_scalar_down) is not bool:
            raise ValueError("expected a scalar address policy")
        if not isinstance(self.memory, str) or not self.memory.isidentifier():
            raise ValueError("expected a banked memory name")
        if any(type(n) is not int or n < 1 for n in (self.banks, self.bank_rows, self.row_bytes)):
            raise ValueError("expected positive bank geometry")
        if not self.uses or any(not isinstance(use, Occupancy) for use in self.uses.values()):
            raise ValueError("each instruction must declare a port occupancy")

    @classmethod
    def contiguous(cls, memory: str, geometry: BankedMemory, *, wrap_scalar: bool = False,
                   align_scalar_down: bool = False, **uses: Occupancy) -> BankPort:
        return cls(memory, geometry.banks, geometry.bank_rows, geometry.row_bytes, uses,
                   wrap_scalar, align_scalar_down)

    def scalar_address(self, address: int, size: int) -> int:
        """Select a scalar lane in the installed storage, including any wired aliases."""
        if type(size) is not int or size <= 0:
            raise ValueError("expected a positive scalar access size")
        capacity = self.banks * self.bank_rows * self.row_bytes
        if self.wrap_scalar:
            address &= (1 << (capacity - 1).bit_length()) - 1
        if self.align_scalar_down:
            address -= address % size
        self.bank(address // self.row_bytes, (address + size - 1) // self.row_bytes + 1)
        return address

    def scalar_bank(self, address: int) -> int:
        return self.scalar_address(address, 1) // self.row_bytes // self.bank_rows

    @classmethod
    def read(cls, raw: Record) -> BankPort:
        try:
            uses = {name: Occupancy(**use) for name, use in raw["uses"].items()}
            return cls(**{**raw, "uses": uses})
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("expected a bank port and instruction occupancies") from error

    def check(self, memories: Record, commands: set[str]) -> None:
        storage = memories.get(self.memory, {})
        if (storage.get("banks") != self.banks or
                storage.get("bytes") != self.banks * self.bank_rows * self.row_bytes):
            raise ValueError(f"{self.memory}: bank port disagrees with physical memory")
        if unknown := self.uses.keys() - commands:
            raise ValueError(f"{self.memory}: unknown access instructions {sorted(unknown)}")

    def bank(self, start: int, end: int) -> int:
        if (type(start) is not int or type(end) is not int or
                not 0 <= start < end <= self.banks * self.bank_rows):
            raise ValueError(f"{self.memory}: invalid row interval [{start}, {end})")
        bank = start // self.bank_rows
        if (end - 1) // self.bank_rows != bank:
            raise ValueError(f"{self.memory}: access crosses banks")
        return bank
