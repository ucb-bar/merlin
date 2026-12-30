"""Single-ported contiguous memory banks in a software issue model."""

from __future__ import annotations

from dataclasses import dataclass

from ..views import Record
from .storage import BankedMemory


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

    def __post_init__(self) -> None:
        if type(self.wrap_scalar) is not bool:
            raise ValueError("expected a scalar address policy")
        if not isinstance(self.memory, str) or not self.memory.isidentifier():
            raise ValueError("expected a banked memory name")
        if any(type(n) is not int or n < 1 for n in (self.banks, self.bank_rows, self.row_bytes)):
            raise ValueError("expected positive bank geometry")
        if not self.uses or any(not isinstance(use, Occupancy) for use in self.uses.values()):
            raise ValueError("each instruction must declare a port occupancy")

    @classmethod
    def contiguous(cls, memory: str, geometry: BankedMemory, *, wrap_scalar: bool = False,
                   **uses: Occupancy) -> BankPort:
        return cls(memory, geometry.banks, geometry.bank_rows, geometry.row_bytes, uses, wrap_scalar)

    def scalar_location(self, address: int) -> tuple[int, int]:
        """Return the physical row and byte within it, honoring scalar address wrapping."""
        if self.wrap_scalar:
            capacity = self.banks * self.bank_rows * self.row_bytes
            address &= (1 << (capacity - 1).bit_length()) - 1
        row, offset = divmod(address, self.row_bytes)
        self.bank(row, row + 1)  # Some encodable addresses fall outside installed storage.
        return row, offset

    def scalar_bank(self, address: int) -> int:
        row, _ = self.scalar_location(address)
        return row // self.bank_rows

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
