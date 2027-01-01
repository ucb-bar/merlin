"""Physical storage geometry. A logical view may use a different element width."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..programming import ElementFormat

KiB = 1024


@dataclass(frozen=True)
class TileEntry:
    """A rectangular block of elements held in one addressable entry."""

    rows: int
    columns: int
    element: ElementFormat

    def __post_init__(self) -> None:
        extents = self.rows, self.columns, self.element.bits
        if not all(type(n) is int and n > 0 for n in extents) or self.elements * self.element.bits % 8:
            raise ValueError("a storage entry must contain whole elements and bytes")

    @property
    def elements(self) -> int:
        return self.rows * self.columns

    @property
    def bytes(self) -> int:
        return self.elements * self.element.bits // 8


@dataclass(frozen=True)
class SRAM:
    size: int
    banks: int | None
    row_bytes: int
    rtl: str

    def __post_init__(self) -> None:
        if not all(type(v) is int and v > 0 for v in (self.size, self.row_bytes)):
            raise ValueError("memory dimensions must be positive integers")
        if self.banks is not None and (type(self.banks) is not int or self.banks < 1):
            raise ValueError("expected a positive number of banks")
        if self.size % ((self.banks or 1) * self.row_bytes):
            raise ValueError("each local memory bank must contain whole rows")

    def row_slice(self, *, unit_bytes: int) -> tuple[int, int]:
        """Bit offset and width of the row index in an address expressed in whole units."""
        if type(unit_bytes) is not int or unit_bytes < 1 or self.row_bytes % unit_bytes:
            raise ValueError("address units must divide a physical row")
        units = self.row_bytes // unit_bytes
        if units & (units - 1):
            raise ValueError("bit slicing needs a power of two address units per row")
        return units.bit_length() - 1, self.address_bits

    def lanes(self, bits: int) -> int:
        """Number of elements that exactly fill a physical row."""
        if type(bits) is not int or bits <= 0 or self.row_bytes * 8 % bits:
            raise ValueError("lane width must divide the physical row")
        return self.row_bytes * 8 // bits

    @property
    def rows(self) -> int:
        return self.size // self.row_bytes

    @property
    def address_bits(self) -> int:
        return (self.rows - 1).bit_length()

    @property
    def bank_bytes(self) -> int:
        if self.banks is None:
            raise ValueError("unknown bank partition")
        return self.size // self.banks

    @property
    def bank_rows(self) -> int:
        return self.bank_bytes // self.row_bytes


@dataclass(frozen=True)
class BankedMemory(SRAM):
    banks: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.banks is None:
            raise ValueError("expected a positive number of banks")

    @classmethod
    def from_lanes(cls, size: int, banks: int, lanes: int, bits: int, *, rtl: str) -> BankedMemory:
        """Dense rows of equal-width elements, including packed sub-byte formats."""
        if not all(type(n) is int and n > 0 for n in (lanes, bits)) or lanes * bits % 8:
            raise ValueError("a positive number of lanes must fill whole bytes")
        return cls(size, banks, lanes * bits // 8, rtl)
