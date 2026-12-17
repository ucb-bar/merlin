"""Checked byte and local-row footprints shared by ISA consumers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StridedBytes:
    """A finite rectangle in a byte-addressed storage space."""

    address: int
    rows: int
    stride: int
    width: int

    def __post_init__(self):
        if any(type(n) is not int for n in (self.address, self.rows, self.stride, self.width)):
            raise ValueError("byte footprint requires integer coordinates")
        if self.rows < 1 or self.width < 1:
            raise ValueError("byte footprint requires a nonempty tile")

    @property
    def bounds(self) -> tuple[int, int]:
        last = self.address + (self.rows - 1) * self.stride
        return min(self.address, last), max(self.address, last) + self.width

    def within(self, begin: int, end: int) -> bool:
        lo, hi = self.bounds
        return begin <= lo < hi <= end

    def intervals(self):
        for row in range(self.rows):
            first = self.address + row * self.stride
            yield first, first + self.width


@dataclass(frozen=True)
class LocalTiles:
    """An operand's row rectangles in bank-flattened, prefix-addressed storage."""

    row: int
    rows: int
    columns: int
    capacity: int
    row_columns: int
    block_stride: int | None = None

    def __post_init__(self):
        dimensions = (self.row, self.rows, self.columns, self.capacity, self.row_columns)
        if (any(type(value) is not int for value in dimensions)
                or self.row < 0 or min(dimensions[1:]) < 1):
            raise ValueError("invalid local tile extent")
        if self.block_stride is not None and (type(self.block_stride) is not int or self.block_stride < 0):
            raise ValueError("invalid local tile block stride")
        if self.blocks > 1 and (self.block_stride is None or self.block_stride < self.rows):
            raise ValueError("unknown or overlapping local tile blocks")
        if self.row + (self.blocks - 1) * (self.block_stride or 0) + self.rows > self.capacity:
            raise ValueError("local tile exceeds storage depth")

    @property
    def blocks(self) -> int:
        return (self.columns + self.row_columns - 1) // self.row_columns

    def intervals(self):
        for block in range(self.blocks):
            first = self.row + block * (self.block_stride or 0)
            yield first, first + self.rows, min(self.row_columns, self.columns - block * self.row_columns)
