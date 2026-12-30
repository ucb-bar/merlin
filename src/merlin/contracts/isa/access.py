"""Checked byte and local-row footprints shared by ISA consumers."""

from collections.abc import Iterator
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


@dataclass(frozen=True)
class WindowCopies:
    """Copy each incoming vector to earlier rows, shifting it right one vector per row.

    Copy j of row r writes [j*w, (j+1)*w) of r-j. Copies that would cross a
    partition boundary are dropped. The original row is always written.
    """

    partitions: int

    def __post_init__(self) -> None:
        if type(self.partitions) is not int or self.partitions <= 0:
            raise ValueError("expected a positive number of window partitions")

    def intervals(self, tile: LocalTiles, count: int) -> Iterator[tuple[int, int, int]]:
        """Yield half-open destination row intervals and their starting lane."""
        if type(count) is not int or count < 1 or count * tile.columns > tile.row_columns:
            raise ValueError("window copies must fit a single row")
        if tile.capacity % self.partitions:
            raise ValueError("window partitions must have equal depth")
        depth = tile.capacity // self.partitions
        end = tile.row + tile.rows
        for partition in range(tile.row // depth, (end - 1) // depth + 1):
            floor = partition * depth
            for j in reversed(range(count)):
                lo = max(tile.row - j, floor)
                hi = min(end, floor + depth) - j
                if lo < hi:
                    yield lo, hi, j * tile.columns


@dataclass(frozen=True)
class RowBands:
    """Map a logical grid of storage rows to bands with a fixed vertical pitch.

    Within each band a column occupies a run of consecutive rows. A short
    final band leaves a gap after every column. Those rows are never written.
    """

    height: int
    columns: int
    pitch: int

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 1 for x in (self.height, self.columns, self.pitch)):
            raise ValueError("row bands need a positive height, column count and pitch")

    @property
    def capacity(self) -> int:
        return (self.height + self.pitch - 1) // self.pitch * self.pitch * self.columns

    def offset(self, index: int) -> int:
        if not 0 <= index < self.height * self.columns:
            raise ValueError("logical row outside the banded layout")
        r, c = divmod(index, self.columns)
        band, lane = divmod(r, self.pitch)
        return (band * self.columns + c) * self.pitch + lane

    def intervals(self, first: int = 0) -> Iterator[tuple[int, int]]:
        full, tail = divmod(self.height, self.pitch)
        end = first + full * self.pitch * self.columns
        if not tail:
            yield first, end
            return
        yield first, end + tail
        for c in range(1, self.columns):
            lo = end + c * self.pitch
            yield lo, lo + tail
