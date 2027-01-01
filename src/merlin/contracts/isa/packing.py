"""Physical groups on tiled axes and whole-beat transfers of packed tables."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..formulas import Formula, all_of, ceil_div, maximum, negate
from ..numerics.declarations import LUT
from ..views import Record
from .effects import footprint
from .equations import (
    Address,
    Axis,
    BeatAxis,
    Bytes,
    ConditionalTransfer,
    Equations,
    PairedRows,
    Rows,
    Scalar,
    Transfer,
    walk,
)
from .fields import OperandField
from .projections import RowDMA


def _check_width(bits: int | None) -> None:
    if bits is not None and (type(bits) is not int or not 0 < bits <= 64):
        raise ValueError("expected a positive address width up to 64 bits")


def _fits(address: Formula, size: Scalar, beat: int, bits: int) -> Formula:
    return all_of(address % beat == 0, address + size <= 1 << bits)


@dataclass(frozen=True)
class PitchedPlane:
    """Zero pitch means contiguous rows. A zero count transfers one row."""

    address: OperandField
    pitch: OperandField
    count: OperandField
    address_bits: int | None = None
    beat_bytes: int | None = None

    def __post_init__(self) -> None:
        fields = (self.address, self.pitch, self.count)
        if len({f.name for f in fields}) != 3 or any(f.bit_width <= 0 for f in fields):
            raise ValueError("expected distinct fixed-width plane fields")
        _check_width(self.address_bits)

    def rows(self, value: Formula) -> Formula:
        return maximum(self.count.truncate(value), 1)

    def read(
        self, name: str, base: Formula, width: Bytes, *, stride: Formula, rows: Formula, when: Formula,
        requires: Formula | None = None,
    ) -> ConditionalTransfer:
        pitch = self.pitch.truncate(stride)
        distance = Bytes(pitch + (pitch == 0) * width.value)
        if self.address_bits is not None:
            end = base + (rows - 1) * distance.value + width.value
            fits = all_of(self.address.fits(base), self.pitch.fits(stride), end <= 1 << self.address_bits)
            requires = fits if requires is None else all_of(requires, fits)
        transfer = Transfer(name, Address(self.address.truncate(base)), width, Rows(rows), distance)
        return transfer.when(when, requires=requires)


@dataclass(frozen=True)
class PairAxis:
    """An optional pair shares one iteration. A final singleton leaves half a group unused."""

    tiles: Formula
    paired: Formula
    lanes: Formula

    def __post_init__(self) -> None:
        if not all(isinstance(x, Formula) for x in (self.tiles, self.paired, self.lanes)):
            raise TypeError("pairing requires symbolic tile count, selector and lane count")

    @property
    def iterations(self) -> Formula:
        return self.paired * ceil_div(self.tiles, 2) + (1 - self.paired) * self.tiles

    @property
    def width(self) -> Formula:
        return (1 + self.paired) * self.lanes

    @property
    def unused(self) -> Formula:
        return self.paired * (self.tiles % 2) * self.lanes

    def padding(self, tail: Formula) -> Formula:
        """The controller counts tail lanes modulo the widest group."""
        return (tail + self.unused) % (2 * self.lanes)


@dataclass(frozen=True, kw_only=True)
class PackedTable:
    """An integral number of entries per table, rounded once per transfer."""

    entries: int
    beat_bytes: int
    count_bits: int
    null_disables: bool
    capacity: Bytes | None = None
    address_bits: int | None = None
    command: str | None = None

    def __post_init__(self) -> None:
        if self.capacity is not None and not isinstance(self.capacity, Bytes):
            raise TypeError("table capacity must be in bytes")
        if type(self.null_disables) is not bool:
            raise TypeError("expected explicit null-address behavior")
        _check_width(self.address_bits)
        if any(type(x) is not int or x <= 0 for x in (self.entries, self.beat_bytes, self.count_bits)):
            raise ValueError("expected a positive table size, beat size and count width")

    @classmethod
    def banks(
        cls, command: str, lut: LUT, *, full: Formula, half: Formula, beat_bytes: int, count_bits: int, address_bits: int,
    ) -> tuple[PackedTable, PackedTable]:
        """Direct loads fill one bank. Optional loads address one half and treat null as absent."""
        direct = cls(
            command=command, entries=lut.entries, beat_bytes=beat_bytes, count_bits=count_bits, null_disables=False,
        )
        optional = replace(direct, null_disables=True, address_bits=address_bits)
        return direct.buffer(tables=full, entry_bits=lut.entry_bits), optional.buffer(tables=half, entry_bits=lut.entry_bits)

    def buffer(self, *, tables: Scalar, entry_bits: int) -> PackedTable:
        """Size a storage window by its native encoding. A request may use a different width."""
        if type(entry_bits) is not int or entry_bits <= 0 or (self.entries * entry_bits) % 8:
            raise ValueError("expected a whole number of bytes per native table")
        if not isinstance(tables, Formula) and (type(tables) is not int or tables < 0):
            raise ValueError("expected a nonnegative table capacity")
        return replace(self, capacity=Bytes(tables * (self.entries * entry_bits // 8)))

    def _transfer(self, name: str, address: Formula, count: Formula, width: Scalar) -> tuple[Transfer, Formula]:
        if not isinstance(width, Formula) and (type(width) is not int or width < 1):
            raise ValueError("expected a positive entry bit width")
        if self.entries % 8:
            beats = ceil_div(count * self.entries * width, 8 * self.beat_bytes)
        else:
            beats = ceil_div(count * (self.entries // 8) * width, self.beat_bytes)
        size = beats * self.beat_bytes
        fits = beats < 1 << self.count_bits
        if self.address_bits is not None:
            fits = all_of(fits, _fits(address, size, self.beat_bytes, self.address_bits))
        if self.capacity is not None:
            fits = all_of(fits, size <= self.capacity.value)
        return Transfer(name, Address(address), Bytes(size)), fits

    def at(self, name: str, base: Formula, *, books: Formula, bits: Formula) -> TableRead:
        """Attach this table to an operand under the name of its request. A null base means no table."""
        if not self.null_disables or self.command is None:
            raise ValueError("an operand table needs a load command and null-address suppression")
        return TableRead(self, name, base, books, bits)

    def request(self, name: str, address: Formula, count: Formula, width: Scalar) -> ConditionalTransfer:
        """One conditional request for all tables, independent of the number of beats."""
        if not self.null_disables:
            raise ValueError("a nullable table request needs null-address suppression")
        transfer, fits = self._transfer(name, address, count, width)
        return transfer.when(address != 0, requires=fits)

    def read(self, name: str, address: Formula, count: Formula, width: Scalar) -> Record:
        if self.null_disables:
            return self.request(name, address, count, width).record()
        transfer, fits = self._transfer(name, address, count, width)
        return transfer.record(requires=fits)


@dataclass(frozen=True)
class TableRead:
    table: PackedTable
    name: str
    base: Formula
    books: Formula
    bits: Formula

    def request(self) -> ConditionalTransfer:
        return self.table.request(self.name, self.base, self.books, self.bits)


@dataclass(frozen=True)
class TileWrite:
    """Two-dimensional block strides. Only full column tiles can emit a second beat."""

    rows: Axis
    columns: BeatAxis

    def __post_init__(self) -> None:
        if (
            not isinstance(self.rows, Axis)
            or isinstance(self.rows, BeatAxis)
            or not isinstance(self.columns, BeatAxis)
        ):
            raise TypeError("expected a row axis and a two-beat column axis")

    def emit(
        self,
        port: PairedRows,
        name: str,
        address: Formula,
        *,
        rows: Formula,
        tail: str,
        tail_rows: Formula,
        offset_limit: Formula,
        requires: tuple[Formula, ...],
    ) -> tuple[Record, ...]:
        if not isinstance(self.rows.count, Formula):
            raise TypeError("the final tile needs a symbolic row count")
        last_row = self.rows.count - 1
        last_column = self.columns.count - 1
        last = last_row * self.rows.pitch.value + last_column * self.columns.pitch.value
        bound = last < offset_limit
        return port.blocks(
            name,
            address,
            rows=rows,
            tail=tail,
            tail_rows=tail_rows,
            block=Axis(last_row, self.rows.pitch),
            outer=(self.columns,),
            requires=all_of(*requires, bound) if requires else bound,
        )


@dataclass(frozen=True)
class Sideband:
    """Auxiliary bus beats. A retained write cursor needs a reset to bound a new stream."""

    name: str
    base: Formula
    length: Bytes
    beat_bytes: int
    address_bits: int | None = None
    cursor_reset: Formula | None = None

    def __post_init__(self) -> None:
        _check_width(self.address_bits)
        if type(self.beat_bytes) is not int or self.beat_bytes < 1:
            raise ValueError("expected a positive sideband beat")
        if not isinstance(self.length, Bytes) or not isinstance(self.base, Formula):
            raise TypeError("expected a symbolic base and byte count")

    def write(self, when: Formula) -> Record:
        size = ceil_div(self.length.value, self.beat_bytes) * self.beat_bytes
        fits = None if self.address_bits is None else _fits(self.base, size, self.beat_bytes, self.address_bits)
        region = walk(self.name, self.base, width=Bytes(size), when=when, requires=fits)
        if self.cursor_reset is not None:
            region["cursor_reset"] = self.cursor_reset
        return region


@dataclass(frozen=True)
class InterleavedRows:
    """A pair of equal-width beats separated by half of the row pitch."""

    width: Bytes
    pitch: Bytes

    def __post_init__(self) -> None:
        if not isinstance(self.width, Bytes) or not isinstance(self.pitch, Bytes):
            raise TypeError("interleaved widths and pitches must be bytes")
        if isinstance(self.pitch.value, int) and (self.pitch.value == 0 or self.pitch.value % 2):
            raise ValueError("expected a positive even pitch")

    def port(self, split: Formula, second: Formula, *, when: Formula | None = None) -> PairedRows:
        return PairedRows(
            split=split,
            width=self.width,
            pitch=self.pitch,
            offset=Bytes(self.pitch.value // 2),
            when=when,
            second_when=second,
        )


@dataclass(frozen=True, kw_only=True)
class DualReadout:
    """A row store selecting raw bytes or an interleaved conversion on a shared port.

    Bind the three local equation names explicitly. Only complete converted rows
    use the second beat. Auxiliary streams have their own write predicates.
    """

    select: Formula
    rows: Formula
    columns: Formula
    raw: str
    converted: str
    max_bytes: int
    lanes: Formula

    def __post_init__(self) -> None:
        symbols = {str(f) for f in (self.select, self.rows, self.columns)}
        if len(symbols) != 3 or not all(n.isidentifier() for n in symbols):
            raise ValueError("expected three distinct local symbols")
        if type(self.max_bytes) is not int or self.max_bytes < 1:
            raise ValueError("expected a positive raw row limit")

    def writes(
        self,
        source: RowDMA,
        *,
        selector: Formula,
        pitch: Bytes,
        port: InterleavedRows,
        split: Formula,
        second: Formula,
        mode: Equations,
        requires: Formula,
        auxiliary: tuple[Record, ...] = (),
    ) -> Record:
        if source.direction != "store":
            raise ValueError("a readout requires a store port")
        values = Equations(
            {
                str(self.select): selector,
                str(self.rows): source.rows,
                str(self.columns): source.columns,
            },
            mode,
        )
        addr = Address(source.address)
        raw = Transfer(self.raw, addr, Bytes(self.columns), Rows(self.rows), pitch)
        paired = port.port(split, all_of(self.select, self.columns == self.lanes, second), when=self.select)
        return footprint(
            raw.when(negate(self.select), requires=self.columns <= self.max_bytes),
            *paired.pair(
                self.converted, addr, self.rows, requires=all_of(self.columns >= 1, self.columns <= self.lanes)
            ),
            *auxiliary,
            requires=requires,
            values=values,
        )
