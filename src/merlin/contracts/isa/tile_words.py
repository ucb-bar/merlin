"""Tile command words with fixed bits, operands and explicitly ignored encoding fields."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from .fields import OperandField


def overlapping(words: Iterable[TileWord], known: Iterable[tuple[int, int]] = ()) -> bool:
    """Whether one 32-bit pattern belongs to two words. The known words give their mask and match."""
    seen = list(known)
    for word in words:
        if any((match ^ word.base) & mask & word.mask == 0 for mask, match in seen):
            return True
        seen.append((word.mask, word.base))
    return False


@dataclass(frozen=True)
class TileWord:
    base: int
    fields: tuple[OperandField, ...] = ()
    ignored: tuple[OperandField, ...] = ()

    def __post_init__(self) -> None:
        if type(self.base) is not int or not 0 <= self.base < 2**32:
            raise ValueError("expected a 32-bit opcode")
        if any(not isinstance(group, tuple) or not all(isinstance(f, OperandField) for f in group)
               for group in (self.fields, self.ignored)):
            raise TypeError("expected a tuple of operand fields")
        occupied = self.base
        parts = self.fields + self.ignored
        if len({f.name for f in parts}) != len(parts):
            raise ValueError("duplicate tile field")
        for field in parts:
            if field.offset < 0 or field.bit_width < 1 or field.offset + field.bit_width > 32:
                raise ValueError("tile field exceeds the word")
            mask = ((1 << field.bit_width) - 1) << field.offset
            if mask & occupied:
                raise ValueError("overlapping tile fields or nonzero operand in opcode")
            occupied |= mask
            domain = field.domain(xlen=32)
            if field in self.ignored and domain != range(1 << field.bit_width):
                raise ValueError("ignored bits must accept all patterns")

    @property
    def mask(self) -> int:
        return 0xFFFFFFFF ^ sum(((1 << f.bit_width) - 1) << f.offset for f in self.fields + self.ignored)

    def encode(self, **args: int) -> int:
        """Emit zero in ignored fields unless replaying their exact observed values."""
        required = {f.name for f in self.fields}
        if not required <= args.keys() <= required | {f.name for f in self.ignored}:
            raise ValueError("missing or extra tile operands")
        word = self.base
        for field in self.fields + self.ignored:
            value = args.get(field.name, 0)
            if not field.accepts(value, xlen=32):
                raise ValueError(f"{field.name}: invalid tile operand")
            word |= value << field.offset
        return word

    def decode(self, word: int) -> dict[str, int]:
        if type(word) is not int or not 0 <= word < 2**32 or word & self.mask != self.base:
            raise ValueError("noncanonical tile word")
        args = {f.name: word >> f.offset & ((1 << f.bit_width) - 1) for f in self.fields + self.ignored}
        self.encode(**args)
        return args


class TileOp(Enum):
    """The instruction identifier gives the spelling. This operation gives the signed panel effect."""

    set_precision = "precision"
    set_columns = "columns"
    set_rows = "rows"
    set_depth = "depth"
    accumulate_outer = "update"
    zero = "zero"
    write_row = "write_row"
    read_row = "read_row"
    broadcast = "broadcast"
    discard = "discard"

    def __call__(self, base: int, *fields: OperandField, ignored: tuple[OperandField, ...] = ()) -> tuple[TileOp, TileWord]:
        return self, TileWord(base, fields, ignored)


@dataclass(frozen=True)
class TileSetters:
    """An explicit mode pair and three extent commands for clamped tiles."""

    precision: TileWord
    rows: TileWord
    columns: TileWord
    depth: TileWord
    signed: tuple[int, int]
    readout: tuple[int, int]

    def __post_init__(self) -> None:
        if self.signed == self.readout or any(
            not isinstance(pair, tuple) or len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair)
            for pair in (self.signed, self.readout)
        ):
            raise ValueError("expected distinct tile setup modes")


@dataclass(frozen=True)
class TileEncoding:
    """Signed update and row data path. Optional slot selectors travel in a scalar register."""

    update: TileWord
    read_row: TileWord
    zero: TileWord | None = None
    write_row: TileWord | None = None
    broadcast: TileWord | None = None
    discard: TileWord | None = None
    selector_slot: OperandField | None = None
    setup: TileSetters | None = None

    def __post_init__(self) -> None:
        if self.setup is not None and not isinstance(self.setup, TileSetters):
            raise TypeError("expected tile setup words")
        slot = self.selector_slot
        if slot is not None and (not isinstance(slot, OperandField) or slot.offset < 1
                                 or slot.bit_width < 1 or slot.offset + slot.bit_width > 32):
            raise ValueError("invalid scalar tile selector")
        row = {"vector", "index"} if slot else {"vector", "index", "slot"}
        forms = [(self.update, {"lhs", "rhs", "slot"}), (self.read_row, row),
                            (self.zero, {"slot"}), (self.write_row, row),
                            (self.broadcast, {"slot", "vector"}), (self.discard, set())]
        if self.setup:
            forms.append((self.setup.precision, {"mode", "format", "result"}))
            for extent in (self.setup.rows, self.setup.columns, self.setup.depth):
                forms.append((extent, {"request", "result"}))
        for word, names in forms:
            if word is None:
                continue
            if not isinstance(word, TileWord) or {f.name for f in word.fields} != names:
                raise ValueError(f"expected tile operands {sorted(names)}")
        if overlapping(self.words):
            raise ValueError("ambiguous tile instruction patterns")

    @property
    def words(self) -> list[TileWord]:
        words = [self.update, self.read_row, self.zero, self.write_row, self.broadcast, self.discard]
        if self.setup:
            words += self.setup.precision, self.setup.rows, self.setup.columns, self.setup.depth
        return [word for word in words if isinstance(word, TileWord)]

    def selector(self, slot: int, row: int) -> int:
        field = self.selector_slot
        if type(row) is not int or not 0 <= row < 1 << (field.offset if field else 32):
            raise ValueError("invalid row selector")
        if not field:
            return row
        if not field.accepts(slot, xlen=32):
            raise ValueError("invalid slot selector")
        return row | slot << field.offset
