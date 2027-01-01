"""Bit ranges shared by instruction words and source register payloads."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..formulas import Formula, all_of
from ..formulas import bits as extract
from ..views import Record


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word or a source register."""
    name: str
    offset: int
    width: int | None  # None spans a full host register
    unit: str | None = None
    maximum: int | None = None
    minimum: int | None = None
    step: int = 1
    row_store: str | None = None
    exclusive_end: bool = False

    @classmethod
    def row(cls, name: str, width: int, store: str, rows: int, *, exclusive_end: bool = False) -> OperandField:
        """An absolute local row or one-past-the-last boundary, rebound by each system instance."""
        if (not isinstance(store, str) or not store.isidentifier() or type(rows) is not int or rows < 1
                or type(exclusive_end) is not bool or type(width) is not int or width < 1):
            raise ValueError("invalid row boundary")
        limit = rows if exclusive_end else rows - 1
        if limit.bit_length() > width:
            raise ValueError("row boundary exceeds field width")
        return cls(name, 0, width, maximum=limit, row_store=store, exclusive_end=exclusive_end)

    @classmethod
    def bits(cls, name: str, high: int, low: int | None = None, *, unit: str | None = None,
             maximum: int | None = None, minimum: int | None = None, step: int = 1) -> OperandField:
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum, minimum, step)

    def renamed(self, name: str) -> OperandField:
        return replace(self, name=name)

    @property
    def bit_width(self) -> int:
        """A field in an instruction word must have a fixed size."""
        if self.width is None:
            raise ValueError(f"{self.name}: expected a fixed-width field")
        return self.width

    def domain(self, *, xlen: int) -> range:
        """The unsigned, aligned values in this field, including any declared bounds."""
        if self.step < 1:
            raise ValueError(f"{self.name}: expected a positive step")
        low = max(0, self.minimum or 0)
        high = (1 << (self.width or xlen)) - 1
        if self.maximum is not None:
            high = min(high, self.maximum)
        first = low + (-low % self.step)
        if first > high:
            raise ValueError(f"{self.name}: empty field domain")
        return range(first, high + 1, self.step)

    def accepts(self, value: object, *, xlen: int) -> bool:
        return type(value) is int and value in self.domain(xlen=xlen)

    def fits(self, value: Formula) -> Formula:
        """An asserted assignment must be in range before truncating to the destination field."""
        legal = self.domain(xlen=self.bit_width)
        bounds = (value >= legal.start, value < legal.stop)
        return all_of(*bounds, value % legal.step == 0) if legal.step != 1 else all_of(*bounds)

    def truncate(self, value: Formula) -> Formula:
        """A controller assigning to this field keeps the low bits of the value."""
        return extract(value, 0, self.bit_width)

    def record(self, *, xlen: int | None = None) -> Record:
        width = xlen if self.width is None else self.width
        if width is None:
            raise ValueError(f"{self.name}: a whole register requires a host width")
        extra = {key: value for key, value in (("unit", self.unit), ("minimum", self.minimum),
                                               ("maximum", self.maximum)) if value is not None}
        if self.row_store is not None:
            extra.update(row_store=self.row_store, exclusive_end=self.exclusive_end)
        elif self.exclusive_end:
            raise ValueError("exclusive row boundary has no storage binding")
        return {"name": self.name, "offset": self.offset, "width": width, "step": self.step, **extra}

    def fields(self) -> list[Record]:
        return [self.record()]

    def domains(self) -> list[Record]:
        return []


bits = OperandField.bits


@dataclass(frozen=True)
class Bits:
    """An inclusive slice of a named register layout."""
    high: int
    low: int

    def __post_init__(self) -> None:
        if type(self.high) is not int or type(self.low) is not int or not 0 <= self.low <= self.high:
            raise ValueError("expected inclusive high and low bit positions")


def Bit(index: int) -> Bits:
    return Bits(index, index)


class BitLayout:
    """Field names follow the drawing, in declaration order. Gaps are allowed."""

    @classmethod
    def fields(cls) -> tuple[OperandField, ...]:
        result: list[OperandField] = []
        declarations = (
            (name, span) for layout in reversed(cls.__mro__)
            if layout is not BitLayout and issubclass(layout, BitLayout)
            for name, span in vars(layout).items() if not name.startswith("_")
        )
        for name, span in declarations:
            if not isinstance(span, Bits):
                raise TypeError(f"{cls.__name__}.{name} requires a bit range")
            for field in result:
                if name == field.name:
                    raise ValueError(f"duplicate field {name}")
                if span.low < field.offset + field.bit_width and field.offset <= span.high:
                    raise ValueError(f"overlapping fields {field.name} and {name}")
            result.append(bits(name, span.high, span.low))
        if not result:
            raise ValueError("a register layout needs at least one field")
        return tuple(result)


def packed(*names: str, width: int | None = None, offset: int = 0,
           word_bits: int | None = None, **widths: int) -> tuple[OperandField, ...]:
    """Pack low to high. A fixed word size moves any straddling field to the next word."""
    if word_bits is not None and (type(word_bits) is not int or word_bits <= 0):
        raise ValueError("expected a positive word size")
    fields = []
    for name, size in [*((name, width) for name in names), *widths.items()]:
        if size is None:
            raise ValueError("provide a width for each packed field")
        if word_bits is not None:
            if size > word_bits:
                raise ValueError(f"{name} exceeds the word size")
            remaining = word_bits - offset % word_bits
            if size > remaining:
                offset += remaining
        fields.append(OperandField(name, offset, size))
        offset += size
    return tuple(fields)


@dataclass(frozen=True)
class Flags:
    """Name bits of a packed operand once, from least to most significant."""

    field: OperandField
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not self.names or len(self.names) != self.field.bit_width or len(set(self.names)) != len(self.names)
                or any(not name.isidentifier() for name in self.names)):
            raise ValueError("expected a distinct name for every flag bit")

    def mask(self, *names: str) -> int:
        if len(set(names)) != len(names) or set(names) - set(self.names):
            raise ValueError(f"duplicate or unknown flag in {names}")
        return sum(1 << self.names.index(name) for name in names)

    def decode(self, *, prefix: str = "") -> dict[str, Formula]:
        operand = Formula.symbol(self.field.name)
        return {prefix + name: extract(operand, i, 1) for i, name in enumerate(self.names)}


def payload_domain(form: Record, name: str) -> range:
    """Recover a field's legal aligned values from an exported command form."""
    (field,) = (f for r in form["registers"] for f in r["fields"] if f["name"] == name)
    return OperandField(**field).domain(xlen=field["width"])
