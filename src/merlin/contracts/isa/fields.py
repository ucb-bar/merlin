"""Bit ranges shared by instruction words and source register payloads."""

from __future__ import annotations

from dataclasses import dataclass, replace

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

    @classmethod
    def bits(cls, name: str, high: int, low: int | None = None, *, unit: str | None = None,
             maximum: int | None = None, minimum: int | None = None) -> OperandField:
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum, minimum)

    def renamed(self, name: str) -> OperandField:
        return replace(self, name=name)

    @property
    def bit_width(self) -> int:
        """A field in an instruction word must have a fixed size."""
        if self.width is None:
            raise ValueError(f"{self.name}: expected a fixed-width field")
        return self.width

    def record(self, *, xlen: int | None = None) -> Record:
        width = xlen if self.width is None else self.width
        if width is None:
            raise ValueError(f"{self.name}: a whole register requires a host width")
        extra = {key: value for key, value in (("unit", self.unit), ("minimum", self.minimum),
                                               ("maximum", self.maximum)) if value is not None}
        return {"name": self.name, "offset": self.offset, "width": width, "step": self.step, **extra}

    def fields(self) -> list[Record]:
        return [self.record()]

    def domains(self) -> list[Record]:
        return []


bits = OperandField.bits
