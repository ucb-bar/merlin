"""Bit ranges shared by instruction words and source register payloads."""

from dataclasses import dataclass, replace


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
    def bits(cls, name, high, low=None, *, unit=None, maximum=None, minimum=None):
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum, minimum)

    def renamed(self, name):
        return replace(self, name=name)

    def record(self, *, xlen=None):
        width = xlen if self.width is None else self.width
        if width is None:
            raise ValueError(f"{self.name}: a whole register requires a host width")
        extra = {key: value for key, value in (("unit", self.unit), ("minimum", self.minimum),
                                               ("maximum", self.maximum)) if value is not None}
        return {"name": self.name, "offset": self.offset, "width": width, "step": self.step, **extra}

    def fields(self):
        return [self.record()]

    def domains(self):
        return []


bits = OperandField.bits
