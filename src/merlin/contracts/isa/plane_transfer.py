"""The source and destination of a strided load into a persistent byte plane."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache

from ..formulas import Formula, all_of, implies, maximum, select
from ..views import Record
from .effect_expression import Expr
from .issue_rules import LoadPlane

_FIELDS = ("selector", "base", "start", "rows", "width", "pitch", "gated")


@dataclass(frozen=True)
class PlaneGeometry:
    """Compile the same geometry into host footprints and concrete transfer checks."""

    base: Formula
    width: Formula
    rows: Formula
    pitch: Formula
    end: Formula
    bounds: Formula
    bank: Formula

    @classmethod
    def bind(cls, rule: LoadPlane) -> PlaneGeometry:
        names = (rule.selector, rule.base, rule.start, rule.rows, rule.width, rule.pitch, rule.gated)
        return _geometry(names, len(rule.planes), rule.alignment, rule.capacity, rule.banks, rule.address_bits)


@lru_cache(maxsize=128)
def _geometry(names: tuple[str, ...], planes: int, beat: int, capacity: int, banks: int, address_bits: int) -> PlaneGeometry:
    if type(address_bits) is not int or not 0 < address_bits <= 64:
        raise ValueError("invalid plane address width")
    selector, base, start, count, width, stride, gated = map(Formula.symbol, names)
    rows = maximum(count, 1)
    pitch = select(stride == 0, width, stride)
    stop = start + rows * width
    bank = capacity // banks
    end = base + (rows - 1) * pitch + width
    bounds = all_of(selector < planes, width >= beat, gated <= 1, stop <= capacity, end <= 1 << address_bits,
                    *(field % beat == 0 for field in (base, start, width, stride)))
    within = implies(gated, start // bank == (stop - 1) // bank)
    return PlaneGeometry(base, width, rows, pitch, end, bounds, within)


@lru_cache(maxsize=128)
def _expressions(planes: int, beat: int, capacity: int, banks: int, address_bits: int) -> tuple[Expr, Expr, Expr, Expr]:
    shape = _geometry(_FIELDS, planes, beat, capacity, banks, address_bits)

    def checked(expression: Formula) -> Expr:
        return Expr(str(expression), set(_FIELDS))

    return checked(shape.bounds), checked(shape.bank), checked(shape.rows), checked(shape.pitch)


@dataclass(frozen=True)
class PlaneTransfer:
    """A strided sequence of host rows written contiguously at a local byte offset."""

    plane: str
    base: int
    pitch: int
    width: int
    rows: int
    start: int
    bank_bytes: int
    gated: bool

    @classmethod
    def resolve(cls, rule: Record, fields: Mapping[str, int], *, address_bits: int | None = None) -> PlaneTransfer:
        """Use the standalone bus unless a different receiver link is bound."""
        values = {key: fields.get(rule[key]) for key in _FIELDS}
        if any(type(v) is not int or v < 0 for v in values.values()):
            raise ValueError("incomplete or negative byte-plane fields")
        bounds, bank, count, stride = _expressions(
            len(rule["planes"]), rule["alignment"], rule["capacity"], rule["banks"],
            rule["address_bits"] if address_bits is None else address_bits)
        if bounds(values) != 1:
            raise ValueError("invalid plane bounds or alignment")
        if bank(values) != 1:
            raise ValueError("gated transfer crosses a bank")
        rows, pitch = count(values), stride(values)
        if rows is None or pitch is None:
            raise ValueError("unknown plane dimensions")
        return cls(rule["planes"][fields[rule["selector"]]], fields[rule["base"]], pitch,
                   fields[rule["width"]], rows, fields[rule["start"]], rule["capacity"] // rule["banks"],
                   bool(fields[rule["gated"]]))

    @property
    def stop(self) -> int:
        return self.start + self.rows * self.width

    @property
    def bank(self) -> int:
        return self.start // self.bank_bytes

    def spans(self) -> Iterator[tuple[int, int, int]]:
        """Host address, destination byte offset and useful bytes for each row."""
        for i in range(self.rows):
            yield self.base + i * self.pitch, self.start + i * self.width, self.width

    def record(self) -> Record:
        return {"plane": self.plane, "destination": [self.start, self.stop], "gated": self.gated,
                "source": {"address": self.base, "pitch": self.pitch, "rows": self.rows, "width": self.width}}
