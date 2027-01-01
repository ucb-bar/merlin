"""Votes and indexed reads across the active lanes of one logical warp."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from ..views import Record
from .lane_ops import RegisterPorts

if TYPE_CHECKING:
    from .rv32 import RegisterOperand


@dataclass(frozen=True)
class Vote:
    """Reduce one predicate bit, then broadcast the result to every active lane."""

    bit: int

    def all(self, predicate: RegisterOperand) -> LaneRead:
        return LaneRead("all", self, (predicate,))

    def any(self, predicate: RegisterOperand) -> LaneRead:
        return LaneRead("any", self, (predicate,))

    def uniform(self, predicate: RegisterOperand) -> LaneRead:
        return LaneRead("uniform", self, (predicate,))

    def ballot(self, predicate: RegisterOperand) -> LaneRead:
        return LaneRead("ballot", self, (predicate,))


@dataclass(frozen=True)
class Shuffle:
    """Offsets of the three lane-index fields in each thread's selector register."""

    delta: int
    clamp: int
    segment: int

    def up(self, data: RegisterOperand, selector: RegisterOperand) -> LaneRead:
        return LaneRead("up", self, (data, selector))

    def down(self, data: RegisterOperand, selector: RegisterOperand) -> LaneRead:
        return LaneRead("down", self, (data, selector))

    def xor(self, data: RegisterOperand, selector: RegisterOperand) -> LaneRead:
        return LaneRead("xor", self, (data, selector))

    def index(self, data: RegisterOperand, selector: RegisterOperand) -> LaneRead:
        return LaneRead("index", self, (data, selector))


@dataclass(frozen=True)
class LaneRead:
    operation: str
    layout: Vote | Shuffle
    sources: tuple[RegisterOperand, ...]

    def bind(self) -> Exchange:
        return Exchange(self.operation, self.layout, tuple(p.name for p in self.sources))


@dataclass(frozen=True)
class Exchange:
    operation: str
    layout: Vote | Shuffle
    sources: tuple[str, ...]

    @property
    def description(self) -> str:
        if isinstance(self.layout, Vote):
            return f"Broadcast the {self.operation} vote on bit {self.layout.bit} of the active lanes."
        return f"Shuffle by {self.operation}. An inactive or out-of-range source selects the calling lane."

    def record(self) -> Record:
        return {"operation": self.operation, "sources": list(self.sources), "layout": asdict(self.layout)}

    @classmethod
    def read(cls, mode: Record) -> Exchange:
        ports = RegisterPorts.read(mode)
        try:
            row = mode["lane_exchange"]
            op = row["operation"]
            layout: Vote | Shuffle
            if op in ("all", "any", "uniform", "ballot") and len(ports.sources) == 1:
                layout = Vote(**row["layout"])
            elif op in ("up", "down", "xor", "index") and len(ports.sources) == 2:
                layout = Shuffle(**row["layout"])
            else:
                raise ValueError("unexpected exchange operation or register count")
            rule = cls(op, layout, ports.sources)
            if row != rule.record() or any(type(x) is not int or x < 0 for x in row["layout"].values()):
                raise ValueError("invalid exchange operands or bit positions")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid lane exchange") from error
        return rule

    def check(self, width: int, xlen: int) -> None:
        if isinstance(self.layout, Vote):
            if self.layout.bit >= xlen or self.operation == "ballot" and width > xlen:
                raise ValueError("vote does not fit a register")
        else:
            bits = max(1, (width - 1).bit_length())
            starts = sorted((self.layout.delta, self.layout.clamp, self.layout.segment))
            if any(start + bits > end for start, end in zip(starts, [*starts[1:], xlen], strict=True)):
                raise ValueError("shuffle fields overlap or exceed the selector register")

    def apply(self, mask: int, columns: list[tuple[int | None, ...]]) -> tuple[int, ...]:
        """Read a snapshot of the whole warp before any destination changes."""
        data = columns[0]
        width = len(data)
        active = [i for i in range(width) if mask >> i & 1]
        def read(index: int, lane: int) -> int:
            value = columns[index][lane]
            if value is None:
                raise ValueError(f"uninitialized source at active lane {lane}")
            return value

        op = self.operation
        layout = self.layout
        if isinstance(layout, Vote):
            ballot = sum(1 << i for i in active if read(0, i) >> layout.bit & 1)
            result = {"all": ballot == mask, "any": ballot != 0, "uniform": ballot in (0, mask), "ballot": ballot}
            return (int(result[op]),) * width

        lane_mask = (1 << (width - 1).bit_length()) - 1
        result_lanes = [0] * width
        for lane in active:
            selector = read(1, lane)
            delta = selector >> layout.delta & lane_mask
            segment = selector >> layout.segment & lane_mask
            low = lane & segment
            high = low | (selector >> layout.clamp & lane_mask & ~segment)
            source = {"up": lane - delta, "down": lane + delta, "xor": lane ^ delta,
                      "index": low | (delta & ~segment)}[op]
            inside = source >= low if op == "up" else source <= high
            selected = source if inside and mask >> source & 1 else lane
            result_lanes[lane] = read(0, selected)
        return tuple(result_lanes)
