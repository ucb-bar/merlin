"""Independent stage positions within a row store split across launch slots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..formulas import Formula
from ..views import Record
from .effect_expression import Expr


@dataclass(frozen=True)
class Rotation:
    """Each named stage advances on its own predicate after sampling its current partition."""

    storage: str
    rows: int
    advance: Mapping[str, Formula]

    def record(self) -> Record:
        if not all(isinstance(v, Formula) for v in self.advance.values()):
            raise TypeError("rotation predicates must be field equations")
        return {"storage": self.storage, "rows": self.rows, "advance": {k: str(v) for k, v in self.advance.items()}}


def rotate(storage: str, *, rows: int, **advance: Formula) -> Rotation:
    return Rotation(storage, rows, advance)


@dataclass(frozen=True)
class Partitioning:
    storage: str
    slots: int
    rows: int
    advance: dict[str, Expr]

    @classmethod
    def bind(cls, record: Record, slots: int, scope: set[str]) -> Partitioning:
        if not isinstance(record, dict) or set(record) != {"storage", "rows", "advance"}:
            raise ValueError("expected a rotating row store and stage equations")
        name, rows, stages = record["storage"], record["rows"], record["advance"]
        if (not isinstance(name, str) or not name.isidentifier() or type(rows) is not int
                or rows <= 0 or rows % slots or not isinstance(stages, dict) or not stages):
            raise ValueError("a rotating store requires stages and equally sized partitions")
        if any(not isinstance(k, str) or not k.isidentifier() or not isinstance(v, str) for k, v in stages.items()):
            raise ValueError("expected named rotation predicates")
        return cls(name, slots, rows, {key: Expr(value, scope) for key, value in stages.items()})

    def check_capacity(self, memories: Record) -> None:
        memory = memories.get(self.storage, {})
        unit = memory.get("address_unit", {})
        if (unit.get("kind") != "local_row" or not unit.get("bytes")
                or self.rows * unit["bytes"] != memory.get("bytes")):
            raise ValueError(f"{self.storage}: rotation must cover the actual row store")

    def record(self) -> Record:
        return {"storage": self.storage, "rows": self.rows, "advance": {k: v.text for k, v in self.advance.items()}}

    def sample(self, positions: dict[str, int | None], fields: Mapping[str, int | None]) -> Record:
        """Advance a complete launch atomically. Missing inputs poison only dependent positions."""
        stride = self.rows // self.slots
        before = {k: positions.get(k, 0) for k in self.advance}
        steps = {k: rule(fields) for k, rule in self.advance.items()}
        if any(step not in (None, 0, 1) for step in steps.values()):
            raise ValueError(f"{self.storage}: expected Boolean advance predicates")
        for key, step in steps.items():
            current = before[key]
            positions[key] = None if current is None or step is None else (current + step) % self.slots
        bases = {k: None if v is None else v * stride for k, v in before.items()}
        aligned = None if None in bases.values() else len(set(bases.values())) == 1
        return {"storage": self.storage, "rows_per_partition": stride, "base_rows": bases,
                "aligned": aligned, "advance": steps, "next": positions.copy()}
