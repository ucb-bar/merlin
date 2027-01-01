"""Project local row intervals from the same launch equations as the host transfers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..formulas import Formula
from ..views import Record
from .effect_expression import Expr
from .equations import Rows, Scalar


@dataclass(frozen=True)
class RowUse:
    """A contiguous operand or a minimum capacity independent of the starting row."""

    operand: str
    direction: Literal["read", "write", "capacity"]
    store: str
    start: Rows | None
    count: Rows
    when: Formula | None = None
    requires: Formula | None = None
    visits: Scalar | None = None

    def __post_init__(self) -> None:
        if self.direction not in ("read", "write", "capacity") or not self.operand.isidentifier() or not self.store.isidentifier():
            raise ValueError("expected a named row operand, direction and store")
        if self.direction == "capacity" and (self.start is not None or self.visits is not None):
            raise ValueError("capacity does not specify an address or visits")
        if not isinstance(self.count, Rows) or self.direction != "capacity" and not isinstance(self.start, Rows):
            raise TypeError("local offsets and extents must be in rows")
        if any(term is not None and not isinstance(term, Formula) for term in (self.when, self.requires)):
            raise TypeError("expected a symbolic row guard")
        if (self.visits is not None and not isinstance(self.visits, Formula)
                and (type(self.visits) is not int or self.visits <= 0)):
            raise ValueError("expected a positive row visit count")

    @classmethod
    def capacity(cls, store: str, count: Rows, *, requires: Formula | None = None) -> RowUse:
        """Minimum live storage, even when the hardware chooses the backing rows."""
        return cls(store, "capacity", store, None, count, requires=requires)

    def record(self) -> Record:
        return {"operand": self.operand, "direction": self.direction, "store": self.store,
                **({"start": str(self.start.value)} if self.start is not None else {}), "count": str(self.count.value),
                **({"visits": str(self.visits)} if self.visits is not None else {}),
                "requires": str(self.requires) if self.requires is not None else "1",
                "when": str(self.when) if self.when is not None else "1"}


@dataclass(frozen=True)
class BoundRows:
    operand: str
    direction: str
    store: str
    start: Expr | None
    count: Expr
    when: Expr
    requires: Expr
    visits: Expr | None

    @classmethod
    def bind(cls, declarations: list[Record], scope: set[str]) -> tuple[BoundRows, ...]:
        result = []
        seen = set()
        for row in declarations:
            capacity = row.get("direction") == "capacity"
            fields = set(row) if capacity else set(row) - {"visits", "start"}
            if (fields != {"operand", "direction", "store", "count", "when", "requires"}
                    or not capacity and (row["direction"] not in ("read", "write") or "start" not in row)
                    or not all(isinstance(row[k], str) and row[k].isidentifier() for k in ("store", "operand"))
                    or row["operand"] in seen):
                raise ValueError("expected distinct named local operands with start, count and guard")
            seen.add(row["operand"])
            result.append(cls(row["operand"], row["direction"], row["store"],
                              None if capacity else Expr(row["start"], scope), Expr(row["count"], scope), Expr(row["when"], scope),
                              Expr(row["requires"], scope), Expr(row["visits"], scope) if "visits" in row else None))
        return tuple(result)

    def evaluate(self, env: Mapping[str, int | None], relative: set[str]) -> Record:
        def value(expr: Expr) -> int | None:
            return None if expr.names & relative else expr(env)

        item: Record = {"operand": self.operand, "direction": self.direction, "store": self.store}
        active = value(self.when)
        if active is None:
            return {**item, "status": "unknown_guard"}
        if not active:
            return {**item, "status": "inactive"}
        if not value(self.requires):
            return {**item, "status": "unproved_conditions"}
        count = value(self.count)
        if count is None:
            return {**item, "status": "unknown_range"}
        if self.start is None:
            return {**item, "status": "resolved" if count > 0 else "invalid_range", "required_rows": count}
        start = value(self.start)
        if start is None:
            return {**item, "status": "unknown_range"}
        visits = value(self.visits) if self.visits else None
        if visits is not None and visits > 0:
            item["visits"] = visits
        # Keep the untruncated address. A wrapping or negative range is evidence of a bad assignment.
        return {**item, "status": "resolved" if count > 0 and start >= 0 else "invalid_range",
                "rows": [start, start + count]}


def project_rows(rows: tuple[BoundRows, ...], env: Mapping[str, int | None], relative: set[str]) -> Record:
    """Keep capacity checks separate from the operands of an ordered trace."""
    uses: list[Record] = []
    capacity: list[Record] = []
    for row in rows:
        target = capacity if row.direction == "capacity" else uses
        target.append(row.evaluate(env, relative))
    return {"uses": uses, "reused_rows": reused_rows(uses), **({"capacity": capacity} if capacity else {})}


def reused_rows(uses: list[Record]) -> list[Record]:
    """A write/read intersection needs ordering evidence unless the operation permits destructive updates."""
    reads = [u for u in uses if u["direction"] == "read" and u["status"] == "resolved"]
    result = []
    for write in uses:
        if write["direction"] != "write" or write["status"] != "resolved":
            continue
        for read in reads:
            if read["store"] != write["store"]:
                continue
            low = max(read["rows"][0], write["rows"][0])
            high = min(read["rows"][1], write["rows"][1])
            if low < high:
                result.append({"store": read["store"], "reader": read["operand"], "writer": write["operand"],
                               "rows": [low, high]})
    return result
