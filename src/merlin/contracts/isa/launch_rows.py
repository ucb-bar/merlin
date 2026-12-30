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
    """A named contiguous operand. An inactive port has no address obligation."""

    operand: str
    direction: Literal["read", "write"]
    store: str
    start: Rows
    count: Rows
    when: Formula | None = None
    requires: Formula | None = None
    visits: Scalar | None = None

    def __post_init__(self) -> None:
        if self.direction not in ("read", "write") or not self.operand.isidentifier() or not self.store.isidentifier():
            raise ValueError("expected a named row operand, direction and store")
        if not isinstance(self.start, Rows) or not isinstance(self.count, Rows):
            raise TypeError("local offsets and extents must be in rows")
        if any(term is not None and not isinstance(term, Formula) for term in (self.when, self.requires)):
            raise TypeError("expected a symbolic row guard")
        if (self.visits is not None and not isinstance(self.visits, Formula)
                and (type(self.visits) is not int or self.visits <= 0)):
            raise ValueError("expected a positive row visit count")

    def record(self) -> Record:
        return {"operand": self.operand, "direction": self.direction, "store": self.store,
                "start": str(self.start.value), "count": str(self.count.value),
                **({"visits": str(self.visits)} if self.visits is not None else {}),
                "requires": str(self.requires) if self.requires is not None else "1",
                "when": str(self.when) if self.when is not None else "1"}


@dataclass(frozen=True)
class BoundRows:
    operand: str
    direction: str
    store: str
    start: Expr
    count: Expr
    when: Expr
    requires: Expr
    visits: Expr | None

    @classmethod
    def bind(cls, declarations: list[Record], scope: set[str]) -> tuple[BoundRows, ...]:
        result = []
        seen = set()
        for row in declarations:
            if (set(row) - {"visits"} != {"operand", "direction", "store", "start", "count", "when", "requires"}
                    or row["direction"] not in ("read", "write")
                    or not all(isinstance(row[k], str) and row[k].isidentifier() for k in ("store", "operand"))
                    or row["operand"] in seen):
                raise ValueError("expected distinct named local operands with start, count and guard")
            seen.add(row["operand"])
            result.append(cls(row["operand"], row["direction"], row["store"],
                              Expr(row["start"], scope), Expr(row["count"], scope), Expr(row["when"], scope),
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
        start, count = value(self.start), value(self.count)
        if start is None or count is None:
            return {**item, "status": "unknown_range"}
        visits = value(self.visits) if self.visits else None
        if visits is not None and visits > 0:
            item["visits"] = visits
        # Keep the untruncated address. A wrapping or negative range is evidence of a bad assignment.
        return {**item, "status": "resolved" if count > 0 and start >= 0 else "invalid_range",
                "rows": [start, start + count]}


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
