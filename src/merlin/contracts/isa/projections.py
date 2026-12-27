"""Recover physical interfaces common to every described numerical case."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeVar

from ..formulas import Formula
from ..views import Record
from .equations import Address, Bytes, Rows, Transfer
from .operands import results

T = TypeVar("T")


def _common(values: Iterable[T], description: str) -> T:
    items = list(values)
    if not items or any(item != items[0] for item in items[1:]):
        raise ValueError(f"missing or inconsistent {description}")
    return items[0]


def _direct(value: object) -> str:
    match value:
        case ["this", str(name)] if name.isidentifier():
            return name
    raise ValueError(f"expected a direct field, got {value}")


def cases(instructions: list[Record], command: str) -> list[Record]:
    """Resolve a single available form. Never pick a convenient alternative implicitly."""
    op, = (op for op in instructions if op["id"] == command)
    form, = op.get("payloads") or [op]
    if form.get("availability") in ("reserved", "disabled") or not form.get("cases"):
        raise ValueError(f"{command}: no available equations")
    rules: list[Record] = form["cases"]
    return rules


@dataclass(frozen=True)
class RowDMA:
    """Geometry of one rectangular host/local transfer shared by all its guarded cases."""

    direction: Literal["load", "store"]
    address: Formula
    row: Formula
    rows: Formula
    columns: Formula
    pitch: Formula

    @classmethod
    def derive(cls, variants: list[Record], *, direction: Literal["load", "store"], memory: str,
               setting: tuple[str, ...] | tuple[str, int], port: Formula) -> RowDMA:
        if direction not in ("load", "store"):
            raise ValueError("invalid transfer direction")
        geometry = []
        for case in variants:
            if case["op"] not in ("move", "rescale"):
                raise ValueError("expected a move or conversion")
            src, = (r for r in case["reads"] if isinstance(r, dict))
            dst, = case["writes"]
            host, local = (src, dst) if direction == "load" else (dst, src)
            if (host["memory"] != "host" or local["memory"] != memory or any(
                    tile.get("transposed") or tile.get("through") or tile.get("accumulate") for tile in (src, dst))
                    or local.get("stride") is not None or host.get("rows") is not None or host.get("columns") is not None):
                raise ValueError("expected a direct rectangular transfer")
            pitch = host["stride"]
            if not isinstance(pitch, list) or pitch[:-1] != ["last", *setting] or not isinstance(pitch[-1], str):
                raise ValueError("host pitch reads a different setting")
            geometry.append((_direct(host["at"]), _direct(local["at"]), _direct(local["rows"]),
                             _direct(local["columns"]), pitch[-1]))
        address, row, rows, columns, field = _common(geometry, "transfer geometry")
        return cls(direction, Formula.symbol(address), Formula.symbol(row), Formula.symbol(rows),
                   Formula.symbol(columns), getattr(port, field))

    def local(self, memory: str, *, requires: Formula, copy_fields: tuple[Formula, ...] = ()) -> Record:
        tile = {"memory": memory, "row": self.row, "rows": self.rows, "columns": self.columns}
        effect: Record = {"requires": requires, "writes" if self.direction == "load" else "reads": [tile]}
        if copy_fields:
            effect["copy_fields"] = [self.pitch, *copy_fields]
        return effect

    def host(self, name: str, element: Bytes) -> Transfer:
        return Transfer(name, Address(self.address), Bytes(self.columns * element.value),
                        Rows(self.rows), Bytes(self.pitch))


@dataclass(frozen=True)
class BlockOutputs:
    """Two dependent results share one input, a common block size and physical size constraints."""

    src: Formula
    dst: Formula
    scales: Formula
    rows: Formula
    columns: Formula
    elements: int
    multiple: int
    limit: int

    @classmethod
    def derive(cls, variants: list[Record]) -> BlockOutputs:
        signatures = []
        for case in variants:
            (op, sources, codes), (other, shared, scales) = results(case)
            if not codes or not scales or (op, other) != ("block_codes", "block_scales") or sources != shared:
                raise ValueError("expected codes and scales of the same input")
            src, = sources
            block = case["block"]
            m, n = block["rows"], block["columns"]
            if (src["memory"] != codes["memory"] or scales["memory"] != "host" or block["order"] != "block_major"
                    or scales["stride"] != m or scales["columns"] != m
                    or scales["rows"] != ["//", n, block["elements"]]):
                raise ValueError("unsupported block output layout")
            signatures.append((_direct(src["at"]), _direct(codes["at"]), _direct(scales["at"]),
                               _direct(m), _direct(n), block["elements"], block["multiple"], block["limit"]))
        src_name, dst_name, base, rows, cols, size, multiple, limit = _common(signatures, "block output geometry")
        if any(type(n) is not int or n <= 0 for n in (size, multiple, limit)):
            raise ValueError("invalid block dimensions")
        return cls(Formula.symbol(src_name), Formula.symbol(dst_name), Formula.symbol(base),
                   Formula.symbol(rows), Formula.symbol(cols), size, multiple, limit)
