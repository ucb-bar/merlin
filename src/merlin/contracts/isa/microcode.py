"""Expand bounded, nested affine walks over a table of local addresses."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field, replace
from inspect import signature
from itertools import product
from math import prod
from typing import Literal

from ..formulas import Formula, Symbols
from ..indexed import Equation
from ..views import Record
from .encoding import decode, encode, padding, validate_modes
from .fields import OperandField, packed


@dataclass(frozen=True)
class Repeat:
    count: int
    strides: tuple[int, ...]


@dataclass(frozen=True)
class AddressTable:
    width: int
    byteorder: Literal["little", "big"]
    columns: tuple[OperandField, ...]
    ignored: int = 0

    def __post_init__(self) -> None:
        if (type(self.width) is not int or self.width % 8 or self.byteorder not in ("little", "big")
                or type(self.ignored) is not int or self.ignored < 0 or not self.columns
                or sum(c.bit_width for c in self.columns) + self.ignored.bit_count() != self.width):
            raise ValueError("expected an explicitly partitioned address word")
        validate_modes([self._mode()])

    @classmethod
    def packed(cls, width: int, byteorder: Literal["little", "big"], **columns: int) -> AddressTable:
        """Low-to-high address fields with unused high bits ignored."""
        if type(width) is not int or any(type(w) is not int or w <= 0 for w in columns.values()):
            raise ValueError("expected positive address widths")
        used = sum(columns.values())
        if used > width or not 0 < width <= 128:
            raise ValueError("address columns exceed the table word")
        return cls(width, byteorder, packed(**columns), ignored=(1 << width) - (1 << used))

    def _mode(self) -> Record:
        mode = {"id": "addresses", "encoding": "word", "width": self.width, "priority": 0,
                "mask": 0, "match": 0, "operands": [f.record() for f in self.columns]}
        padding(mode, ignored=self.ignored)
        return mode

    def pack(self, addresses: tuple[int, ...]) -> bytes:
        """Encode one canonical row with zero in every ignored bit."""
        fields = {c.name: address for c, address in zip(self.columns, addresses, strict=True)}
        word = encode((self._mode(),), "addresses", fields)
        return word.to_bytes(self.width // 8, self.byteorder)

    def walk(self, image: bytes, begin: int, end: int, *loops: Repeat,
             limit: int = 65536) -> Iterator[tuple[int, ...]]:
        """Visit rows in [begin, end) inside each loop nest. Refuse to infer aliasing on overflow."""
        size = self.width // 8
        if (not isinstance(image, bytes) or len(image) % size or type(begin) is not int or type(end) is not int
                or begin < 0 or end < 0):
            raise ValueError("invalid address table range")
        if any(type(loop.count) is not int or loop.count < 0 or len(loop.strides) != len(self.columns)
               or any(type(step) is not int for step in loop.strides) for loop in loops):
            raise ValueError("expected one integer stride per address")
        visits = max(end - begin, 0) * prod(loop.count for loop in loops)
        if type(limit) is not int or not 0 <= visits <= limit:
            raise ValueError("address expansion exceeds visit budget")
        if not visits:
            return
        if end > len(image) // size:
            raise ValueError("invalid address table range")
        modes = [self._mode()]
        rows = []
        for offset in range(begin * size, end * size, size):
            _, fields = decode(modes, int.from_bytes(image[offset:offset + size], self.byteorder))
            rows.append(tuple(fields[c.name] for c in self.columns))
        for point in product(*(range(loop.count) for loop in loops)):
            offsets = [sum(i * loop.strides[j] for i, loop in zip(point, loops, strict=True))
                       for j in range(len(self.columns))]
            for row in rows:
                addresses = tuple(a + b for a, b in zip(row, offsets, strict=True))
                if not all(c.accepts(a, xlen=self.width) for c, a in zip(self.columns, addresses, strict=True)):
                    raise ValueError("address outside declared domain")
                yield addresses


@dataclass(frozen=True)
class Broadcast:
    """Replace a source tile with a decoded scalar. The hardware may still read the row."""

    column: str
    enable: str
    field: str
    bits: int
    signed: bool
    reads_row: bool

    def __post_init__(self) -> None:
        if (not all(isinstance(x, str) and x.isidentifier() for x in (self.column, self.enable, self.field))
                or type(self.bits) is not int or self.bits <= 0 or self.bits > 64
                or type(self.signed) is not bool or type(self.reads_row) is not bool):
            raise ValueError("invalid broadcast declaration")

    def scalar(self, fields: dict[str, int]) -> int | None:
        if self.enable not in fields or type(fields[self.enable]) is not int or fields[self.enable] not in (0, 1):
            raise ValueError("expected a one-bit broadcast enable")
        if not fields[self.enable]:
            return None
        value = fields.get(self.field)
        if type(value) is not int or not 0 <= value < 1 << self.bits:
            raise ValueError("missing or invalid broadcast bits")
        if self.signed and value >= 1 << (self.bits - 1):
            return value - (1 << self.bits)
        return value


@dataclass(frozen=True)
class AddressProgram:
    """Bind table columns in port order to loop counts and per-column strides in a packet."""

    memory: str
    table: AddressTable
    begin: str
    end: str
    loops: tuple[tuple[str, tuple[str, ...]], ...]
    operands: tuple[str, ...] = ()
    select: tuple[str, int] | None = None
    broadcast: Broadcast | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.table, AddressTable) or not isinstance(self.loops, tuple)
                or any(not isinstance(steps, tuple) or len(steps) != len(self.table.columns)
                       for _, steps in self.loops)):
            raise ValueError("each loop needs one stride field per address")
        if not all(isinstance(x, str) and x.isidentifier() for x in (self.memory, *self.fields)):
            raise ValueError("expected named storage and address fields")

        columns = tuple(field.name for field in self.table.columns)
        if (not isinstance(self.operands, tuple) or not all(isinstance(x, str) for x in self.operands)
                or self.operands and sorted(self.operands) != sorted(columns)):
            raise ValueError("expected a permutation of address columns in equation input order")
        if self.select is not None and (not isinstance(self.select, tuple) or len(self.select) != 2
                                        or not isinstance(self.select[0], str) or not self.select[0].isidentifier()
                                        or type(self.select[1]) is not int or self.select[1] < 0):
            raise ValueError("expected a packet selector field and value")
        if self.broadcast is not None and (not isinstance(self.broadcast, Broadcast)
                                           or self.broadcast.column not in columns[1:]):
            raise ValueError("broadcast must bind a source address column")

    @property
    def order(self) -> tuple[int, ...]:
        """The first address is the destination. Equations can read it in any argument position."""
        columns = tuple(field.name for field in self.table.columns)
        return tuple(columns.index(key) for key in self.operands or (*columns[1:], columns[0]))

    def selected(self, fields: dict[str, int]) -> bool:
        if self.select is None:
            return True
        value = fields.get(self.select[0])
        return type(value) is int and value == self.select[1]

    @property
    def fields(self) -> tuple[str, ...]:
        return self.begin, self.end, *(f for count, strides in self.loops for f in (count, *strides))

    def walk(self, fields: dict[str, int], image: bytes) -> Iterator[tuple[int, ...]]:
        if not self.selected(fields):
            raise ValueError("packet does not select the requested address program")
        if not set(self.fields) <= fields.keys():
            raise ValueError("missing address program fields")
        loops = (Repeat(fields[n], tuple(fields[f] for f in steps)) for n, steps in self.loops)
        return self.table.walk(image, fields[self.begin], fields[self.end], *loops)

    def record(self) -> Record:
        row: Record = {
            "memory": self.memory, "width": self.table.width, "byteorder": self.table.byteorder,
            "columns": [field.record() for field in self.table.columns], "begin": self.begin, "end": self.end,
            "loops": [[count, list(strides)] for count, strides in self.loops],
        }
        if self.table.ignored:
            row["ignored"] = self.table.ignored
        if self.operands:
            row["operands"] = list(self.operands)
        if self.select is not None:
            row["select"] = list(self.select)
        if self.broadcast:
            row["broadcast"] = asdict(self.broadcast)
        return row

    @classmethod
    def read(cls, row: Record) -> AddressProgram:
        try:
            table = AddressTable(row["width"], row["byteorder"], tuple(OperandField(**c) for c in row["columns"]),
                                 row.get("ignored", 0))
            program = cls(row["memory"], table, row["begin"], row["end"],
                          tuple((count, tuple(strides)) for count, strides in row["loops"]),
                          tuple(row.get("operands", ())), tuple(row["select"]) if "select" in row else None,
                          Broadcast(**row["broadcast"]) if "broadcast" in row else None)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid address program") from error
        if row != program.record():
            raise ValueError("unexpected address program fields")
        return program


@dataclass(frozen=True)
class TileValue:
    """A loaded operand. Its address is a table column plus one stride for each enclosing loop."""

    memory: str
    column: str
    strides: tuple[str, ...]
    broadcast: Broadcast | None = None

    def or_immediate(self, value: Formula, *, when: Formula, bits: int, signed: bool, reads_row: bool) -> TileValue:
        """Use a packet immediate instead of the row. The hardware may still read the row."""
        return replace(self, broadcast=Broadcast(self.column, str(when), str(value), bits, signed, reads_row))


@dataclass
class _Trace:
    counts: list[str] = field(default_factory=list)
    source: tuple[str, str, str] = ("", "", "")
    inside: bool = False
    loads: list[TileValue] = field(default_factory=list)
    stores: list[tuple[TileValue, tuple[Equation, tuple[TileValue, ...]]]] = field(default_factory=list)


_ACTIVE: ContextVar[_Trace | None] = ContextVar("packet loops", default=None)


@dataclass(frozen=True)
class TileMemory:
    """A memory as the loops of one packet see it. Slicing selects micro-ops, load and store move tiles."""

    name: str
    trace: _Trace

    def __getitem__(self, rows: slice) -> tuple[str, str, str]:
        if rows.step is not None or not isinstance(rows.start, Formula) or not isinstance(rows.stop, Formula):
            raise ValueError("expected micro-ops from a begin to an end field, in ascending order")
        return self.name, str(rows.start), str(rows.stop)

    def load(self, addr: Formula) -> TileValue:
        self.trace.loads.append(self._at(addr))
        return self.trace.loads[-1]

    def store(self, addr: Formula, value: tuple[Equation, tuple[TileValue, ...]]) -> None:
        self.trace.stores.append((self._at(addr), value))

    def _at(self, address: Formula) -> TileValue:
        node, terms = address.node, []
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            terms.append(ast.unparse(node.right))
            node = node.left
        terms.append(ast.unparse(node))
        columns = [term.removeprefix("uop.") for term in terms if term.startswith("uop.")]
        products = [sorted(term.split(" * "), key=lambda x: not x.startswith("step")) for term in terms if "uop." not in term]
        steps = {pair[0]: pair[1] for pair in products if len(pair) == 2}
        names = [f"step{i}" for i in range(len(self.trace.counts))]
        if not self.trace.inside or len(columns) != 1 or len(steps) != len(products) or sorted(steps) != names:
            raise ValueError(f"{self.name}[{address}]: expected a micro-op column plus one stride for each loop")
        return TileValue(self.name, columns[0], tuple(steps[name] for name in names))


def temporal(extent: Formula | tuple[str, str, str]) -> Iterator[Formula]:
    """Run iterations one after another, over a packet count or a range of micro-ops. Cycles are not declared."""
    trace = _ACTIVE.get()
    if trace is None or trace.source[0]:
        raise ValueError("repetition loops enclose one micro-op loop of a packet")
    if isinstance(extent, Formula):
        trace.counts.append(str(extent))
        yield Formula.symbol(f"step{len(trace.counts) - 1}")
    else:
        trace.source, trace.inside = extent, True
        yield Symbols().uop
        trace.inside = False


def trace_packet(table: AddressTable, body: Callable[..., None], select: tuple[str, int] | None,
                 ) -> tuple[Equation, tuple[str, ...], str, AddressProgram]:
    """Run body(packet, *memories) once with symbolic indices. Each argument after the packet names its memory."""
    trace = _Trace()
    context = copy_context()
    context.run(_ACTIVE.set, trace)
    context.run(body, Symbols(), *(TileMemory(name, trace) for name in list(signature(body).parameters)[1:]))
    if len(trace.stores) != 1:
        raise ValueError("expected one tile update")
    target, (equation, operands) = trace.stores[0]
    columns = [column.name for column in table.columns]
    rows = {row.column: row for row in operands}
    immediates = [row.broadcast for row in operands if row.broadcast]
    if target.column != columns[0] or rows.get(target.column) != target:
        raise ValueError("expected one update that reads and writes the first address column")
    if sorted(rows) != sorted(columns) or not len(trace.loads) == len(operands) == len(columns) or len(immediates) > 1:
        raise ValueError("expected one loaded operand for each address column and at most one immediate")
    loops = tuple((count, tuple(rows[key].strides[i] for key in columns)) for i, count in enumerate(trace.counts))
    program = AddressProgram(trace.source[0], table, *trace.source[1:], loops, tuple(rows), select, *immediates)
    return equation, tuple(row.memory for row in operands), target.memory, program
