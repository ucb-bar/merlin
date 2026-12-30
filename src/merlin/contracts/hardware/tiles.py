"""Register-fed signed outer products. Commands identify logical events, independent of encoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal

from ..indexed import Axis, Equation, Tensor, accumulate, outer_product, sum_over
from ..isa.tile_words import TileEncoding
from ..views import Record
from .lanes import VectorMode


class TileIssue(StrEnum):
    """How the enclosing vector machine participates in matrix dispatch."""

    DECODED = "already_issued"
    NONEMPTY_VECTOR = "nonempty_vector"  # A positive length enables the full panel, never a short product.


@dataclass(frozen=True)
class TileControl:
    """Control registers for the element mode and the extents of a clamped product."""

    precision: str
    rows: str
    columns: str
    depth: str
    writes_on_width_change: int = 1

    def __post_init__(self) -> None:
        if type(self.writes_on_width_change) is not int or self.writes_on_width_change < 1:
            raise ValueError("expected a positive number of precision writes")


@dataclass(frozen=True)
class PanelReads:
    """Traversal and advertised read intent for a fixed panel, in accepted issues."""

    inner: Literal["lhs", "rhs"]
    lhs_release: Literal["first", "last"] = "last"
    rhs_release: Literal["first", "last"] = "last"

    def __post_init__(self) -> None:
        if self.inner not in ("lhs", "rhs"):
            raise ValueError("expected the fastest-changing panel operand")
        if any(policy not in ("first", "last") for policy in (self.lhs_release, self.rhs_release)):
            raise ValueError("read intent must release after the first or last use")


@dataclass(frozen=True)
class GroupRead:
    """Inclusive issue indices. An alias stays protected while either port advertises it."""

    register: int
    group: int
    first: int
    last: int
    protected_through: int

    @property
    def exposed(self) -> range:
        return range(self.protected_through + 1, self.last + 1)


@dataclass(frozen=True)
class OuterAccumulator:
    """Column and row vectors occupy one register each. An accumulator row spans several."""

    operand_bits: int
    accumulator_bits: int
    slots: tuple[int, ...]
    update: str
    read_row: str
    broadcast: str | None = None
    write_row: str | None = None
    zero: str | None = None
    discard: str | None = None
    control: TileControl | None = None
    depth: int = 1
    operand_registers: int = 1
    row_register_limit: int | None = None
    issue: TileIssue = TileIssue.DECODED
    encoding: TileEncoding | None = None
    panel_reads: PanelReads | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.issue, TileIssue):
            raise TypeError("expected a matrix issue policy")
        limits = (self.operand_bits, self.accumulator_bits, self.depth, self.operand_registers)
        if any(type(x) is not int or x < 1 for x in limits) or self.accumulator_bits % self.operand_bits:
            raise ValueError("expected positive dimensions and integral accumulator widening")
        if (not isinstance(self.slots, tuple) or not self.slots
                or any(type(i) is not int or i < 0 for i in self.slots) or len(set(self.slots)) != len(self.slots)):
            raise ValueError("expected distinct nonnegative accumulator slots")
        if self.control is not None and not isinstance(self.control, TileControl):
            raise TypeError("expected tile control declarations")
        if self.operand_registers % self.depth or self.depth > 1 and self.control is None:
            raise ValueError("operand register window must fit the configured depth")
        if self.panel_reads is not None:
            if not isinstance(self.panel_reads, PanelReads):
                raise TypeError("expected panel read semantics")
            if self.control or self.operand_registers != 1:
                raise ValueError("panel reads require fixed single-register operands")
        if self.row_register_limit is not None and (
                type(self.row_register_limit) is not int or self.row_register_limit < self.widen):
            raise ValueError("invalid row register limit")
        if not (self.zero or self.broadcast or self.write_row):
            raise ValueError("expected a way to initialize the accumulator")
        if (not self.update or not self.read_row
                or any(not isinstance(name, str) or not all(s.isidentifier() for s in name.split("."))
                       for name in self.commands) or len(set(self.commands)) != len(self.commands)):
            raise ValueError("expected distinct tile command names")

        if self.encoding is not None:
            if not isinstance(self.encoding, TileEncoding):
                raise TypeError("expected a typed tile encoding")
            if self.encoding.setup and not self.control:
                raise ValueError("encoded setup requires a tile control contract")
            for op in ("update", "read_row", "write_row", "zero", "discard", "broadcast"):
                form = getattr(self.encoding, op)
                if (form is None) != (getattr(self, op) is None):
                    raise ValueError(f"{op}: mismatch between operation and tile word")
                if form:
                    for field in form.fields:
                        if field.name == "slot" and any(not field.accepts(i, xlen=32) for i in self.slots):
                            raise ValueError("unencodable tile slot")

    @property
    def commands(self) -> tuple[str, ...]:
        c = self.control
        setup = (c.precision, c.columns, c.rows, c.depth) if c else ()
        actions = (self.zero, self.update, self.write_row, self.broadcast, self.read_row, self.discard)
        return (*setup, *(name for name in actions if name is not None))

    @property
    def widen(self) -> int:
        return self.accumulator_bits // self.operand_bits

    def bind(self, role: str, engine: str, mode: VectorMode) -> TileGeometry:
        return TileGeometry(role, engine, mode, self)


@dataclass(frozen=True)
class TileGeometry:
    role: str
    engine: str
    vector: VectorMode
    unit: OuterAccumulator

    def __post_init__(self) -> None:
        mode, unit = self.vector, self.unit
        if not self.role.isidentifier() or not self.engine.isidentifier():
            raise ValueError("expected a named vector role and engine")
        if unit.issue == TileIssue.NONEMPTY_VECTOR and not mode.engine.control:
            raise ValueError("matrix issue depends on a live vector length and control layout")
        if unit.panel_reads and (not mode.dlen or mode.dlen % unit.operand_bits):
            raise ValueError("panel reads require a datapath width with whole operands")
        if self.unit.accumulator_bits < 2 * self.unit.operand_bits:
            raise ValueError("exact signed outer contribution requires a full product width")
        if not mode.active or mode.active > self.edge:
            raise ValueError("select a nonempty comparison slice within the physical tile")
        if mode.engine.registers % unit.operand_registers:
            raise ValueError("operand window must divide the register file")
        if (limit := unit.row_register_limit) is not None and limit > mode.engine.registers:
            raise ValueError("row limit exceeds the register file")
        for bits, group in ((unit.operand_bits, 1), (unit.accumulator_bits, unit.widen)):
            mode.engine.mode(register_bits=mode.register_bits, element_bits=bits, group=group)

    @property
    def edge(self) -> int:
        return self.vector.register_bits // self.unit.operand_bits

    def projection(self) -> Equation:
        """One mathematical contribution on a comparison slice. No tile state is implied."""
        n = self.vector.active
        assert n
        return outer_product(n, n, operand=f"int{self.unit.operand_bits}",
                             result=f"int{self.unit.accumulator_bits}", policy="exact")

    def operands(self, base: int, depth: int) -> tuple[int, ...]:
        """Registers for consecutive reduction rows in one interleaved input window."""
        size = self.unit.operand_registers
        step = size // self.unit.depth
        if type(depth) is not int or not 1 <= depth <= self.unit.depth:
            raise ValueError("reduction depth outside the operand window")
        if type(base) is not int or not 0 <= base < self.vector.engine.registers or base % size >= step:
            raise ValueError("invalid operand window base")
        return tuple(base + k * step for k in range(depth))

    def row_group(self, base: int) -> range:
        mode = self.vector.engine.mode(register_bits=self.vector.register_bits,
                                       element_bits=self.unit.accumulator_bits, group=self.unit.widen)
        group = mode.registers(base)
        if self.unit.row_register_limit is not None and group.stop > self.unit.row_register_limit:
            raise ValueError("row group would select a different transfer orientation")
        return group

    def read_windows(self, lhs: int, rhs: int) -> tuple[GroupRead, ...]:
        """Derive the true read lifetime and the sequencer's protection of each physical group."""
        reads, width = self.unit.panel_reads, self.vector.dlen
        if reads is None or width is None:
            raise ValueError("panel read order is unspecified")
        n = self.vector.register_bits // width
        groups: dict[tuple[int, int], GroupRead] = {}
        for side, reg, release in (("lhs", lhs, reads.lhs_release), ("rhs", rhs, reads.rhs_release)):
            self.operands(reg, 1)
            for group in range(n):
                first, step = (group, n) if side == reads.inner else (group * n, 1)
                last = first + (n - 1) * step
                end = first if release == "first" else last
                if previous := groups.get((reg, group)):
                    first, last = min(first, previous.first), max(last, previous.last)
                    end = max(end, previous.protected_through)
                groups[reg, group] = GroupRead(reg, group, first, last, end)
        return tuple(groups.values())

    def equation(self, rows: int, columns: int, depth: int) -> Equation:
        """K-major panel pair plus the previous accumulator, modulo the result width."""
        if any(type(n) is not int or not 0 < n <= limit for n, limit in
               ((rows, self.edge), (columns, self.edge), (depth, self.unit.depth))):
            raise ValueError("tile extents exceed the selected instance")
        if self.unit.control is None and (rows, columns) != (self.edge, self.edge):
            raise ValueError("fixed tile requires full physical panels")
        i, j, k = Axis("i", rows), Axis("j", columns), Axis("k", depth)
        a = Tensor("a", (depth, rows), f"int{self.unit.operand_bits}")
        b = Tensor("b", (depth, columns), f"int{self.unit.operand_bits}")
        seed, out = (Tensor(name, (rows, columns), f"int{self.unit.accumulator_bits}") for name in ("seed", "out"))
        return Equation(out[i, j], accumulate(seed[i, j], sum_over(k, a[k, i] * b[k, j])), "wrap")

    def record(self) -> Record:
        return {"vector_role": self.role, "engine": self.engine, "edge": self.edge,
                "protocol": asdict(self.unit), "update": self.equation(self.edge, self.edge, self.unit.depth).record()}
