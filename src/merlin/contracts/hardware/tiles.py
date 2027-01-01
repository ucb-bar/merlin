"""Register-fed signed outer products. Commands identify logical events, independent of encoding."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, asdict, dataclass
from enum import StrEnum
from typing import Literal, TypeVar

from ..indexed import Axis, Equation, Tensor, accumulate, outer_product, sum_over
from ..isa.fields import OperandField
from ..isa.tile_words import TileEncoding, TileOp, TileSetters, TileWord
from ..views import Record
from .lanes import VectorMode


class TileIssue(StrEnum):
    """How the enclosing vector machine participates in matrix dispatch."""

    DECODED = "already_issued"
    NONEMPTY_VECTOR = "nonempty_vector"  # A positive length enables the full panel, never a short product.
    VECTOR_COLUMNS = "vector_columns"  # Setup writes VL = columns and implies agnostic tails and masks.


@dataclass(frozen=True)
class TileControl:
    """Control registers for the element mode and the extents of a clamped product."""

    precision: str
    rows: str
    columns: str
    depth: str
    writes_on_width_change: int

    def __post_init__(self) -> None:
        if type(self.writes_on_width_change) is not int or self.writes_on_width_change < 1:
            raise ValueError("expected a positive number of precision writes")


@dataclass(frozen=True)
class PanelReads:
    """Traversal and advertised read intent for a fixed panel, in accepted issues."""

    inner: Literal["lhs", "rhs"]
    lhs_release: Literal["first", "last"]
    rhs_release: Literal["first", "last"]

    def __post_init__(self) -> None:
        if self.inner not in ("lhs", "rhs"):
            raise ValueError("expected the fastest-changing panel operand")
        if any(policy not in ("first", "last") for policy in (self.lhs_release, self.rhs_release)):
            raise ValueError("read intent must release after the first or last use")


@dataclass(frozen=True)
class RowWrites:
    """Read a tile row through a chain of interleaved clusters, then a fixed return pipe.

    Without a number of reserved registers, the sequencer reserves every destination at dispatch.
    A tracked group stays visible to hazard checks until the register file write.
    """

    return_stages: int
    reserved_registers: int | None
    track_last: bool

    def __post_init__(self) -> None:
        if type(self.return_stages) is not int or self.return_stages < 0 or type(self.track_last) is not bool:
            raise ValueError("expected a nonnegative return latency and a last-group tracking policy")
        if self.reserved_registers is not None and (
                type(self.reserved_registers) is not int or self.reserved_registers < 0):
            raise ValueError("expected a nonnegative register reservation")


@dataclass(frozen=True)
class GroupWrite:
    """One vector write, measured in cycles from acceptance of this group."""

    register: int
    group: int
    latency: int
    reserved: bool
    tracked: bool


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


_T = TypeVar("_T")


def _setters(values: dict[str, _T]) -> tuple[_T, _T, _T, _T]:
    return values.pop("precision"), values.pop("rows"), values.pop("columns"), values.pop("depth")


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
    _: KW_ONLY
    issue: TileIssue
    overflow: Literal["wrap"]  # of the accumulator
    encoding: TileEncoding | None = None
    panel_reads: PanelReads | None = None
    row_writes: RowWrites | None = None

    @classmethod
    def encoded(cls, isa: type, *, mnemonic: Callable[[str], str] = str,
                selector_slot: OperandField | None = None, signed: tuple[int, int] | None = None,
                readout: tuple[int, int] | None = None, writes_on_width_change: int | None = None, **geometry) -> OuterAccumulator:
        """Bind each physical word and its software name to the same effect, once."""
        names: dict[str, str] = {}
        words: dict[str, TileWord] = {}
        for name, declaration in vars(isa).items():
            if name.startswith("_"):
                continue
            if not isinstance(declaration, tuple) or len(declaration) != 2:
                raise TypeError(f"{name}: expected a tile instruction")
            op, word = declaration
            if not isinstance(op, TileOp) or not isinstance(word, TileWord) or op.value in names:
                raise ValueError(f"{name}: expected a distinct tile effect and word")
            names[op.value], words[op.value] = mnemonic(name), word
        control = setup = None
        setters = {"precision", "rows", "columns", "depth"}
        if signed is not None or readout is not None or writes_on_width_change is not None or setters.intersection(words):
            if signed is None or readout is None or writes_on_width_change is None or not setters.issubset(words):
                raise ValueError("expected all tile setters, both precision modes and the writes of a width change")
            control = TileControl(*_setters(names), writes_on_width_change)
            setup = TileSetters(*_setters(words), signed, readout)
        if not {"update", "read_row"}.issubset(words):
            raise ValueError("expected a signed outer product and a row read")
        if selector_slot is not None and max(geometry["slots"]) >= 1 << selector_slot.bit_width:
            raise ValueError("the slot selector cannot name every accumulator slot")
        encoding = TileEncoding(**words, setup=setup, selector_slot=selector_slot)
        return cls(**geometry, update=names["update"], read_row=names["read_row"],
                   zero=names.get("zero"), write_row=names.get("write_row"), broadcast=names.get("broadcast"),
                   discard=names.get("discard"), control=control, encoding=encoding)

    def __post_init__(self) -> None:
        if not isinstance(self.issue, TileIssue):
            raise TypeError("expected a matrix issue policy")
        if self.overflow != "wrap":
            raise ValueError("expected an accumulator that wraps")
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
        if self.row_writes is not None:
            if not isinstance(self.row_writes, RowWrites):
                raise TypeError("expected row write semantics")
            reserved = self.row_writes.reserved_registers
            if reserved is not None and reserved > self.widen:
                raise ValueError("reservation exceeds the destination register group")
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
        if unit.issue != TileIssue.DECODED and not mode.engine.control:
            raise ValueError("matrix issue depends on a live vector length and control layout")
        if unit.issue == TileIssue.VECTOR_COLUMNS:
            control = mode.engine.control
            if not control or not unit.encoding or not (setup := unit.encoding.setup):
                raise ValueError("vector column counts require encoded tile setup")
            for (_, fmt), width in ((setup.signed, unit.operand_bits), (setup.readout, unit.accumulator_bits)):
                if fmt & ~control.alternate_mask != control.encode(width):
                    raise ValueError("tile precision must select the corresponding vector width")
        if unit.panel_reads and (not mode.dlen or mode.dlen % unit.operand_bits):
            raise ValueError("panel reads require a datapath width with whole operands")
        if unit.row_writes and (not mode.dlen or mode.dlen % unit.accumulator_bits):
            raise ValueError("row writes require a datapath width with whole accumulator elements")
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
        minimum = 0 if self.unit.issue == TileIssue.VECTOR_COLUMNS else 1
        if type(depth) is not int or not minimum <= depth <= self.unit.depth:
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

    def write_groups(self, base: int, row: int, columns: int) -> tuple[GroupWrite, ...]:
        """The selected cluster shifts its elements through the remaining clusters."""
        pipe, width = self.unit.row_writes, self.vector.dlen
        if pipe is None or width is None:
            raise ValueError("row write pipeline is unspecified")
        if type(row) is not int or not 0 <= row < self.edge:
            raise ValueError("row outside physical tile")
        self.check_extents(self.edge, columns, 1)
        registers = self.row_group(base)
        per_register = self.vector.register_bits // width
        clusters = width // self.unit.accumulator_bits
        latency = clusters - row % clusters + pipe.return_stages
        count = (columns + clusters - 1) // clusters
        reserved = len(registers) if pipe.reserved_registers is None else pipe.reserved_registers
        return tuple(GroupWrite(registers[i // per_register], i % per_register, latency,
                                i < reserved * per_register, pipe.track_last or i < count - 1)
                     for i in range(count))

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

    def check_extents(self, rows: int, columns: int, depth: int, *, allow_empty: bool = False) -> None:
        minimum = 0 if allow_empty and self.unit.control else 1
        if any(type(n) is not int or not minimum <= n <= limit for n, limit in
               ((rows, self.edge), (columns, self.edge), (depth, self.unit.depth))):
            raise ValueError("tile extents exceed the selected instance")
        if self.unit.control is None and (rows, columns) != (self.edge, self.edge):
            raise ValueError("fixed tile requires full physical panels")

    def equation(self, rows: int, columns: int, depth: int) -> Equation:
        """K-major panel pair plus the previous accumulator, with the declared overflow."""
        self.check_extents(rows, columns, depth)
        i, j, k = Axis("i", rows), Axis("j", columns), Axis("k", depth)
        a = Tensor("a", (depth, rows), f"int{self.unit.operand_bits}")
        b = Tensor("b", (depth, columns), f"int{self.unit.operand_bits}")
        seed, out = (Tensor(name, (rows, columns), f"int{self.unit.accumulator_bits}") for name in ("seed", "out"))
        return Equation(out[i, j], accumulate(seed[i, j], sum_over(k, a[k, i] * b[k, j])), self.unit.overflow)

    def record(self) -> Record:
        # Preserve the protocol of unlabelled fields when exporting nested encodings.
        protocol = asdict(self.unit, dict_factory=lambda items: dict(item for item in items if item != ("choices", ())))
        del protocol["overflow"]  # The update equation states it.
        return {"vector_role": self.role, "engine": self.engine, "edge": self.edge,
                "protocol": protocol, "update": self.equation(self.edge, self.edge, self.unit.depth).record()}
