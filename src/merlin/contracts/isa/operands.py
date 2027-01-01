"""What a command reads, writes and computes, in terms every target shares.

A spec says it with a short function per command, like the pseudo-code of an ISA manual:

    def mvout(host: Annotated[Host, last.store], source: Local):
        "Store local rows to host."
        host[:] = source

A parameter names a field. A Payload exposes the whole command. An Operand groups fields with the same prefix.
The operand's class says once, for all commands, which tile those fields name and what happens on the way to it.
``last.store`` is the last ``store`` command. A test on a field splits the command into cases. ``assert`` is a rule of
the hardware, with the reason: a program that breaks it is wrong. :func:`assume` limits what the spec describes: nothing
is known about a program that goes beyond it. :func:`trace` evaluates each reachable path once. Portable records are
produced at export. A command without a function has fields only; a spec can grow one command at a time.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    NamedTuple,
    TypedDict,
    get_args,
    get_origin,
)

from ..numerics.declarations import IMMEDIATE
from ..views import Record
from .fields import OperandField

if TYPE_CHECKING:
    from .rocc import SourceRegisters

ELEMENTWISE = frozenset("""add sub mul minimum maximum adds muls relu exp exp2 reciprocal square cube
                           sin cos tanh log2 sqrt""".split())
OPS = ELEMENTWISE | {"config", "move", "matmul", "rescale", "pool", "block_codes", "block_scales"}

_way = None  # the case that `trace` is following


@dataclass(frozen=True)
class _Family:
    declare: Callable[..., None]


def family(declare: Callable[..., None]) -> _Family:
    """Bind instructions in source order with the selected configuration and encoding."""
    return _Family(declare)


def bind_families(catalog: object, encoding: object) -> bool:
    groups = [group for group in vars(type(catalog)).values() if isinstance(group, _Family)]
    for group in groups:
        group.declare(catalog, encoding)
    return bool(groups)


class Value:
    """A number known when the command issues."""

    def __init__(self, *node, encoding: OperandField | None = None):
        self.node = list(node)
        self.encoding = encoding

    def __add__(self, other): return Value("+", self, other)
    def __mul__(self, other): return Value("*", self, other)
    def __floordiv__(self, other): return Value("//", self, other)
    def __lshift__(self, bits): return Value("<<", self, bits)
    def __eq__(self, other): return Value("==", self, other)
    def __le__(self, other): return Value("<=", self, other)

    def field(self) -> str:
        if len(self.node) != 2 or self.node[0] != "this":
            raise ValueError("expected a direct instruction field")
        return self.node[1]

    def low(self, bits: int) -> Value: return Value("low", self, bits)
    __hash__ = object.__hash__

    def __bool__(self):
        if _way is None:
            raise TypeError("a field has a value only inside a command's function")
        return _way.test(self)


@dataclass(frozen=True)
class FormBody:
    body: Callable[..., None]
    bank: str | None = None
    requirement: str | None = None


def form(*, bank: str | None = None, requirement: str | None = None) -> Callable[[Callable[..., None]], FormBody]:
    """Select a bank or state a software restriction on a configuration update."""
    return partial(FormBody, bank=bank, requirement=requirement)


class Payload:
    """Fields in the issuing command or a retained configuration bank."""

    def __init__(self, *path, layout: SourceRegisters | None = None):
        self._path, self._layout = path, layout

    def __getattr__(self, name: str) -> Value:
        if name.startswith("__"):
            raise AttributeError(name)
        field = self._layout[name] if self._layout is not None else None
        return Value(*self._path, field.name if field else name, encoding=field)

    def __getitem__(self, bank: int | str) -> Payload:
        if self._path[0] != "last" or len(self._path) != 2:
            raise ValueError("only a retained configuration has a bank")
        return Payload(*self._path, bank)


class _Last:
    def __getattr__(self, form: str) -> Payload:
        return Payload("last", form)


own, last = Payload("this"), _Last()  # this command's fields, and the last command of a form


class Operand:
    """The fields of one operand: ``source.row`` is the field ``source_row``.

    A subclass gives the :class:`Tile` they name. It can redefine what reading or writing the operand does.
    The annotation ``Annotated[Host, last.store]`` is a ``Host`` whose ``setting`` is the last ``store`` command.
    """

    def __init__(self, name: str, command: Payload = own, setting: Payload | None = None) -> None:
        self._name, self._command, self._setting = name, command, setting

    @property
    def setting(self) -> Payload:
        if self._setting is None:
            raise ValueError(f"{self._name} has no bound setting")
        return self._setting

    def __getattr__(self, part: str) -> Value:
        return getattr(self._command, f"{self._name}_{part}")

    def read(self): return self.tile()
    def write(self, value): self.tile()[:] = value
    def __setitem__(self, everything, value): self.write(value)


class OperandMatch(Value):
    """Equality with a fixed operand pattern, retaining the operand for software issue."""

    def __init__(self, operand: Operand, **values: int):
        if not values or any(type(v) is not int for v in values.values()):
            raise ValueError("an operand pattern needs integer fields")
        super().__init__("all", *([getattr(operand, name), value] for name, value in values.items()))
        self.operand = operand._name
        self.current = operand._command._path == ("this",)

    @property
    def controls(self) -> dict[str, int]:
        return {field.field(): value for field, value in self.node[1:]}


def forward_rows(source: Tile, destination: Tile, *, capacity: int) -> Value:
    """Check a forward scan of equal-length contiguous row ranges, including in-place updates."""
    for tile in (source, destination):
        if (not isinstance(tile.at, Value) or not isinstance(tile.rows, Value)
                or tile.stride is not None or tile.block_stride is not None or tile.transposed is not False):
            raise ValueError("expected a contiguous row stream")
        tile.at.field()
        tile.rows.field()
    if (type(capacity) is not int or capacity < 1 or source.memory != destination.memory
            or record(source.rows) != record(destination.rows)):
        raise ValueError("forward rows need matching extents in one memory of positive capacity")
    return Value("forward_rows", source.at, destination.at, source.rows, capacity)


def forward_rows_fit(source: int, destination: int, count: int, capacity: int) -> bool:
    """A forward scan can replace a row once read, but may never overwrite a future input."""
    return (0 < count and min(source, destination) >= 0 and max(source, destination) + count <= capacity
            and (destination <= source or source + count <= destination))


@dataclass(frozen=True)
class Registers:
    """A register file whose registers each hold rows x lanes elements."""
    count: int
    rows: int
    lanes: int
    format: str
    wraps: bool = False

    def __post_init__(self) -> None:
        for field in ("count", "rows", "lanes"):
            size = getattr(self, field)
            if type(size) is not int or size <= 0:
                raise ValueError(f"register {field} must be a positive integer")
        if not isinstance(self.format, str) or not self.format:
            raise ValueError("registers require a named numerical format")
        if type(self.wraps) is not bool:
            raise ValueError("register wraps must be a boolean")

    @classmethod
    def read(cls, row: object) -> Registers:
        if not isinstance(row, dict) or row.keys() != {field.name for field in fields(cls)}:
            raise ValueError("expected register count, rows, lanes, format and wraps")
        return cls(**row)


def check_views(instruction: Record, state: Record, formats: Record) -> None:
    """A register operand names its own file and spans as many registers as its format, rows and columns need."""
    ports = {port["field"]: port for port in instruction.get("register_operands", ())}
    for case in instruction.get("cases", ()):
        for tile in (*case["reads"], *case["writes"]):
            if not isinstance(tile, dict) or tile["memory"] not in state or not isinstance(tile["at"], list):
                continue
            bank, port = state[tile["memory"]], ports.get(tile["at"][-1]) if tile["at"][0] == "this" else None
            if port is None:
                continue
            if port["register_file"] != tile["memory"]:
                raise ValueError(f"{instruction['id']}: {port['field']} selects {port['register_file']}, not {tile['memory']}")
            rows = bank["rows"] if tile["rows"] is None else tile["rows"]
            columns = bank["lanes"] if tile["columns"] is None else tile["columns"]
            if type(rows) is not int or type(columns) is not int:
                continue
            row_bits = bank["lanes"] * formats[bank["format"]]["bits"]
            needed = -(-rows // bank["rows"]) * -(-columns * formats[tile["format"] or bank["format"]]["bits"] // row_bits)
            if port["span"] != needed:
                raise ValueError(f"{instruction['id']}: {port['field']} has {port['span']} registers, its tile needs {needed}")
    tiles = [tile for case in instruction.get("cases", ()) for tile in (*case["reads"], *case["writes"]) if isinstance(tile, dict)]
    used = {(tile["memory"], node[1]) for tile in tiles for node in references(tile["at"]) if node[0] == "this"}
    for field, port in ports.items():
        if "cases" in instruction and port["register_file"] in state and (port["register_file"], field) not in used:
            raise ValueError(f"{instruction['id']}: no effect uses {field} of {port['register_file']}")


def validate_state(state: object, memories: Record, formats: Record) -> None:
    """Register rows must have a unique storage name and an integral byte footprint."""
    if not isinstance(state, dict):
        raise ValueError("ISA state must be a dictionary of register banks")
    for name, row in state.items():
        if not isinstance(name, str) or not name.isidentifier() or name == "host" or name in memories:
            raise ValueError(f"{name}: expected a distinct local register bank name")
        try:
            bank = Registers.read(row)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if bank.format not in formats:
            raise ValueError(f"{name}: unknown register format {bank.format}")
        if (bank.lanes * formats[bank.format]["bits"]) % 8:
            raise ValueError(f"{name}: each register row must occupy a whole number of bytes")


class HostOptions(TypedDict, total=False):
    null_is_zero: bool
    aligned: bool | Value
    format: str | None


class TileOptions(TypedDict, total=False):
    transposed: bool | Value
    stride: int | Value
    block_stride: int | Value
    through: str
    format: str


@dataclass(frozen=True, eq=False)
class Tile:
    """A view of stored rows. A write replaces them unless the destination accumulates."""
    memory: str                    # a declared memory or register file, or "host"
    at: object = 0                 # in the memory's own address unit
    rows: object = None            # None: as large as the register, or as the other operand
    columns: object = None
    stride: object = None          # address units between rows
    block_stride: object = None    # rows between the parts of a tile wider than the memory
    format: str | None = None      # None: the memory's own; for the host, that of the other operand
    transposed: bool | Value = False
    accumulate: object = False     # a write adds to what is there
    null_is_zero: bool = False     # address zero reads as zeros
    aligned: object = False        # every element starts at a multiple of its size
    copy: object = None            # which copy of a register file that every engine has
    through: str | None = None     # loaded into this register first, where it stays

    @property
    def T(self) -> Tile:
        if type(self.transposed) is not bool:
            raise ValueError("expected a fixed matrix orientation")
        return replace(self, transposed=not self.transposed)

    def __matmul__(self, other): return Result("matmul", self, other)
    def __add__(self, other): return Result("adds" if isinstance(other, Value) else "add", self, other)
    def __sub__(self, other): return Result("sub", self, other)
    def __mul__(self, other): return Result("muls" if isinstance(other, Value) else "mul", self, other)

    def write(self, value: Tile | Result, description: str | None = None) -> TileWrite:
        """Declare a register equation. A tile alone is a bit-preserving move."""
        result = Result("move", value) if isinstance(value, Tile) else value
        if result.op == "add" and len(result.reads) == 2 and isinstance(product := result.reads[1], Result):
            if result.reads[0] is not self or product.op != "matmul" or self.accumulate is not False:
                raise ValueError("expected the destination plus a matrix product")
            return TileWrite(replace(self, accumulate=True), product, description or "Include the resident accumulator.")
        if result.op == "matmul" and description is None:
            description = "Replace the accumulator."
        return TileWrite(self, result, description)

    def __setitem__(self, everything, value):
        _way.write(self, value)


class Result:
    """A shared operation on tiles and numbers. Without a name, only what it depends on is described."""

    def __init__(self, op: str | None, *reads: object, format: str | None = None, identity: str | None = None,
                 scaler_driver: str | None = None, numerical: dict | None = None) -> None:
        self.op, self.reads, self.format = op, reads, format
        self.identity, self.scaler_driver = identity, scaler_driver
        self.numerical = numerical


class LaneRules(dict[str, Record]):
    """A numerical table supplies the operations available in register equations."""

    __slots__ = ("composites", "direct")

    def __init__(self, rules: Mapping[str, Record], composites: tuple[str, ...]) -> None:
        super().__init__()
        if len(set(composites)) != len(composites) or set(composites) - rules.keys():
            raise ValueError("expected distinct known composite operations")
        self.direct = {key: rule for key, rule in rules.items() if key not in composites}
        self.composites = composites

    def __getattr__(self, name: str) -> Callable[..., Result]:
        if name not in self:
            raise AttributeError(f"no declared lane operation {name}")

        def apply(*sources: Tile | Value | int) -> Result:
            if not sources:
                raise ValueError(f"{name} requires operands")
            if name in OPS:
                return Result(name, *sources, numerical=self[name])
            return Result(None, *sources, identity=name, numerical=self[name])

        return apply


@dataclass(frozen=True, eq=False)
class TileWrite:
    """One register destination and the exact inputs to its operation."""

    destination: Tile
    value: Result
    description: str | None

    @property
    def sources(self) -> tuple[Tile, ...]:
        """Storage operands in equation order. Scalar immediates read no rows."""
        return tuple(item for item in self.value.reads if isinstance(item, Tile))

    @property
    def operation(self) -> str:
        operation = self.value.identity or self.value.op
        if not operation or (self.description is not None and not self.description.strip()):
            raise ValueError("expected a named and described tile operation")
        return operation

    def bind(self, numerical: Record | None) -> TileWrite:
        if numerical is None and self.operation not in ("move", "matmul"):
            raise ValueError(f"missing numerical rule for {self.operation}")
        if self.operation in IMMEDIATE and (numerical or {}).get("operations") != [IMMEDIATE[self.operation]]:
            raise ValueError(f"{self.operation} disagrees with its immediate arithmetic")
        value = self.value
        if value.scaler_driver is not None or (value.numerical is not None and value.numerical is not numerical):
            raise ValueError("lane operation belongs to a different numerical table")
        result = Result(value.op, *value.reads, format=value.format, identity=value.identity, numerical=numerical)

        return replace(self, value=result)

    def __call__(self) -> None:
        self.destination[:] = self.value


def selector_code(tests, selector: str) -> int:
    codes = [expr[2] for expr, truth in tests
             if truth and len(expr) == 3 and expr[:2] == ["==", ["this", selector]]]
    if len(codes) != 1 or type(codes[0]) is not int:
        raise ValueError("expected a unique selector for each row operation")
    return codes[0]


def selector_cases(variants: list[Record], selector: str) -> dict[int, Record]:
    """Check the selector table on an imported ISA record."""
    cases = {selector_code(case["when"], selector): case for case in variants}
    if len(cases) != len(variants):
        raise ValueError("expected a unique selector for each row operation")
    return cases


def equation_key(write: TileWrite) -> tuple[str, ...]:
    """Compare equations by their fields. The operands of a sum or a product commute."""
    reads = [repr(record(source)) for source in write.value.reads]
    if write.operation in ("add", "mul", "minimum", "maximum"):
        reads.sort()
    return write.operation, repr((record(write.destination), write.value.format)), *reads


def select_tile(field: OperandField, table: type, *, numerics: Mapping[str, Record]) -> TileWrite:
    """Issue one equation inside a command. Every named selector needs an equation or a reason why it has none."""
    from .issue_rules import Disabled

    equations = {name: write for name, write in vars(table).items() if not name.startswith("_")}
    if not equations or len(equations) != len(field.choices) or equations.keys() != set(field.choices):
        raise ValueError("tile equations require distinct, matching selectors")
    writes = {name: write for name, write in equations.items() if isinstance(write, TileWrite)}
    if any(len(set(key[2:])) != len(key[2:]) for key in map(equation_key, writes.values())):
        raise ValueError("an equation reads the same operand twice. Declare a unary operation, such as a square")
    if len(set(map(equation_key, writes.values()))) != len(writes):
        raise ValueError("two selectors have the same equation")
    selector = getattr(own, field.name)
    for index, name in enumerate(field.choices):
        write = equations[name]
        if isinstance(write, Disabled):
            continue
        if not isinstance(write, TileWrite):
            raise TypeError(f"{name}: expected a tile write")
        if selector == index:
            if _way is None or _way.selected is not None:
                raise ValueError("expected only one selected equation per command")
            _way.selector, _way.selected = field, write
            write.bind(numerics.get(write.operation))()
            return write
    raise _Undescribed


def write_outputs(*pairs: tuple[Tile, Result], block: dict | None = None) -> None:
    """Concurrent (tile, result) pairs read the same input state. Distinct outputs may use different formats."""
    if _way is None:
        raise ValueError("outputs must be declared inside an instruction")
    if len(pairs) < 2 or _way.writes:
        raise ValueError("expected at least two simultaneous outputs and no prior writes")
    for tile, result in pairs:
        if isinstance(result, Result) and result.numerical:
            raise ValueError("parallel outputs require shared operations")
        if isinstance(result, Result) and result.scaler_driver:
            raise ValueError("simulator-only scaling requires a single-output transfer")
        _way.write(tile, result)
    _way.parallel = True
    _way.block = block


def operation(case, driver=None):
    """A scaler present only in a software model leaves a plain transfer in the hardware profile."""
    if case.get("scaler_driver") and case["scaler_driver"] != driver:
        return "move"
    return case["op"]


def results(case: Record, driver: str | None = None) -> Iterator[tuple[str | None, list[Any], Record | None]]:
    """Return each output's operation, source slice and destination without duplicating the declared operands."""
    if case["op"] != "parallel":
        op = operation(case, driver)
        yield op, case["reads"] if op == case["op"] else case["reads"][:1], next(iter(case["writes"]), None)
        return
    start = 0
    for item, tile in zip(case["results"], case["writes"], strict=True):
        end = start + item["arity"]
        yield item["op"], case["reads"][start:end], tile
        start = end


def rescale(rows: Operand | Tile, factor: Value, *, to: str, relu: bool | Value = False,
            scaler_driver: str | None = None) -> Result:
    """Multiply integers by a binary32 factor, given by its bits, round to the nearest even one and clip to a format."""
    if isinstance(factor, (Operand, Tile)):
        raise TypeError("a rescale factor is one number, not a tile")
    return Result("rescale", rows, factor, relu, format=to, scaler_driver=scaler_driver)


def pool(pixels: Result, *, size: Value, stride: Value, image: tuple[Value, Value], out: tuple[Value, Value],
         line: Value, bank: int, zero_padding: tuple[Value, Value] | None = None) -> Result:
    """The maximum over square windows of a rescaled image that has one pixel in each row.

    Output (y, x) goes to row y * line + x. With zero_padding=(top, left), its window starts at
    (y * stride - top, x * stride - left). Every out-of-image sample contributes zero directly
    to the maximum. Without this declaration every sample must lie inside the image.
    """
    if pixels.op != "rescale" or len(pixels.reads) != 3:
        raise ValueError("a pooling store requires a rescaled image")
    return Result("pool", *pixels.reads, size, stride, *image, *out, line, *(zero_padding or ()), bank,
                  format=pixels.format)


def pool_inputs(reads: list[Any]) -> tuple[list[Any], list[Any]]:
    """Split the existing pool operands from the optional top and left zero-padding controls."""
    # Image, scale, activation, window, stride, two shapes, output line and bank.
    if len(reads) == 11:
        return reads, []
    if len(reads) == 13:
        return reads[:-3] + reads[-1:], reads[-3:-1]
    raise ValueError("expected a pooling store with either no padding or two zero-padding controls")


def undescribed(*reads):
    return Result(None, *reads)


class _Undescribed(Exception):
    pass


def assume(holds: Value | bool) -> None:
    """The spec describes the command only when this holds. What it does otherwise is not known."""
    if not holds:
        raise _Undescribed


def record(value: object) -> object:
    """Plain data for the design record."""
    if isinstance(value, Value):
        return [record(v) for v in value.node]
    if is_dataclass(value):
        return {f.name: record(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: record(v) for k, v in value.items()}
    return [record(v) for v in value] if isinstance(value, (tuple, list)) else value


def update_only(*fields: Value) -> None:
    """In a configuration's flagged branch, replace just these fields of the selected bank."""
    if _way is None:
        raise TypeError("update_only belongs inside a configuration")
    names = []
    for value in fields:
        ref = record(value)
        if not isinstance(ref, list) or len(ref) != 2 or ref[0] != "this" or ref[1] in names:
            raise ValueError("update_only needs distinct fields of the current instruction")
        names.append(ref[1])
    if not names or _way.updates:
        raise ValueError("expected one nonempty partial update")
    _way.updates = names


class Write(NamedTuple):
    op: str | None
    reads: list[object]
    destination: Tile

    @property
    def tiles(self) -> tuple[Tile, ...]:
        return tuple(item for item in self.reads if isinstance(item, Tile))


class InstructionCase:
    """One case of a command: the outcome of each test on the way, and what is written."""

    def __init__(self, outcomes: list[bool]) -> None:
        self.selector: OperandField | None = None
        self.selected: TileWrite | None = None
        self.outcomes = outcomes
        self.conditions: list[tuple[Value, bool]] = []
        self.writes: list[Write] = []
        self.parallel = False
        self.block: Record | None = None
        self.numerical: Record | None = None
        self.identities: list[str | None] = []
        self.scaler_driver: str | None = None
        self.updates: list[str] = []

    @property
    def tests(self) -> tuple[tuple[list[Any], bool], ...]:
        return tuple(([record(x) for x in expr.node], truth) for expr, truth in self.conditions)

    def test(self, expr: Value) -> bool:
        node = record(expr)
        for seen, outcome in self.conditions:
            if record(seen) == node:
                return outcome
        i = len(self.conditions)
        outcome = self.outcomes[i] if i < len(self.outcomes) else True
        self.conditions.append((expr, outcome))
        return outcome

    def write(self, tile, value):
        value = value.read() if isinstance(value, Operand) else value
        value = value if isinstance(value, Result) else Result("move", value)
        reads = [r.read() if isinstance(r, Operand) else r for r in value.reads]
        reads = [replace(self.settled(r), accumulate=False) if isinstance(r, Tile) else r for r in reads]
        if self.parallel:
            raise ValueError("simultaneous outputs must be the only writes")
        self.numerical = value.numerical
        self.identities.append(value.identity)
        self.scaler_driver = value.scaler_driver
        self.writes.append(Write(value.op, reads, self.settled(replace(tile, format=value.format or tile.format))))

    def settled(self, tile):
        """`a and b` is the field `a` when that is false; here its value is known then."""
        def value(node):
            return next((outcome for seen, outcome in self.tests if seen == record(node)), node)
        return replace(tile, accumulate=value(tile.accumulate), aligned=value(tile.aligned))

    @property
    def block_layout(self) -> Record:
        if not self.block:
            raise ValueError("expected a block conversion")
        return self.block

    @property
    def result(self) -> Write:
        """Collapse a register fill into the consuming read while retaining its storage path."""
        if self.parallel or not self.writes:
            raise ValueError("expected a single result, possibly after loading registers")
        *loads, (op, reads, into) = self.writes  # registers may be loaded first, and stay loaded
        loaded = {}
        for _, (source,), tile in loads:
            if not isinstance(source, Tile) or tile.memory in loaded:
                raise ValueError("a register fill needs one source tile and a distinct destination")
            loaded[tile.memory] = source
        reads = [replace(loaded.pop(r.memory), through=r.memory) if isinstance(r, Tile) and r.memory in loaded else r for r in reads]
        if loaded:
            raise ValueError(f"writes {min(loaded)} and then something that does not use it")
        return Write(op, reads, into)

    def record(self):
        if not self.writes:
            return {"when": record(self.conditions), "op": "config", "reads": [], "writes": [],
                    **({"updates": self.updates} if self.updates else {})}
        if self.updates:
            raise ValueError("only configuration instructions can update selected fields")
        if self.parallel:
            if any(self.identities) or self.numerical:
                raise ValueError("parallel outputs require shared operations")
            return {"when": record(self.conditions), "op": "parallel",
                    **({"block": record(self.block)} if self.block else {}),
                    "results": [{"op": op, "arity": len(args)} for op, args, _ in self.writes],
                    "reads": record([arg for _, args, _ in self.writes for arg in args]),
                    "writes": record([dest for _, _, dest in self.writes])}
        op, reads, into = self.result
        case = {"when": record(self.conditions), "op": op, "reads": record(reads), "writes": [record(into)]}
        if self.numerical:
            case["numerical"] = record(self.numerical)
        if self.scaler_driver:
            case["scaler_driver"] = self.scaler_driver
        if self.identities[-1]:
            case["identity"] = self.identities[-1]
        return case


class Behavior(NamedTuple):
    cases: list[InstructionCase]
    forbidden: list[Record]

    def record(self) -> Record:
        return {"cases": [c.record() for c in self.cases], "forbidden": record(self.forbidden), "bank": None, "then": []}


def trace(function: Callable[..., None], *, setting: Payload | None = None,
          layout: SourceRegisters | None = None) -> Behavior:
    """The cases of a command: under which tests on its fields it does which operation, from where to where. Then the
    uses that the hardware forbids: under which tests, and why."""
    global _way
    if not __debug__:
        raise RuntimeError("specs use `assert`, which python -O removes")
    current = Payload("this", layout=layout)
    operands: list[Value | Payload | Operand] = []
    for name, param in inspect.signature(function).parameters.items():
        annotation = param.annotation
        if annotation is param.empty or annotation is Value:
            operands.append(getattr(current, name))
        elif annotation is Payload:
            operands.append(current)
        else:
            retained = setting
            if get_origin(annotation) is Annotated:
                annotation, *metadata = get_args(annotation)
                if len(metadata) != 1 or not isinstance(metadata[0], Payload) or setting is not None:
                    raise ValueError(f"{name}: expected one operand and one command setting")
                retained = metadata[0]
            if not isinstance(annotation, type) or not issubclass(annotation, Operand):
                raise TypeError(f"{name}: expected a field, payload or operand")
            operands.append(annotation(name, current, retained))
    cases, forbidden = [], []
    todo: list[list[bool]] = [[]]
    while todo:
        _way = way = InstructionCase(todo.pop())
        try:
            function(*operands)
            cases.append(way)
        except _Undescribed:
            pass
        except AssertionError as rule:
            if not rule.args:
                raise ValueError(f"{function.__name__}: an `assert` needs a reason; use `assume` for what is not described") from None
            forbidden.append({"when": record(way.conditions), "why": rule.args[0]})
        finally:
            _way = None
        taken = [outcome for _, outcome in way.conditions]
        todo += [[*taken[:i], False] for i in range(len(way.outcomes), len(taken))]
    return Behavior(cases, forbidden)


def commands(isa: Record) -> Iterator[tuple[str, str, set[str], Record]]:
    """(key, form name, its fields, its row) for every command form."""
    for row in isa["instructions"]:
        parts = {p for d in row["operand_domains"] for p in d["fields"]}
        names = {o["name"] for o in row["operands"]} - parts | {d["name"] for d in row["operand_domains"]} | set(row.get("fixed", {}))
        for form in row.get("payloads") or [row]:
            if "registers" in form:
                yield f"{row['id']}.{form['name']}", form["name"], {f["name"] for r in form["registers"] for f in r["fields"]}, form
            else:
                yield row["id"], row["id"], names, form


def is_setting(form: Record) -> bool:
    """Whether a command only sets what later ones use."""
    return any(case["op"] == "config" for case in form.get("cases", ()))


def partial_update(form: Record | tuple[InstructionCase, ...]) -> tuple[str, tuple[str, ...]] | None:
    """Identify the flag and its write set. All other cases must clear the flag."""
    if isinstance(form, tuple):
        cases = [(not c.writes, c.tests, c.updates or None) for c in form]
    else:
        rows = form.get("cases", ())
        if any("updates" in c and not isinstance(c["updates"], list) for c in rows):
            raise ValueError("expected a list of updated fields")
        cases = [(c["op"] == "config", c["when"], c.get("updates")) for c in rows]
    partial = [(tests, fields) for _, tests, fields in cases if fields is not None]
    if not partial:
        return None
    if len(partial) != 1 or not all(config for config, _, _ in cases):
        raise ValueError("expected a single flagged configuration update")
    (tests, changed), = partial
    match tests:
        case [[["this", str(flag)], True]]:
            if any(not any(expr == ["this", flag] and truth is False for expr, truth in other)
                   for _, other, fields in cases if fields is None):
                raise ValueError("full and partial updates need disjoint flags")
            return flag, tuple(changed)
        case _:
            raise ValueError("a partial update requires one positive flag")


def updated_fields(form: Record, values: Record) -> tuple[str, ...]:
    """The previous values of all other fields survive this command."""
    rule = partial_update(form)
    if rule and values.get(rule[0], 0):
        return rule[1]
    return tuple(values)


def tiles(form, *sides):
    """Every tile that some case of a command reads or writes."""
    return [t for case in form.get("cases", ()) for side in sides or ("reads", "writes") for t in case[side] if isinstance(t, dict)]


def pooling_rows(isa, memory):
    """The most rows of ``memory`` that one store can pool, or 0."""
    return max((case["reads"][-1] for *_, form in commands(isa) for case in form.get("cases", ())
                if case["op"] == "pool" and case["reads"][0]["memory"] == memory), default=0)


def references(node: object) -> Iterator[list[Any]]:
    """Every field that an expression uses: ["this", field] or ["last", form, field], with a bank before the field."""
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list) and node and node[0] in ("this", "last"):
        yield node
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from references(item)


def satisfy(case, values):
    """Set the fields that a case tests and nothing has set, in ``values``: {() or (form, bank): {field: value}}.

    Returns whether the case applies then. A value that is only known when the program runs may be any that fits its field.
    """
    def hold(node, wanted):
        if isinstance(node, int):
            return node
        if node[0] in ("+", "*"):
            a, b = hold(node[1], 0), hold(node[2], 0)
            if not isinstance(a, int) or not isinstance(b, int):
                return None
            return a + b if node[0] == "+" else a * b
        if node[0] == "low":
            value = hold(node[1], wanted)
            return value & ((1 << node[2]) - 1) if isinstance(value, int) else value
        fields = values.setdefault(tuple(node[1:-1]) if node[0] == "last" else (), {})
        return fields.setdefault(node[-1], wanted)

    def test(node, outcome):
        op, *rest = node
        if op in ("this", "last"):
            found = hold(node, int(outcome))
            return isinstance(found, int) and bool(found) == outcome
        if op == "all":
            if outcome:
                return all([hold(field, value) == value for field, value in rest])
            return not all(values.get(tuple(f[1:-1]) if f[0] == "last" else (), {}).get(f[-1], 0) == value for f, value in rest)
        if op == "forward_rows":
            source, dest, count, capacity = rest
            start = hold(source, 0)
            args = (start, hold(dest, start), hold(count, 1))
            return all(type(v) is int for v in args) and forward_rows_fit(*args, capacity) == outcome
        field, value = rest
        if op == "==":
            return (hold(field, value) == value) if outcome else hold(field, int(value == 0)) != value
        found = hold(field, 0 if outcome else value + 1)
        return not isinstance(found, int) or (found <= value) == outcome

    ordered = sorted(case["when"], key=lambda t: (t[0][0] == "<=", not t[1]))
    return all([test(node, outcome) for node, outcome in ordered])  # fix values before bounds


def coverage(isa):
    """How many commands have fields only, operands too, or a named operation in some case."""
    levels = {"operation": [], "operands": [], "fields": []}
    for key, _, _, form in commands(isa):
        cases = form.get("cases")
        levels["fields" if not cases else "operation" if any(c["op"] for c in cases) else "operands"].append(key)
    return levels


def _validate_modes(isa: Record, numerics: Record | None) -> None:
    """A selector denotes one concrete field in this word or an unbanked setting."""
    from ..numerics.identity import supports_product_mode

    catalog = {key: form for key, _, _, form in commands(isa)}
    settings = {name: form for _, name, _, form in commands(isa) if is_setting(form) and not form.get("bank")}
    for key, form in catalog.items():
        children = form.get("emits", [])
        if (not set(children) <= catalog.keys() or len({c.partition(".")[0] for c in children}) != len(children)
                or any(catalog[c].get("availability", "available") != "available" for c in children)):
            raise ValueError(f"{key}: invalid emitted payload selection")
        if "reductions" not in form:
            continue
        binding = form["reductions"]
        select = binding["select"]
        limits = []
        for ref in select:
            match ref:
                case ["this", name]:
                    source = form
                case ["last", setting, name] if setting in settings:
                    source = settings[setting]
                case _:
                    raise ValueError(f"{key}: unknown reduction selector {ref}")
            fields = [f for r in source.get("registers", ()) for f in r["fields"]] or source.get("operands", [])
            matches = [f for f in fields if f["name"] == name]
            if len(matches) != 1:
                raise ValueError(f"{key}: unknown reduction selector {ref}")
            limits.append(matches[0])
        seen = set()
        if not binding["cases"] or len(set(map(tuple, select))) != len(select):
            raise ValueError(f"{key}: empty reduction table or duplicate selector")
        for variant in binding["cases"]:
            values = tuple(variant["values"])
            if (len(values) != len(limits) or values in seen or any(
                    type(v) is not int or not f.get("minimum", 0) <= v <= f.get("maximum", (1 << f["width"]) - 1)
                    or v % f.get("step", 1) for v, f in zip(values, limits, strict=True))):
                raise ValueError(f"{key}: invalid reduction selector values")
            if numerics is not None and not supports_product_mode(numerics, variant):
                raise ValueError(f"{key}: invalid reduction case")
            seen.add(values)


def validate(isa, memories, formats, numerics=None):
    """Every operation, field, memory and format a command names must be declared."""
    _validate_modes(isa, numerics)
    rows = [r for r in commands(isa) if "cases" in r[3]]
    forms = {name: (own, form["bank"]) for _, name, own, form in rows}
    known, declared = {"host", *memories, *isa.get("state", {})}, {row["id"] for row in isa["instructions"]}
    for key, _, own, form in rows:
        if not form["cases"]:
            raise ValueError(f"{key}: no case is described")
        if update := partial_update(form):
            flag, changed = update
            if (not changed or len(changed) != len(set(changed)) or
                    not set(changed) <= own - {flag, form["bank"]}):
                raise ValueError(f"{key}: invalid partial update fields")
        for case in form["cases"]:
            if case["op"] == "pool":
                pool_inputs(case["reads"])
            if "numerical" in case:
                binding = case["numerical"]
                if case["op"] in ("parallel", "config") or not isinstance(binding, dict):
                    raise ValueError(f"{key}: invalid numerical binding")
                if numerics is not None:
                    rule = numerics.get("elementwise", {}).get(binding["rule"]) if "rule" in binding else binding
                    if not rule or len(rule.get("operations", [])) != 1:
                        raise ValueError(f"{key}: a numerical rule must declare one operation")
                    if rule.get("rounding") not in {"function", "table", "truncate", "nearest_even", "exact"}:
                        raise ValueError(f"{key}: unknown rounding mode")
                    if rule["rounding"] == "function" and rule.get("function") not in numerics["functions"]:
                        raise ValueError(f"{key}: missing numerical function")
            if "scaler_driver" in case and (case["op"] != "rescale" or not isinstance(case["scaler_driver"], str)
                                             or not case["scaler_driver"]):
                raise ValueError(f"{key}: invalid simulator scaler")
            if "identity" in case and (not isinstance(case["identity"], str) or not case["identity"].isidentifier()):
                raise ValueError(f"{key}: invalid mathematical identity")
            block_ops = {"block_codes", "block_scales"}
            if case["op"] in block_ops or ("block" in case and case["op"] != "parallel"):
                raise ValueError(f"{key}: block results need a simultaneous output pair")
            if case["op"] == "parallel":
                outputs = case.get("results", [])
                if any(o["op"] in block_ops for o in outputs) and "block" not in case:
                    raise ValueError(f"{key}: missing block geometry")
                if (len(outputs) < 2 or len(outputs) != len(case["writes"])
                        or any(r["op"] not in OPS - {"config", "pool"} or type(r["arity"]) is not int
                               or r["arity"] < 1 for r in outputs)
                        or sum(r["arity"] for r in outputs) != len(case["reads"])
                        or sum(t["memory"] == "host" for t in case["writes"]) > 1
                        or any(t["memory"] == "host" and not t["format"] for t in case["writes"])):
                    raise ValueError(f"{key}: invalid simultaneous outputs")
                if "block" in case:
                    block = case["block"]
                    if ([o["op"] for o in outputs] != ["block_codes", "block_scales"]
                            or any(type(block.get(k)) is not int or block[k] <= 0
                                   for k in ("row_step", "elements", "multiple", "limit"))
                            or type(block.get("column_step", block["elements"])) is not int
                            or block.get("column_step", block["elements"]) < 1
                            or block.get("column_step", block["elements"]) % block["elements"]
                            or block["limit"] < block["multiple"]
                            or block.get("order") != "block_major" or len(case["reads"]) != 2
                            or case["reads"][0] != case["reads"][1]
                            or case["writes"][0]["memory"] == "host" or case["writes"][1]["memory"] != "host"):
                        raise ValueError(f"{key}: invalid block result layout")
            elif len(case["writes"]) != int(case["op"] != "config"):
                raise ValueError(f"{key}: wrong number of destinations")
            elif case["op"] is not None and case["op"] not in OPS:
                raise ValueError(f"{key}: {case['op']} is not a shared operation")
            for tile in (t for side in ("reads", "writes") for t in case[side] if isinstance(t, dict)):
                read = tile not in case["writes"]
                host = tile["memory"] == "host"
                if (tile["accumulate"] and (read or host) or tile["null_is_zero"] and not (read and host) or tile["aligned"] and not host
                        or tile["transposed"] and case["op"] != "matmul"):
                    raise ValueError(f"{key}: a property of {tile['memory']} has no meaning there")
        for node in references([form["cases"], form["forbidden"]]):
            scope, bank = (own, None) if node[0] == "this" else forms.get(node[1], (set(), None))
            if node[0] == "last" and len(node) == 4 and isinstance(node[2], str) and node[2] not in own:
                raise ValueError(f"{key}: unknown bank selector {node[2]}")
            if node[-1] not in scope or node[0] == "last" and (len(node) == 4) != (bank is not None):
                raise ValueError(f"{key}: {'.'.join(map(str, node[1:]))} is not a field of a described command")
        for tile in tiles(form):
            for name in {tile["memory"], tile["through"] or "host"} - known:
                raise ValueError(f"{key}: {name} is not a declared memory")
            if tile["format"] not in (None, *formats):
                raise ValueError(f"{key}: {tile['format']} is not a declared format")
        if unknown := set(form["then"]) - declared:
            raise ValueError(f"{key}: {min(unknown)} is not an instruction")
        if form["bank"] not in (None, *own):
            raise ValueError(f"{key}: {form['bank']} is not a field of this command")
