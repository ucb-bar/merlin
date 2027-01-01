"""What a command reads, writes and computes, in terms every target shares.

A spec says it with a short function per command, like the pseudo-code of an ISA manual:

    def mvout(host: Annotated[Host, last.store], source: Local):
        "Store local rows to host."
        host[:] = source

A parameter is a field of the command, or with an :class:`Operand` annotation all the fields that start with its name.
The operand's class says once, for all commands, which tile those fields name and what happens on the way to it.
``last.store`` is the last ``store`` command. A test on a field splits the command into cases. ``assert`` is a rule of
the hardware, with the reason: a program that breaks it is wrong. :func:`assume` limits what the spec describes: nothing
is known about a program that goes beyond it. :func:`describe` runs the function once per case and returns plain data,
which is all that a checker sees. A command without a function has fields only; a spec can grow one command at a time.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Annotated, Any, TypedDict, get_args, get_origin

from ..views import Record

ELEMENTWISE = frozenset("""add sub mul minimum maximum adds muls relu exp exp2 reciprocal square cube
                           sin cos tanh log2 sqrt""".split())
OPS = ELEMENTWISE | {"config", "move", "matmul", "rescale", "pool", "block_codes", "block_scales"}

_way = None  # the case that `describe` is following


class Value:
    """A number known when the command issues."""

    def __init__(self, *node):
        self.node = list(node)

    def __add__(self, other): return Value("+", self, other)
    def __mul__(self, other): return Value("*", self, other)
    def __floordiv__(self, other): return Value("//", self, other)
    def __lshift__(self, bits): return Value("<<", self, bits)
    def __eq__(self, other): return Value("==", self, other)
    def __le__(self, other): return Value("<=", self, other)
    def low(self, bits: int) -> Value: return Value("low", self, bits)
    __hash__ = object.__hash__

    def __bool__(self):
        if _way is None:
            raise TypeError("a field has a value only inside a command's function")
        return _way.test(record(self))


class Setting:
    def __init__(self, *path):
        self._path = path

    def __getattr__(self, name: str) -> Value:
        if name.startswith("__"):
            raise AttributeError(name)
        return Value(*self._path, name)

    def __getitem__(self, bank: int | str) -> Setting:
        return Setting(*self._path, bank)


class _Last:
    def __getattr__(self, form: str) -> Setting:
        return Setting("last", form)


own, last = Setting("this"), _Last()  # this command's fields, and the last command of a form


class Operand:
    """The fields of one operand: ``source.row`` is the field ``source_row``.

    A subclass gives the :class:`Tile` they name. It can redefine what reading or writing the operand does.
    The annotation ``Annotated[Host, last.store]`` is a ``Host`` whose ``setting`` is the last ``store`` command.
    """

    def __init__(self, name: str, command: Setting = own, setting: Setting | None = None) -> None:
        self._name, self._command, self._setting = name, command, setting

    @property
    def setting(self) -> Setting:
        if self._setting is None:
            raise ValueError(f"{self._name} has no bound setting")
        return self._setting

    def __class_getitem__(cls, setting):
        return lambda name: cls(name, setting=setting)

    def __getattr__(self, part: str) -> Value:
        return getattr(self._command, f"{self._name}_{part}")

    def read(self): return self.tile()
    def write(self, value): self.tile()[:] = value
    def __setitem__(self, everything, value): self.write(value)


def matches(operand: Operand, **values: int) -> Value:
    """True when each named field has the given value."""
    return Value("all", *([getattr(operand, name), value] for name, value in values.items()))


def forward_rows(source: Value, destination: Value, count: Value, *, capacity: int) -> Value:
    """Require contiguous increasing rows, allowing in-place updates without unread input aliases."""
    if type(capacity) is not int or capacity < 1 or any(v.node[0] != "this" for v in (source, destination, count)):
        raise ValueError("forward rows require three command fields and a positive capacity")
    return Value("forward_rows", source, destination, count, capacity)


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
    """Where rows of elements sit. Assigning to ``tile[:]`` writes them and ``tile +=`` adds to them."""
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

    def __matmul__(self, other): return Result("matmul", self, other)
    def __add__(self, other): return Result("adds" if isinstance(other, Value) else "add", self, other)
    def __sub__(self, other): return Result("sub", self, other)
    def __mul__(self, other): return Result("muls" if isinstance(other, Value) else "mul", self, other)

    def write(self, value: Tile | Result, description: str | None = None) -> TileWrite:
        """Declare a register equation. A tile alone is a bit-preserving move."""
        result = Result("move", value) if isinstance(value, Tile) else value
        if description is None:
            description = (result.identity or result.op or "").replace("_", " ")
        return TileWrite(self, result, description)

    def __setitem__(self, everything, value):
        _way.write(self, value)

    def __iadd__(self, value):
        _way.write(replace(self, accumulate=True), value)
        return self


class Result:
    """A shared operation on tiles and numbers. Without a name, only what it depends on is described."""

    def __init__(self, op: str | None, *reads: object, format: str | None = None, identity: str | None = None,
                 scaler_driver: str | None = None, numerical: dict | None = None) -> None:
        self.op, self.reads, self.format = op, reads, format
        self.identity, self.scaler_driver = identity, scaler_driver
        self.numerical = numerical


def lanes(operation: str, *sources: Tile | Value) -> Result:
    """A named tile operation. Its numerical rule is bound by the instruction table."""
    if not operation.isidentifier() or not sources:
        raise ValueError("expected a lane operation and its inputs")
    return Result(operation, *sources) if operation in OPS else Result(None, *sources, identity=operation)


@dataclass(frozen=True)
class TileWrite:
    """One register destination and the exact inputs to its operation."""

    destination: Tile
    value: Result
    description: str

    def reads(self, source: Tile) -> bool:
        """Compare operands by identity. Equality on a command field would branch on its value."""
        return any(operand is source for operand in self.value.reads)

    @property
    def operation(self) -> str:
        operation = self.value.identity or self.value.op
        if not operation or not self.description.strip():
            raise ValueError("expected a named and described tile operation")
        return operation

    def body(self, numerical: Record | None) -> Callable[[], None]:
        if numerical is None and self.operation != "move":
            raise ValueError(f"missing numerical rule for {self.operation}")
        value = self.value
        if value.numerical is not None or value.scaler_driver is not None:
            raise ValueError("bind numerical rules once in the tile table")
        result = Result(value.op, *value.reads, format=value.format, identity=value.identity, numerical=numerical)

        def write() -> None:
            self.destination[:] = result

        return write


def selector_cases(variants: list[Record], selector: str) -> dict[int, Record]:
    """The same selector must identify a single equation in the spec and the exported ISA."""
    result = {}
    for case in variants:
        codes = [expr[2] for expr, truth in case["when"]
                 if truth and len(expr) == 3 and expr[:2] == ["==", ["this", selector]]]
        if len(codes) != 1 or type(codes[0]) is not int or codes[0] in result:
            raise ValueError("expected a unique selector for each row operation")
        result[codes[0]] = case
    return result


def select_tile(selector: Value, codes: tuple[str, ...], table: type, *, numerics: Mapping[str, Record]) -> TileWrite:
    """Issue one equation inside a command. An encoded selector without a body stays undescribed."""
    equations = {name: write for name, write in vars(table).items() if not name.startswith("_")}
    if len(set(codes)) != len(codes) or not equations or not equations.keys() <= set(codes):
        raise ValueError("tile equations require distinct, matching selectors")
    for index, name in enumerate(codes):
        if name not in equations:
            continue
        write = equations[name]
        if not isinstance(write, TileWrite):
            raise TypeError(f"{name}: expected a tile write")
        if selector == index:
            write.body(numerics.get(write.operation))()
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


class _Way:
    """One case of a command: the outcome of each test on the way, and what is written."""

    def __init__(self, outcomes: list[bool]) -> None:
        self.outcomes = outcomes
        self.tests: list[tuple[object, bool]] = []
        self.writes: list[tuple[str | None, list[object], Tile]] = []
        self.parallel = False
        self.block: Record | None = None
        self.numerical: Record | None = None
        self.identities: list[str | None] = []
        self.scaler_driver: str | None = None
        self.updates: list[str] = []

    def test(self, node):
        for seen, outcome in self.tests:
            if seen == node:
                return outcome
        outcome = self.outcomes[len(self.tests)] if len(self.tests) < len(self.outcomes) else True
        self.tests.append((node, outcome))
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
        self.writes.append((value.op, reads, self.settled(replace(tile, format=value.format or tile.format))))

    def settled(self, tile):
        """`a and b` is the field `a` when that is false; here its value is known then."""
        def value(node):
            return next((outcome for seen, outcome in self.tests if seen == record(node)), node)
        return replace(tile, accumulate=value(tile.accumulate), aligned=value(tile.aligned))

    def record(self):
        if self.updates:
            if self.writes:
                raise ValueError("only configuration instructions can update selected fields")
            return {"when": record(self.tests), "op": "config", "reads": [], "writes": [], "updates": self.updates}
        if not self.writes:
            return {"when": record(self.tests), "op": "config", "reads": [], "writes": []}
        if self.parallel:
            if any(self.identities) or self.numerical:
                raise ValueError("parallel outputs require shared operations")
            return {"when": record(self.tests), "op": "parallel",
                    **({"block": record(self.block)} if self.block else {}),
                    "results": [{"op": op, "arity": len(args)} for op, args, _ in self.writes],
                    "reads": record([arg for _, args, _ in self.writes for arg in args]),
                    "writes": record([dest for _, _, dest in self.writes])}
        *loads, (op, reads, into) = self.writes  # registers may be loaded first, and stay loaded
        loaded = {tile.memory: source for _, (source,), tile in loads}
        reads = [replace(loaded.pop(r.memory), through=r.memory) if isinstance(r, Tile) and r.memory in loaded else r for r in reads]
        if loaded:
            raise ValueError(f"writes {min(loaded)} and then something that does not use it")
        case = {"when": record(self.tests), "op": op, "reads": record(reads), "writes": [record(into)]}
        if self.numerical:
            case["numerical"] = record(self.numerical)
        if self.scaler_driver:
            case["scaler_driver"] = self.scaler_driver
        if self.identities[-1]:
            case["identity"] = self.identities[-1]
        return case


def describe(function: Callable[..., None], *, setting: Setting | None = None) -> tuple[list[Record], list[Record]]:
    """The cases of a command: under which tests on its fields it does which operation, from where to where. Then the
    uses that the hardware forbids: under which tests, and why."""
    global _way
    if not __debug__:
        raise RuntimeError("specs use `assert`, which python -O removes")
    operands = []
    for name, param in inspect.signature(function).parameters.items():
        annotation = param.annotation
        if annotation is param.empty or annotation is Value:
            operand = getattr(own, name)
        elif get_origin(annotation) is Annotated:
            base, *metadata = get_args(annotation)
            if (not isinstance(base, type) or not issubclass(base, Operand) or len(metadata) != 1
                    or not isinstance(metadata[0], Setting) or setting is not None):
                raise ValueError(f"{name}: expected one operand and one command setting")
            operand = base(name, setting=metadata[0])
        elif setting is None:
            operand = annotation(name)
        elif isinstance(annotation, type) and issubclass(annotation, Operand):
            operand = annotation(name, setting=setting)
        else:
            raise ValueError(f"{name}: a variant needs an operand without a prebound setting")
        operands.append(operand)
    cases, forbidden = [], []
    todo: list[list[bool]] = [[]]
    while todo:
        _way = way = _Way(todo.pop())
        try:
            function(*operands)
            cases.append(way.record())
        except _Undescribed:
            pass
        except AssertionError as rule:
            if not rule.args:
                raise ValueError(f"{function.__name__}: an `assert` needs a reason; use `assume` for what is not described") from None
            forbidden.append({"when": record(way.tests), "why": rule.args[0]})
        finally:
            _way = None
        taken = [outcome for _, outcome in way.tests]
        todo += [[*taken[:i], False] for i in range(len(way.outcomes), len(taken))]
    return cases, forbidden


def behavior(function: Callable[..., None] | None, *, bank: str | None = None, then: tuple[str, ...] = (),
             setting: Setting | None = None) -> Record:
    """The record fields for what a command does; empty when it has no function.

    ``bank`` is the field that picks which copy of a setting the command writes. ``then`` names the instructions that
    complete it: one of them comes next, except for moves of rows it does not name.
    """
    if function is None:
        return {}
    cases, forbidden = describe(function, setting=setting)
    return {"cases": cases, "forbidden": forbidden, "bank": bank, "then": list(then)}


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


def partial_update(form: Record) -> tuple[str, tuple[str, ...]] | None:
    """Identify the flag and its write set. All other cases must clear the flag."""
    cases = form.get("cases", ())
    partial = [case for case in cases if "updates" in case]
    if not partial:
        return None
    if len(partial) != 1 or any(case["op"] != "config" for case in cases):
        raise ValueError("expected a single flagged configuration update")
    case = partial[0]
    match case["when"]:
        case [[["this", str(flag)], True]]:
            if any([["this", flag], False] not in other["when"] for other in cases if other is not case):
                raise ValueError("full and partial updates need disjoint flags")
            return flag, tuple(case["updates"])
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
