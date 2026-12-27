"""What a command reads, writes and computes, in terms every target shares.

A spec says it with a short function per command, like the pseudo-code of an ISA manual:

    def mvout(host: Host[last.store], source: Local):
        "Store local rows to host."
        host[:] = source

A parameter is a field of the command, or with an :class:`Operand` annotation all the fields that start with its name.
The operand's class says once, for all commands, which tile those fields name and what happens on the way to it.
``last.store`` is the last ``store`` command. A test on a field splits the command into cases. ``assert`` is a rule of
the hardware, with the reason: a program that breaks it is wrong. :func:`assume` limits what the spec describes: nothing
is known about a program that goes beyond it. :func:`describe` runs the function once per case and returns plain data,
which is all that a checker sees. A command without a function has fields only; a spec can grow one command at a time.
"""

import inspect
from dataclasses import dataclass, fields, is_dataclass, replace

ELEMENTWISE = frozenset("""add sub mul minimum maximum adds muls relu exp exp2 reciprocal square cube
                           sin cos tanh log2 sqrt""".split())
OPS = ELEMENTWISE | {"config", "move", "matmul", "rescale", "pool"}

_way = None  # the case that `describe` is following


class Value:
    """A number known when the command issues."""

    def __init__(self, *node):
        self.node = list(node)

    def __add__(self, other): return Value("+", self, other)
    def __lshift__(self, bits): return Value("<<", self, bits)
    def __eq__(self, other): return Value("==", self, other)
    def __le__(self, other): return Value("<=", self, other)
    def low(self, bits): return Value("low", self, bits)
    __hash__ = object.__hash__

    def __bool__(self):
        if _way is None:
            raise TypeError("a field has a value only inside a command's function")
        return _way.test(record(self))


class _Command:
    def __init__(self, *path):
        self._path = path

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Value(*self._path, name)

    def __getitem__(self, bank):
        return _Command(*self._path, bank)


class _Last:
    def __getattr__(self, form):
        return _Command("last", form)


own, last = _Command("this"), _Last()  # this command's fields, and the last command of a form


class Operand:
    """The fields of one operand: ``source.row`` is the field ``source_row``.

    A subclass gives the :class:`Tile` they name. It can redefine what reading or writing the operand does.
    The annotation ``Host[last.store]`` is a ``Host`` whose ``setting`` is the last ``store`` command.
    """

    def __init__(self, name, command=own, setting=None):
        self._name, self._command, self.setting = name, command, setting

    def __class_getitem__(cls, setting):
        return lambda name: cls(name, setting=setting)

    def __getattr__(self, part):
        return getattr(self._command, f"{self._name}_{part}")

    def read(self): return self.tile()
    def write(self, value): self.tile()[:] = value
    def __setitem__(self, everything, value): self.write(value)


def matches(operand, **values):
    """True when each named field has the given value."""
    return Value("all", *([getattr(operand, name), value] for name, value in values.items()))


@dataclass(frozen=True)
class Registers:
    """A register file whose registers each hold rows x lanes elements."""
    count: int
    rows: int
    lanes: int
    format: str
    wraps: bool = False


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
    transposed: bool = False
    accumulate: object = False     # a write adds to what is there
    null_is_zero: bool = False     # address zero reads as zeros
    aligned: object = False        # every element starts at a multiple of its size
    copy: object = None            # which copy of a register file that every engine has
    through: str | None = None     # loaded into this register first, where it stays

    def __matmul__(self, other): return Result("matmul", self, other)
    def __add__(self, other): return Result("add", self, other)
    def __sub__(self, other): return Result("sub", self, other)
    def __mul__(self, other): return Result("mul", self, other)

    def __setitem__(self, everything, value):
        _way.write(self, value)

    def __iadd__(self, value):
        _way.write(replace(self, accumulate=True), value)
        return self


class Result:
    """A shared operation on tiles and numbers. Without a name, only what it depends on is described."""

    def __init__(self, op, *reads, format=None):
        self.op, self.reads, self.format = op, reads, format


def rescale(rows, factor, *, to, relu=False):
    """Multiply integers by a binary32 factor, given by its bits, round to the nearest even one and clip to a format."""
    return Result("rescale", rows, factor, relu, format=to)


def pool(pixels, *, size, stride, image, out, line, bank):
    """The maximum over square windows of a rescaled image that has one pixel in each row.

    ``image`` and ``out`` are heights and widths. Output pixel (y, x) is the maximum over the size x size pixels from
    (y * stride, x * stride) on, and goes to row y * line + x. The command waits only for loads into the ``bank`` rows
    that its first row is in.
    """
    return Result("pool", *pixels.reads, size, stride, *image, *out, line, bank, format=pixels.format)


def undescribed(*reads):
    return Result(None, *reads)


class _Undescribed(Exception):
    pass


def assume(holds):
    """The spec describes the command only when this holds. What it does otherwise is not known."""
    if not holds:
        raise _Undescribed


def record(value):
    """Plain data for the design record."""
    if isinstance(value, Value):
        return [record(v) for v in value.node]
    if is_dataclass(value):
        return {f.name: record(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: record(v) for k, v in value.items()}
    return [record(v) for v in value] if isinstance(value, (tuple, list)) else value


class _Way:
    """One case of a command: the outcome of each test on the way, and what is written."""

    def __init__(self, outcomes):
        self.outcomes, self.tests, self.writes = outcomes, [], []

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
        self.writes.append((value.op, reads, self.settled(replace(tile, format=value.format or tile.format))))

    def settled(self, tile):
        """`a and b` is the field `a` when that is false; here its value is known then."""
        def value(node):
            return next((outcome for seen, outcome in self.tests if seen == record(node)), node)
        return replace(tile, accumulate=value(tile.accumulate), aligned=value(tile.aligned))

    def record(self):
        if not self.writes:
            return {"when": record(self.tests), "op": "config", "reads": [], "writes": []}
        *loads, (op, reads, into) = self.writes  # registers may be loaded first, and stay loaded
        loaded = {tile.memory: source for _, (source,), tile in loads}
        reads = [replace(loaded.pop(r.memory), through=r.memory) if isinstance(r, Tile) and r.memory in loaded else r for r in reads]
        if loaded:
            raise ValueError(f"writes {min(loaded)} and then something that does not use it")
        return {"when": record(self.tests), "op": op, "reads": record(reads), "writes": [record(into)]}


def describe(function, *, setting=None):
    """The cases of a command: under which tests on its fields it does which operation, from where to where. Then the
    uses that the hardware forbids: under which tests, and why."""
    global _way
    if not __debug__:
        raise RuntimeError("specs use `assert`, which python -O removes")
    operands = []
    for name, param in inspect.signature(function).parameters.items():
        annotation = param.annotation
        if annotation is param.empty:
            operand = getattr(own, name)
        elif setting is None:
            operand = annotation(name)
        elif isinstance(annotation, type) and issubclass(annotation, Operand):
            operand = annotation(name, setting=setting)
        else:
            raise ValueError(f"{name}: a variant needs an operand without a prebound setting")
        operands.append(operand)
    cases, forbidden, todo = [], [], [[]]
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


def behavior(function, *, bank=None, then=(), setting=None):
    """The record fields for what a command does; empty when it has no function.

    ``bank`` is the field that picks which copy of a setting the command writes. ``then`` names the instructions that
    complete it: one of them comes next, except for moves of rows it does not name.
    """
    if function is None:
        return {}
    cases, forbidden = describe(function, setting=setting)
    return {"cases": cases, "forbidden": forbidden, "bank": bank, "then": list(then)}


def commands(isa):
    """(key, form name, its fields, its row) for every command form."""
    for row in isa["instructions"]:
        parts = {p for d in row["operand_domains"] for p in d["fields"]}
        names = {o["name"] for o in row["operands"]} - parts | {d["name"] for d in row["operand_domains"]} | set(row.get("fixed", {}))
        for form in row.get("payloads") or [row]:
            if "registers" in form:
                yield f"{row['id']}.{form['name']}", form["name"], {f["name"] for r in form["registers"] for f in r["fields"]}, form
            else:
                yield row["id"], row["id"], names, form


def is_setting(form):
    """Whether a command only sets what later ones use."""
    return any(case["op"] == "config" for case in form.get("cases", ()))


def tiles(form, *sides):
    """Every tile that some case of a command reads or writes."""
    return [t for case in form.get("cases", ()) for side in sides or ("reads", "writes") for t in case[side] if isinstance(t, dict)]


def pooling_rows(isa, memory):
    """The most rows of ``memory`` that one store can pool, or 0."""
    return max((case["reads"][-1] for *_, form in commands(isa) for case in form.get("cases", ())
                if case["op"] == "pool" and case["reads"][0]["memory"] == memory), default=0)


def references(node):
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
        field, value = rest
        if op == "==":
            return (hold(field, value) == value) if outcome else hold(field, int(value == 0)) != value
        found = hold(field, 0 if outcome else value + 1)
        return not isinstance(found, int) or (found <= value) == outcome

    return all([test(node, outcome) for node, outcome in sorted(case["when"], key=lambda t: not t[1])])  # those that fix a value first


def coverage(isa):
    """How many commands have fields only, operands too, or a named operation in some case."""
    levels = {"operation": [], "operands": [], "fields": []}
    for key, _, _, form in commands(isa):
        cases = form.get("cases")
        levels["fields" if not cases else "operation" if any(c["op"] for c in cases) else "operands"].append(key)
    return levels


def validate(isa, memories, formats):
    """Every operation, field, memory and format a command names must be declared."""
    rows = [r for r in commands(isa) if "cases" in r[3]]
    forms = {name: (own, form["bank"]) for _, name, own, form in rows}
    known, declared = {"host", *memories, *isa.get("state", {})}, {row["id"] for row in isa["instructions"]}
    for key, _, own, form in rows:
        if not form["cases"]:
            raise ValueError(f"{key}: no case is described")
        for case in form["cases"]:
            if case["op"] is not None and case["op"] not in OPS:
                raise ValueError(f"{key}: {case['op']} is not a shared operation")
            for tile in (t for side in ("reads", "writes") for t in case[side] if isinstance(t, dict)):
                read = tile not in case["writes"]
                host = tile["memory"] == "host"
                if (tile["accumulate"] and (read or host) or tile["null_is_zero"] and not (read and host) or tile["aligned"] and not host
                        or tile["transposed"] and case["op"] != "matmul"):
                    raise ValueError(f"{key}: a property of {tile['memory']} has no meaning there")
        for node in references([form["cases"], form["forbidden"]]):
            scope, bank = (own, None) if node[0] == "this" else forms.get(node[1], (set(), None))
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
