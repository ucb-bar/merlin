"""Does a command stream compute the required result within the target's transfer limits?

The engine runs the stream on names instead of numbers, using only the operations and operands
declared in the design's ISA. It never names a target. A verdict is a returned report, `Refuted` or `Abstained`.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import prod

from merlin.contracts.isa.operands import commands, is_setting, references

UNKNOWN, UNDESCRIBED, ZERO = ("unknown",), ("undescribed",), Counter()
HOST_STORE = "host.store"  # the stream entry for a write by host code
HOST = ("host",)


class Refuted(Exception):
    """The stream breaks a declared limit or computes something else."""


class Unset(Refuted):
    """A command uses a setting that nothing has set."""


class Abstained(Exception):
    """The spec does not describe enough to decide."""


def term(value):
    """Any value as a sum of products."""
    return value if isinstance(value, Counter) else Counter({(value,): 1})


def key(value):
    return frozenset(value.items()) if isinstance(value, Counter) else value


class Place:
    """A tile whose addresses are known: where element (row, column) sits."""

    def __init__(self, machine, tile, value):
        self.name, self.through = tile["memory"], None
        self.at, self.rows, self.columns = value(tile["at"]), value(tile["rows"]), value(tile["columns"])
        self.setting = tile["at"][1] if isinstance(tile["at"], list) and tile["at"][0] == "last" else None  # that names its rows
        self.stride, self.block, self.format = value(tile["stride"]), value(tile["block_stride"]), tile["format"]
        self.transposed, self.null = tile["transposed"], tile["null_is_zero"] and self.at == 0
        self.accumulate, self.aligned = value(tile["accumulate"]), value(tile["aligned"])
        self.step = 1  # how many numbers of a row in host memory make one value
        self.store = store = machine.stores.get(self.name)
        if store:
            self.format = self.format or store["format"]
            self.parts = machine.bits[self.format] // machine.bits[store["format"]]
            self.width = store["lanes"] // self.parts
            self.first = self.at * store["unit"][0] // store["unit"][1]
            if store["registers"]:
                self.rows, self.columns = self.rows or store["registers"], self.columns or store["lanes"]
            if self.block is not None and self.rows is not None and self.rows > self.block:
                raise Refuted(f"puts blocks of {self.rows} rows only {self.block} rows apart")
            self.block = self.block if self.block is not None else store["registers"] or 1
            if tile["copy"] is not None:
                self.name = f"{self.name}[{value(tile['copy'])}]"

    def cell(self, row, column):
        if self.transposed:
            row, column = column, row
        row = self.first + row * (1 if self.stride is None else self.stride) + column // self.width * self.block
        if row >= self.store["rows"]:
            if not self.store["wraps"]:
                raise Refuted(f"{self.name} has no row {row}")
            row %= self.store["rows"]
        return row, column % self.width

    def end(self, rows, columns):
        """One past the last row that `rows` x `columns` elements reach."""
        if self.transposed:
            rows, columns = columns, rows
        return self.first + (rows - 1) * (1 if self.stride is None else self.stride) + (columns - 1) // self.width * self.block + 1


class Windows:
    """The windows of a pooling store: for each row it writes, the image rows it takes the maximum over."""

    def __init__(self, image, into, size, stride, rows, columns, out_rows, out_columns, line, bank):
        self.size, self.stride, self.line = size, stride, line
        self.columns, self.out_rows, self.out_columns = columns, out_rows, out_columns
        if min(size, out_rows, out_columns) < 1:
            raise Refuted("pools nothing")
        if (out_rows - 1) * stride + size > rows or (out_columns - 1) * stride + size > columns:
            raise Refuted("pools windows that reach outside their image")
        if out_rows > 1 and line < out_columns:
            raise Refuted("pools two output pixels into one row")
        if image.first % bank + rows * columns > bank:
            raise Refuted(f"pools {rows * columns} rows from row {image.first} on, past the {bank} it waits for")
        image.rows, into.rows = rows * columns, (out_rows - 1) * line + out_columns

    def __iter__(self):
        for y, x in product(range(self.out_rows), range(self.out_columns)):
            yield y * self.line + x, [(y * self.stride + i) * self.columns + x * self.stride + j
                                      for i, j in product(range(self.size), repeat=2)]


@dataclass(frozen=True)
class Touch:
    """What one command reads and writes, or the reason that is not known."""

    op: str | None = None
    reads: tuple = ()
    write: Place | None = None
    problem: Exception | None = None

    def extent(self, place):
        """Rows and columns of an operand; one that names none is as large as the other."""
        size = lambda axis: next(n for p in (place, *self.reads, self.write) if (n := getattr(p, axis)) is not None)  # noqa: E731
        return size("rows"), size("columns")

    def rows(self, *places):
        """The rows of on-chip memory that these operands cover, by memory."""
        return [(p.name, range(p.first, p.end(*self.extent(p)))) for p in places if p and p.store and not p.store["registers"]]

    def meets(self, other, places):
        """Whether the other one uses some row of these operands."""
        return any(a == b and max(r.start, s.start) < min(r.stop, s.stop)
                   for a, r in self.rows(*places) for b, s in other.rows(*other.reads, other.write))


class Machine:
    """Values here are sums of products of input elements. A subclass may use others: it redefines the parts below, `outcome` and the host's memory."""

    zero = ZERO

    def missing(self, name, row, lane):
        """What storage holds that no command has written."""
        return UNKNOWN

    def padding(self):
        """What a command writes where the spec does not say what."""
        return UNKNOWN

    def plus(self, old, new, format):
        return term(old) + term(new)

    def dot(self, pairs):
        """The sum of the products of pairs of elements."""
        total = Counter()
        for x, y in pairs:
            if x != ZERO and y != ZERO:
                total[tuple(sorted((self.key(x), self.key(y)), key=repr))] += 1
                self.terms += 1
        return total

    def __init__(self, design, inputs=(), output=None):
        self.commands = {k: (name, form) for k, name, _, form in commands(design.isa) if "cases" in form}
        self.fixed = {row["id"]: row.get("fixed", {}) for row in design.isa["instructions"]}
        self.bits = {name: f["bits"] for name, f in design.numerics["formats"].items()}
        self.movers, self.stores = design.software["transfers"], {}
        for name, m in design.software["memories"].items():
            row_bytes = m["row_elements"] * self.bits[m["format"]] // 8
            self.stores[name] = {"rows": m["bytes"] // row_bytes, "lanes": m["row_elements"], "format": m["format"],
                                 "unit": (m["address_unit"]["bytes"], row_bytes), "registers": None, "wraps": False}
        for name, m in design.isa.get("state", {}).items():
            self.stores[name] = {"rows": m["count"] * m["rows"], "lanes": m["lanes"], "format": m["format"],
                                 "unit": (m["rows"], 1), "registers": m["rows"], "wraps": m["wraps"]}
        self.unordered = {direction for m in self.movers.values() for direction in m.get("unordered", ())}
        self.landing = {}  # rows of loads that may still be in flight: {(memory, row): {lane: value}}
        self.maximum = {key: {f["name"]: f["maximum"] for r in form.get("registers", ()) for f in r["fields"] if "maximum" in f}
                        for key, (_, form) in self.commands.items()}
        self.then = {key.partition(".")[0]: form["then"] for key, (_, form) in self.commands.items() if form.get("then")}
        self.previous, self.between = None, []  # the instruction issued last; moves since, when another must complete it
        self.setters = {name: key for key, (name, form) in self.commands.items() if is_setting(form)}
        self.inputs, self.output, self.last, self.memory, self.result, self.terms = inputs, output, {}, {}, {}, 0

    def key(self, value):
        """A value as part of a larger one."""
        return key(value)

    def across(self, columns, *places):
        """The columns where the values of a row begin. Here, each number is a value."""
        return range(columns)

    def value(self, node, this):
        if not isinstance(node, list):
            return node
        op, *rest = node
        if op == "this":
            return this[rest[0]]
        if op == "last":
            command = tuple(rest[:-1])
            if command not in self.last:
                bank = f" {command[1]}" if len(command) > 1 else ""
                raise Unset(f"uses {rest[-1]}, which no {self.setters.get(command[0], command[0])}{bank} has set yet")
            if isinstance(self.last[command], str):
                raise Abstained(self.last[command])
            return self.last[command][rest[-1]]
        if op == "all":
            return all(self.value(field, this) == value for field, value in rest)
        a, *b = (self.value(n, this) for n in rest)
        return {"+": lambda: a + b[0], "<<": lambda: a << b[0], "low": lambda: a & (1 << b[0]) - 1,
                "==": lambda: a == b[0], "<=": lambda: a <= b[0]}[op]()

    def setting(self, bound):
        """The value in force of a field that a binding of the spec names: [instruction, form, register, field, ...]."""
        return self.value(["last", self.commands[f"{bound[0]}.{bound[1]}"][0], bound[3]], {})

    def issue(self, at, command, this):
        if command is None:  # the host waits for everything issued so far
            self.landing.clear()
            return
        if command == HOST_STORE:
            self.host_store(this["address"], this["size"])
            return
        try:
            op, sources, into = self.operands(command, this)
            self.follow(command.partition(".")[0], Touch(op, tuple(p for p in sources if isinstance(p, Place)), into))
            moved = [p for p in (*sources, into) if isinstance(p, Place) and (p.through or op not in ("matmul", None))]
            if any(0 in (p.rows, p.columns) for p in moved):
                raise Refuted("moves no rows or columns")
            for i, place in enumerate(sources):
                if isinstance(place, Place) and place.through:
                    self.move("move", [place], place.through)
                    sources[i] = place.through
            if op != "config":
                {"move": self.move, "matmul": self.matmul, "rescale": self.rescale, "pool": self.pool, None: self.undescribed}.get(op, self.elementwise)(op or command, sources, into)
        except Refuted as error:  # inside a pair the spec does not say which use of a row comes first
            raise (Abstained if self.between else type(error))(f"command {at} {command}: {error}") from None

    def follow(self, name, touch):
        """A command that another completes comes right before that one, except for moves of rows it does not name."""
        for first, then in self.then.items():
            if (self.previous == first) != (name in then):
                if self.previous == first and touch.op == "move":
                    return self.between.append(touch)
                raise Refuted(f"{first} and the {' or '.join(then)} that completes it are not issued one after the other")
        named = [p for p in (*touch.reads, touch.write) if p and self.setters.get(p.setting, "").partition(".")[0] == self.previous]
        if any(touch.meets(move, named) for move in self.between):
            raise Abstained(f"a move between {self.previous} and {name} uses rows {self.previous} names, "
                            "and the spec does not say which is first")
        self.previous, self.between = name, []

    def operands(self, command, this):
        """(operation, sources, destination) of a command issued now. A `config` only changes the settings."""
        if command not in self.commands:
            raise Abstained(f"{command} is not described")
        name, form = self.commands[command]
        this = {**self.fixed[command.partition(".")[0]], **this}
        for field, most in self.maximum[command].items():
            if this[field] > most:
                raise Refuted(f"{field}={this[field]} is more than the {most} the command allows")
        value = lambda node: self.value(node, this)  # noqa: E731
        fails = lambda row: next((test for test, outcome in row["when"] if bool(value(test)) != outcome), None)  # noqa: E731
        for case in form["cases"]:
            if (missed := fails(case)) is None:
                break
        else:
            for rule in form["forbidden"]:
                if fails(rule) is None:
                    raise Refuted(f"{rule['why']}: {self.say([test for test, _ in rule['when']], this)}")
        undescribed = missed and f"{command} is not described for {self.say(missed, this)}"
        if is_setting(form):
            self.last[(name, *([this[form["bank"]]] if form["bank"] else []))] = undescribed or this
            return "config", [], None
        if undescribed:
            raise Abstained(undescribed)
        sources = [self.place(s, value) if isinstance(s, dict) else value(s) for s in case["reads"]]
        (into,) = (self.place(tile, value) for tile in case["writes"])
        if case["op"] == "pool":
            sources[3:] = [Windows(sources[0], into, *sources[3:])]
        return case["op"], sources, into

    def say(self, test, this):
        """The fields that a test looks at, with their values."""
        return ", ".join(f"{node[-1]}={self.value(node, this)}" for node in references(test))

    def place(self, tile, value):
        place = Place(self, tile, value)
        if tile["through"]:
            place.through = Place(self, {**dict.fromkeys(tile), "memory": tile["through"], "at": 0}, value)
        return place

    def touch(self, command, this):
        """Where a command reads and writes, without running it."""
        try:
            op, sources, into = self.operands(command, this)
        except (Refuted, Abstained) as error:
            return Touch(problem=error)
        return Touch(op, tuple(p for p in sources if isinstance(p, Place) and not p.null), into)

    def store(self, into, format, rows, columns, values, loads=False):
        if into.accumulate:
            if into.store and len({into.cell(r, c) for r, c in values}) < len(values):
                raise Abstained(f"adds several rows of one command to the same row of {into.name}")
            waiting, self.landing = self.landing, {} if loads else self.landing  # another load does not wait for the row
            old = self.reader(into, format, rows, columns)
            values = {(r, c): self.plus(old(r, c), v, into.format) for (r, c), v in values.items()}
            self.landing = waiting
        self.write(into, format, rows, columns, values, loads)

    def check_transfer(self, command, fields):
        """Check one issue against the limits of the data mover, without evaluating anything: ("load" or "store", bytes in
        a row), or None for a command that leaves host memory alone."""
        _, sources, into = self.operands(command, fields)
        places = [p for p in (*sources, into) if isinstance(p, Place)]
        host = next((p for p in places if not p.store and not p.null), None)
        if host is None:
            return None
        if any(0 in (p.rows, p.columns) for p in places):
            raise Refuted("moves no rows or columns")
        rows, columns = self.extent(sources, into)
        rows, columns = min(rows, host.rows or rows), min(columns, host.columns or columns)
        direction, other = ("store", places[0]) if host is into else ("load", into)
        size, _ = self.host_row(direction, host, other.format, rows, columns)
        return direction, size * columns

    def move(self, op, sources, into):
        (source,) = sources
        rows, columns = into.rows or source.rows, into.columns or source.columns
        have = (source.rows or rows, source.columns or columns)
        read = self.reader(source, into.format, min(rows, have[0]), min(columns, have[1]))
        self.store(into, source.format, rows, columns,
                   {(r, c): read(r, c) if r < have[0] and c < have[1] else self.zero
                    for r, c in product(range(rows), self.across(columns, source, into))},
                   loads=self.loads(sources))

    def matmul(self, op, sources, into):
        lhs, rhs = sources
        rows, columns, depth = min(n for n in (lhs.rows, into.rows) if n is not None), into.columns, lhs.columns
        if 0 in (rows, columns, depth):
            raise Abstained("a product without rows or columns")
        sums = self.products(lhs, rhs, rows, columns, depth)
        if not into.accumulate:  # hardware may pad a result window taller than its left operand
            sums |= {at: self.padding() for at in product(range(rows, into.rows), self.across(columns, into))}
        self.store(into, None, into.rows, columns, sums)

    def products(self, lhs, rhs, rows, columns, depth):
        a, b = self.reader(lhs, None, rows, depth), self.reader(rhs, None, depth, columns)
        left = [[a(i, k) for k in range(depth)] for i in range(rows)]
        right = [[b(k, j) for k in range(depth)] for j in range(columns)]
        return {(i, j): self.dot(zip(left[i], right[j])) for i, j in product(range(rows), range(columns))}

    def elementwise(self, op, sources, into):
        rows, columns = self.extent(sources, into)
        read = [self.reader(s, into.format, rows, columns) if isinstance(s, Place) else (lambda r, c, n=s: ("constant", n)) for s in sources]
        self.store(into, None, rows, columns, {(r, c): ("apply", op, *(self.key(s(r, c)) for s in read))
                                              for r, c in product(range(rows), self.across(columns, into, *sources))}, loads=self.loads(sources))

    def loads(self, sources):
        """Whether these come from the host, and later loads do not wait for them."""
        return "load" in self.unordered and any(isinstance(p, Place) and not p.store for p in sources)

    def rescale(self, op, sources, into):
        rows, factor, relu = sources
        height, width = self.extent(sources, into)
        read = self.reader(rows, into.format, height, width)
        self.store(into, None, height, width, {
            (r, c): self.rescaled(read(r, c), factor, bool(relu), self.bits[into.format])
            for r, c in product(range(height), self.across(width, into, rows))}, loads=self.loads(sources))

    def pool(self, op, sources, into):
        rows, factor, relu, windows = sources
        read = self.reader(rows, into.format, rows.rows, rows.columns)
        self.store(into, None, into.rows, rows.columns, {
            (r, c): self.highest([self.rescaled(read(pixel, c), factor, bool(relu), self.bits[into.format]) for pixel in window])
            for r, window in windows for c in self.across(rows.columns, into, rows)})

    def rescaled(self, value, factor, relu, bits):
        return ("apply", "rescale", *map(self.key, (value, *(("constant", n) for n in (factor, relu, bits)))))

    def highest(self, values):
        return ("apply", "maximum", *dict.fromkeys(map(self.key, values)))

    def extent(self, sources, into):
        """The rows and columns that a command writes, element by element."""
        places = [into, *(s for s in sources if isinstance(s, Place))]
        size = lambda axis, default: next((n for p in places if (n := getattr(p, axis)) is not None), default)  # noqa: E731
        return size("rows", None), size("columns", None) or into.width

    def undescribed(self, command, sources, into):
        """The operands are known but not the operation: only results that depend on it are undecided."""
        rows, columns = self.extent(sources, into)
        self.write(into, None, rows, columns, {at: self.outcome(command) for at in product(range(rows), self.across(columns, into, *sources))})

    def outcome(self, command):
        """What a command computes that the spec does not describe."""
        return UNDESCRIBED

    def reader(self, place, format, rows, columns):
        if place.null:
            return lambda r, c: self.zero
        if not place.store:
            size, stride = self.host_row("load", place, format, rows, columns)
            if place.aligned and (place.at % size or stride % size):
                raise Abstained(f"the spec does not describe this load for numbers that start between multiples of {size} bytes")
            return lambda r, c: self.read_row(place.at + r * stride + c * size, size, min(columns - c, place.step))
        name, parts, memory = place.name, place.parts, self.memory

        def read(r, c):
            row, lane = place.cell(r, c)
            self.landing.pop((name, row), None)
            if parts == 1:
                return memory[name, row, lane] if (name, row, lane) in memory else self.missing(name, row, lane)
            found = [memory.get((name, row, lane * parts + p)) for p in range(parts)]
            if found[0] and found[0][0] == "part" and all(f == ("part", p, found[0][2]) for p, f in enumerate(found)):
                return found[0][2]
            return self.missing(name, row, lane * parts) if None in found else self.padding()
        return read

    def land(self, name, row, lane, value):
        """A load reaches a row. An earlier load that nothing has waited for may still overwrite it, unless both only add."""
        if self.landing.setdefault((name, row), {}).setdefault(lane, value) != value:
            raise Refuted(f"loads {name} row {row} while an earlier load into it may still be running, "
                          "so either value can remain; wait, or use the row, in between")

    def write(self, place, format, rows, columns, values, loads=False):
        if not place.store:
            size, stride = self.host_row("store", place, format, rows, columns)
            for (r, c), value in values.items():
                self.write_row(place.at + r * stride + c * size, size, min(columns - c, place.step), value)
            return
        for (r, c), value in values.items():
            row, lane = place.cell(r, c)
            if loads:
                self.land(place.name, row, lane, "added" if place.accumulate else value)
            else:
                self.landing.pop((place.name, row), None)
            for p in range(place.parts):
                self.memory[place.name, row, lane * place.parts + p] = value if place.parts == 1 else ("part", p, value)

    def host_row(self, direction, place, format, rows, columns):
        """Element size and row stride in bytes, after checking the data mover's limits."""
        size, ((name, mover),) = self.bits[place.format or format] // 8, self.movers.items()
        limit = mover[direction]
        if size * columns > limit["max_row_bytes"]:
            raise Refuted(f"moves {size * columns} bytes in one row; {name} allows {limit['max_row_bytes']}")
        for what, value, unit in (("address", place.at, limit["address_multiple"]), ("size", size * columns, limit["size_multiple"])):
            if value % unit:
                raise Refuted(f"host {what} {value} is not a multiple of {unit} bytes")
        return size, place.stride or 0

    def read_row(self, address, size, count):
        """The value that ``count`` numbers in host memory make."""
        return self.read_host(address, size)

    def write_row(self, address, size, count, value):
        for p in range(size):
            self.write_host(address + p, value if size == 1 else ("part", p, value))

    def read_host(self, address, size):
        if self.output is None:  # only the limits and the order of loads are checked
            return "host", address, size
        for x in self.inputs:
            index, byte = divmod(address - x["address"], x["bytes"])
            if 0 <= index < prod(x["shape"]):
                element = (x["name"], *divmod(index, x["shape"][1]))
                if size == x["bytes"] and not byte:
                    return element
                return ("part", byte, element) if size == 1 else UNKNOWN
        raise Abstained("reads a host temporary (packed or copied operand)")

    def write_host(self, address, value):
        if self.output is None:
            return
        index, byte = divmod(address - self.output["address"], self.output["bytes"])
        if not 0 <= index < prod(self.output["shape"]):
            raise Abstained("result staged through a host temporary")
        self.result[(*divmod(index, self.output["shape"][1]), byte)] = value

    def host_store(self, address, size):
        """Host code writes something this checker cannot see; only output bytes matter to it."""
        if self.output is not None:
            start, length = self.output["address"], prod(self.output["shape"]) * self.output["bytes"]
            for at in range(max(address, start), min(address + size, start + length)):
                self.write_host(at, HOST)


def check_limits(design, stream):
    """Every command stays inside the declared memories and data-mover limits, and no two loads race."""
    machine = Machine(design)
    for at, command, fields in stream:
        machine.issue(at, command, fields)


def check(design, stream, inputs, output, required):
    """Every output element must hold exactly `required(i, j)`, a sum of products of input elements."""
    machine = Machine(design, inputs, output)
    for at, command, fields in stream:
        machine.issue(at, command, fields)
    undecided = None  # a wrong element refutes the program even when another one cannot be decided
    for i, j in product(*map(range, output["shape"])):
        want = required(i, j)
        for byte in range(output["bytes"]):
            got = machine.result.get((i, j, byte))
            if got is None:
                raise Refuted(f"output[{i},{j}] byte {byte} is never written")
            if got == HOST:
                undecided = undecided or f"host code writes output[{i},{j}]"
                continue
            if output["bytes"] > 1:
                got = got[2] if not isinstance(got, Counter) and got[:2] == ("part", byte) else UNKNOWN
            if term(got) != want:
                if "'undescribed'" in repr(got) or "'apply'" in repr(got) and "'apply'" not in repr(want):
                    undecided = undecided or f"output[{i},{j}] is no plain sum of products, or the spec does not describe all of it"
                    continue
                missing, extra = list(want - term(got)), list(term(got) - want)
                raise Refuted(f"output[{i},{j}]: {len(missing)} products missing, first {missing[:1]}; unexpected {extra[:1]}")
    if undecided:
        raise Abstained(undecided)
    return {"terms": machine.terms}


def check_matmul(design, stream, lhs, rhs, output):
    """output[i,j] = sum over k of lhs[i,k] * rhs[k,j], each product exactly once."""
    def required(i, j):
        weight = (lambda k: (j, k)) if rhs.get("transposed") else (lambda k: (k, j))
        return Counter(tuple(sorted(((lhs["name"], i, k), (rhs["name"], *weight(k))), key=repr)) for k in range(lhs["shape"][1]))
    return check(design, stream, (lhs, rhs), output, required)
