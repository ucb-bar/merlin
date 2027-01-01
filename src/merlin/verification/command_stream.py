"""Does a command stream compute the required result within the target's transfer limits?

The engine runs the stream on names instead of numbers, using only the operations and operands
declared in the design's ISA. It never names a target. A verdict is a returned report, `Refuted` or `Abstained`.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import gcd, prod

from merlin.contracts.hardware.bank_ports import RowWriters
from merlin.contracts.isa.effect_expression import forward_rows
from merlin.contracts.isa.fields import payload_domain
from merlin.contracts.isa.live_settings import LiveSettings
from merlin.contracts.isa.operands import (
    commands,
    is_setting,
    pool_inputs,
    references,
    results,
)
from merlin.contracts.isa.plane_transfer import PlaneTransfer
from merlin.contracts.isa.stream import read_conflict, stream_rules
from merlin.contracts.model import Design
from merlin.contracts.views import Record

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
        self.bands = None
        self.at, self.rows, self.columns = value(tile["at"]), value(tile["rows"]), value(tile["columns"])
        self.setting = tile["at"][1] if isinstance(tile["at"], list) and tile["at"][0] == "last" else None  # that names its rows
        self.stride, self.block, self.format = value(tile["stride"]), value(tile["block_stride"]), tile["format"]
        self.transposed, self.null = bool(value(tile["transposed"])), tile["null_is_zero"] and self.at == 0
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
        if self.bands:
            row = self.bands.offset(row)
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
        if self.bands:
            return self.first + self.bands.offset(rows - 1) + 1
        return self.first + (rows - 1) * (1 if self.stride is None else self.stride) + (columns - 1) // self.width * self.block + 1


class Windows:
    """The windows of a pooling store: for each row it writes, the image rows it takes the maximum over."""

    def __init__(self, image, into, size, stride, rows, columns, out_rows, out_columns, line, bank, *padding):
        self.size, self.stride, self.line = size, stride, line
        self.columns, self.out_rows, self.out_columns = columns, out_rows, out_columns
        self.rows = rows
        self.top, self.left = padding or (0, 0)
        if min(size, stride, rows, columns, out_rows, out_columns, image.columns) < 1:
            raise Refuted("pools nothing")
        for extent, count, before in ((rows, out_rows, self.top), (columns, out_columns, self.left)):
            last = (count - 1) * stride - before
            if not padding and last + size > extent:
                raise Refuted("pools windows that reach outside their image")
            if not 0 <= before < size or last >= extent:
                raise Abstained("pooling window has no image samples")
        if out_rows > 1 and line < out_columns:
            raise Refuted("pools two output pixels into one row")
        if image.first % bank + rows * columns > bank:
            raise Refuted(f"pools {rows * columns} rows from row {image.first} on, past the {bank} it waits for")
        image.rows, into.rows = rows * columns, (out_rows - 1) * line + out_columns

    def materialized(self):
        """Signed max-pool schedules must supply the minimum value explicitly at the border."""
        for r, window in self:
            if None in window:
                raise Refuted("zero padding differs from the requested minimum-value pool padding")
            yield r, window

    def __iter__(self):
        for y, x in product(range(self.out_rows), range(self.out_columns)):
            top, left = y * self.stride - self.top, x * self.stride - self.left
            # None denotes a literal zero, never a negative index or a memory read.
            yield y * self.line + x, [
                r * self.columns + c if 0 <= r < self.rows and 0 <= c < self.columns else None
                for r in range(top, top + self.size) for c in range(left, left + self.size)
            ]


@dataclass(frozen=True)
class Touch:
    """What one command reads and writes, or the reason that is not known."""

    op: str | None = None
    reads: tuple = ()
    write: Place | None = None
    problem: Exception | None = None

    parts: tuple = ()

    @property
    def writes(self):
        if self.parts:
            return tuple(part.write for part in self.parts)
        return (self.write,) if self.write is not None else ()

    def extent(self, place):
        """Rows and columns of an operand; one that names none is as large as the other."""
        for part in self.parts:
            if part.write is place or any(p is place for p in part.reads):
                return part.extent(place)
        places = (place, *self.reads, self.write)
        rows = next((p.rows for p in places if p and p.rows is not None), None)
        columns = next((p.columns for p in places if p and p.columns is not None), None)
        if rows is None or columns is None and (not self.write or not self.write.store):
            raise Abstained("operand has no resolvable row or column extent")
        # Whole-row arithmetic uses the same default as Machine.extent.
        return rows, self.write.width if columns is None else columns

    def rows(self, *places: Place | None) -> list[tuple[str, range]]:
        """The rows of on-chip memory that these operands cover, by memory."""
        touched = []
        for p in places:
            if p and p.store and not p.store["registers"]:
                if p.bands:
                    touched.extend((p.name, range(lo, hi)) for lo, hi in p.bands.intervals(p.first))
                else:
                    touched.append((p.name, range(p.first, p.end(*self.extent(p)))))
        return touched

    def meets(self, other, places):
        """Whether the other one uses some row of these operands."""
        return any(a == b and max(r.start, s.start) < min(r.stop, s.stop)
                   for a, r in self.rows(*places) for b, s in other.rows(*other.reads, *other.writes))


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

    def __init__(self, design: Design, inputs: Sequence[Record] = (), output: Record | None = None) -> None:
        self.stream = stream_rules(design.isa)
        self.live = LiveSettings.from_isa(design.isa)
        writers = design.software["programming"].get("row_writers")
        self.writers = RowWriters.read(writers) if writers is not None else None
        self.pending_writes: dict[tuple[tuple[range, ...], range], int] = {}
        self.planes, self.flags = {}, set()
        self.unavailable = {k: f["unavailable_drivers"] for k, _, _, f in commands(design.isa)
                            if "unavailable_drivers" in f}
        self.control_events = []
        self.issue_effects = {k: f["issue_effect"] for k, _, _, f in commands(design.isa) if "issue_effect" in f}
        self.acquisitions = {r["acquire"]["setting"]: r for r in self.issue_effects.values() if r.get("acquire")}
        self.pending_planes, self.loaded_planes, self.active_planes = {}, set(), set()
        self.commands = {k: (name, form) for k, name, _, form in commands(design.isa) if "cases" in form}
        self.fixed = {row["id"]: row.get("fixed", {}) for row in design.isa["instructions"]}
        if self.writers:
            self.bank_rows = self.writers.bank_rows(design.software["memories"], set(self.fixed))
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
            command = (rest[0], this[rest[1]]) if len(rest) == 3 and isinstance(rest[1], str) else tuple(rest[:-1])
            if command not in self.last:
                bank = f" {command[1]}" if len(command) > 1 else ""
                raise Unset(f"uses {rest[-1]}, which no {self.setters.get(command[0], command[0])}{bank} has set yet")
            if isinstance(self.last[command], str):
                raise Abstained(self.last[command])
            if rest[-1] not in self.last[command]:
                raise Unset(f"{command} has not set {rest[-1]} yet")
            return self.last[command][rest[-1]]
        if op == "all":
            return all(self.value(field, this) == value for field, value in rest)
        if op == "forward_rows":
            return forward_rows(*(self.value(n, this) for n in rest))
        a, *b = (self.value(n, this) for n in rest)
        return {"*": lambda: a * b[0], "//": lambda: a // b[0],
                "+": lambda: a + b[0], "<<": lambda: a << b[0], "low": lambda: a & (1 << b[0]) - 1,
                "==": lambda: a == b[0], "<=": lambda: a <= b[0]}[op]()

    def setting(self, bound):
        """The value in force of a field that a binding of the spec names: [instruction, form, register, field, ...]."""
        return self.value(["last", self.commands[f"{bound[0]}.{bound[1]}"][0], bound[3]], {})

    def issue(self, at, command, this):
        if command is None:  # the host waits for everything issued so far
            self.live.fence()
            self.landing.clear()
            self.pending_writes.clear()
            return
        if self.driver in self.unavailable.get(command, ()):
            raise Refuted(f"{command} unavailable on selected driver")
        if self.live.enabled and command != HOST_STORE:
            name, _, form = command.partition(".")
            try:
                self.live.observe(name, form or None, this)
            except ValueError as error:
                raise Refuted(str(error)) from error
        if self.stream and (conflict := read_conflict(self.stream.get(command.partition(".")[0], {}), this)):
            raise Refuted(f"{command}: {conflict}")
        if command in self.issue_effects:
            rule = self.issue_effects[command]
            if rule["kind"] == "counter_access":
                from merlin.contracts.isa.control import counter_access

                self.control_events.append((at, command, counter_access(rule, this, driver=self.driver)))
            if rule["kind"] == "queue_vacancy":
                self.control_events.append((at, command, {"free_slots_of": rule["queue"]}))
            if rule["kind"] == "translation_flush":
                retry = "skip" if this[rule["skip"]] else "retry"
                self.control_events.append((at, command, {"invalidate": "translations", "fault": retry}))
            if rule["kind"] == "clear_flag":
                self.flags.discard(rule["flag"])
            if rule["kind"] == "load_plane":
                self.load_plane(rule, this)
            if rule["kind"] == "load_setting":
                from merlin.contracts.isa.setting_effects import address

                start = address(rule, this)
                store = self.stores[rule["memory"]]
                if self.bits[store["format"]] != 8:
                    raise Abstained("setting load requires byte-addressable lanes")
                if start + rule["bytes"] > store["rows"] * store["lanes"]:
                    raise Refuted("setting load outside local storage")
                number = 0
                for index in range(rule["bytes"]):
                    row, lane = divmod(start + index, store["lanes"])
                    cell = self.memory.get((rule["memory"], row, lane))
                    byte = self.number(cell) if cell is not None else None
                    if byte is None:
                        raise Abstained("setting load needs known local bytes")
                    number |= (byte & 255) << (8 * index)
                self.last[rule["setting"], this[rule["selector"]]] = {rule["field"]: number}
            return
        if command == HOST_STORE:
            self.host_store(this["address"], this["size"])
            return
        try:
            effects = self.effects(command, this)
            touch = self._touch(effects)
            self.check_writers(at, command, touch)
            self.follow(command.partition(".")[0], touch)
            pending = [] if len(effects) > 1 else None
            self._pending = pending
            try:
                for op, sources, into in effects:
                    self._apply(command, op, sources, into)
            finally:
                self._pending = None
            if pending is not None:
                # Snapshot every input before writing. Reject physical aliasing, including wrapped rows.
                occupied = set()
                for dest, fmt, rows, cols, values, _ in pending:
                    if not dest.store:
                        size, stride = self.host_row("store", dest, fmt, rows, cols)
                        if rows > 1 and stride < size * cols:
                            raise Refuted("simultaneous host rows overlap")
                        continue
                    for r, c in values:
                        row, lane = dest.cell(r, c)
                        for part in range(dest.parts):
                            cell = dest.name, row, lane * dest.parts + part
                            if cell in occupied:
                                raise Refuted("simultaneous outputs overlap")
                            occupied.add(cell)
                for write in pending:
                    self.store(*write)
        except Refuted as error:  # inside a pair the spec does not say which use of a row comes first
            raise (Abstained if self.between else type(error))(f"command {at} {command}: {error}") from None

    def number(self, value):
        """Only literals are concrete without the input image supplied by a probe."""
        return value[1] if isinstance(value, tuple) and value[0] == "constant" else None

    def begin_plane(self, token, command, fields):
        """Replay a gated transfer once its destination bank is claimed. A prefetch may precede it."""
        rule = self.issue_effects[command]
        if not rule.get("acquire") or not fields[rule["gated"]]:
            raise Refuted("expected a gated plane transfer")
        if token in self.pending_planes:
            raise Refuted("duplicate pending transfer")
        transfer = self._plane_transfer(rule, fields)
        slot = transfer.plane, transfer.bank
        if slot in self.active_planes or slot in self.loaded_planes:
            raise Abstained("bank reuse needs release evidence")
        data = self._plane_bytes(transfer)
        self.loaded_planes.add(slot)
        self.pending_planes[token] = slot, data

    def complete_plane(self, token):
        if token not in self.pending_planes:
            raise Refuted("unknown transfer completion")
        (name, _), data = self.pending_planes.pop(token)
        self.planes.setdefault(name, {}).update(data)

    def release_plane(self, name: str, bank: int) -> None:
        """Replay an observed bank release. An idle register or an issued config is insufficient."""
        if type(bank) is not int or (name, bank) not in self.active_planes:
            raise Refuted("release requires the active plane bank")
        self.active_planes.remove((name, bank))

    def acquire_planes(self, rule, fields):
        """Commit a selection. Prior readers may still own banks until their release is observed."""
        acquire = rule["acquire"]
        managed = fields[acquire["enabled"]]
        if not managed and not fields[acquire["wait"]]:
            return
        if any(fields[k] for k in acquire["unsupported"]):
            raise Abstained("additional controller dependencies")
        selected = {}
        pending = {slot for slot, _ in self.pending_planes.values()}
        for plane, key, bypass in zip(rule["planes"], acquire["selectors"], acquire["resident"], strict=True):
            bank = fields[key]
            if not 0 <= bank < rule["banks"]:
                raise Refuted("invalid plane bank")
            slot = plane, bank
            if slot in pending:
                raise Abstained("waiting for transfer completion")
            if managed:
                if not (bypass and fields[bypass]) and slot not in self.loaded_planes:
                    raise Abstained("waiting for gated load")
                selected[plane] = bank
        # A resident input skips the load but still owns the selected bank.
        self.loaded_planes.difference_update(selected.items())
        self.active_planes.update(selected.items())

    def load_plane(self, rule, fields):
        """Gather strided host rows into a contiguous slice of a persistent byte plane."""
        if fields[rule["gated"]]:
            raise Abstained("gated loads need a controller completion")
        transfer = self._plane_transfer(rule, fields)
        name = transfer.plane
        if any(plane == name for plane, _ in self.active_planes | self.loaded_planes):
            raise Abstained("mixed managed and unmanaged writes need a release")
        self.planes.setdefault(name, {}).update(self._plane_bytes(transfer))

    @staticmethod
    def _plane_transfer(rule, fields):
        try:
            return PlaneTransfer.resolve(rule, fields)
        except ValueError as error:
            raise Refuted(str(error)) from error

    def _plane_bytes(self, transfer):
        return {start + col: self.read_host(base + col, 1)
                for base, start, width in transfer.spans() for col in range(width)}

    def _apply(self, command, op, sources, into):
        moved = [p for p in (*sources, into) if isinstance(p, Place) and (p.through or op not in ("matmul", None))]
        if any(0 in (p.rows, p.columns) for p in moved):
            raise Refuted("moves no rows or columns")
        for i, place in enumerate(sources):
            if isinstance(place, Place) and place.through:
                self.move("move", [place], place.through)
                sources[i] = place.through
        if op in ("block_codes", "block_scales"):
            raise Abstained("block quantization requires a numerical input tile")
        if op != "config":
            run = {"move": self.move, "matmul": self.matmul, "rescale": self.rescale,
                   "pool": self.pool, None: self.undescribed}
            run.get(op, self.elementwise)(op or command, sources, into)

    _pending = None
    driver = None

    def _output(self, into, fmt, rows, columns, values, loads=False):
        if self._pending is None:
            self.store(into, fmt, rows, columns, values, loads)
        else:
            self._pending.append((into, fmt, rows, columns, values, loads))

    def follow(self, name, touch):
        """A command that another completes comes right before that one, except for moves of rows it does not name."""
        for first, then in self.then.items():
            if (self.previous == first) != (name in then):
                if self.previous == first and touch.op == "move":
                    return self.between.append(touch)
                raise Refuted(f"{first} and the {' or '.join(then)} that completes it are not issued one after the other")
        named = [p for p in (*touch.reads, *touch.writes) if p and self.setters.get(p.setting, "").partition(".")[0] == self.previous]
        if any(touch.meets(move, named) for move in self.between):
            raise Abstained(f"a move between {self.previous} and {name} uses rows {self.previous} names, "
                            "and the spec does not say which is first")
        self.previous, self.between = name, []

    def operands(self, command, this):
        """(operation, sources, destination) of a command issued now. A `config` only changes the settings."""
        effects = self.effects(command, this)
        if len(effects) != 1:
            raise Abstained(f"{command} has multiple outputs, use effects()")
        return effects[0]

    def effects(self, command, this):
        """Resolve the active case once, preserving the inputs of each simultaneous output."""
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
            if name in self.acquisitions:
                if undescribed:
                    raise Abstained(undescribed)
                self.acquire_planes(self.acquisitions[name], this)
            if flag := form.get("enables"):
                if undescribed:
                    raise Abstained(undescribed)
                self.flags.add(flag)
            bank = (name, *([this[form["bank"]]] if form["bank"] else []))
            if not undescribed and "updates" in case:
                previous = self.last.get(bank, {})
                if isinstance(previous, str):
                    raise Abstained(previous)
                this = {**previous, **{field: this[field] for field in case["updates"]}}
            self.last[bank] = undescribed or this
            return [("config", [], None)]
        if undescribed:
            raise Abstained(undescribed)
        self.active_case = case
        if block := case.get("block"):
            m, n = value(block["rows"]), value(block["columns"])
            groups = m * n // block["elements"]
            if (m <= 0 or n <= 0 or n % block.get("column_step", block["elements"]) or m % block["row_step"]
                    or groups % block["multiple"] or groups > block["limit"]):
                raise Refuted("illegal block geometry")
            at = case["writes"][1]["at"]
            if not isinstance(at, list) or at[0] != "this":
                raise Abstained("unknown block scale address field")
            base, addresses = value(at), payload_domain(form, at[1])
            if base not in addresses or base + groups > addresses.stop:
                raise Refuted("block scales exceed the output address range or alignment")
            self.block_shape = m, n
            self.codebook = None
            if block.get("mode_flag") in self.flags and not block.get("codebook"):
                raise Abstained("disable codebook selection before plain quantization")
            if table := block.get("codebook"):
                self.codebook = {k: value(expr) for k, expr in table.items()}
                if (self.codebook["count"] << self.codebook["log_rows"]) < m:
                    raise Refuted("insufficient codebooks")
        effects = []
        for op, reads, dest in results(case, self.driver):
            sources = [self.place(s, value) if isinstance(s, dict) else value(s) for s in reads]
            into = self.place(dest, value)
            if op == "pool":
                inputs, padding = pool_inputs(sources)
                image = sources[0]
                sources[3:] = [Windows(image, into, *inputs[3:], *padding)]
                if into.rows > 1 and into.stride < image.columns * (self.bits[into.format] // 8):
                    raise Refuted("overlapping pooled pixels in host memory")
            effects.append((op, sources, into))
        if block:
            from merlin.contracts.isa.blocks import BlockWalk

            _, (source,), codes = effects[0]
            if source.name == codes.name:
                try:
                    walk = BlockWalk(m, n, block["elements"], source.width, codes.width, block["packing"], block["tile"])
                except ValueError as error:
                    raise Abstained(str(error)) from error
                codes.bands = walk.codes
                if (source.first < 0 or source.first + source.rows > source.store["rows"]
                        or codes.first < 0 or codes.first + codes.bands.capacity > codes.store["rows"]):
                    raise Abstained("block conversion exceeds local storage")
                if conflict := walk.conflict(source.first, codes.first):
                    row, x, y = conflict
                    raise Abstained(f"output row {row} may overwrite unread block ({x}, {y})")
        return effects

    def say(self, test, this):
        """The fields that a test looks at, with their values."""
        return ", ".join(f"{node[-1]}={self.value(node, this)}" for node in references(test))

    def place(self, tile, value):
        place = Place(self, tile, value)
        if tile["through"]:
            place.through = Place(self, {**dict.fromkeys(tile), "memory": tile["through"], "at": 0}, value)
        return place

    def check_writers(self, at: int, command: str, touch: Touch) -> None:
        """Track possible concurrent writes until a host wait proves completion."""
        writers = self.writers
        if not writers or command.partition(".")[0] != writers.command:
            return
        if not touch.reads or len(touch.writes) != 1:
            raise Abstained(f"{command}: unknown queue access pattern")
        dest, = touch.writes
        for place in (*touch.reads, dest):
            if (place.name != writers.memory or place.bands or place.transposed or place.stride not in (None, 1)
                    or not place.rows or place.columns not in (None, place.width)):
                raise Abstained(f"{command}: write queues require contiguous rows")
        reads = tuple(range(p.first, p.first + p.rows) for p in touch.reads)
        write = range(dest.first, dest.first + dest.rows)
        for (sources, target), issued in self.pending_writes.items():
            # A dependency or interlock on any read port serializes the two commands.
            if all(writers.contend(self.bank_rows, (a, target), (b, write)) for a in sources for b in reads):
                raise Abstained(f"{command}: commands {issued} and {at} may overflow a write queue on the same bank")
        self.pending_writes[reads, write] = at

    def touch(self, command: str, this: dict[str, int], *, at: int | None = None) -> Touch:
        """Where a command reads and writes, without running it."""
        try:
            touch = self._touch(self.effects(command, this), skip_null=True)
            if at is not None:
                self.check_writers(at, command, touch)
            return touch
        except (Refuted, Abstained) as error:
            return Touch(problem=error)

    @staticmethod
    def _touch(effects, skip_null=False):
        reads = tuple(p for _, sources, _ in effects for p in sources
                      if isinstance(p, Place) and not (skip_null and p.null))
        if len(effects) == 1:
            op, _, dest = effects[0]
            return Touch(op, reads, dest)
        parts = tuple(Machine._touch([effect], skip_null) for effect in effects)
        return Touch("parallel", reads, parts[0].write, parts=parts)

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
        effects = self.effects(command, fields)
        if len(effects) > 1:
            if any(isinstance(p, Place) and not p.store for _, sources, _ in effects for p in sources):
                raise Abstained("multiple transfer destinations")
            host = next((dest for _, _, dest in effects if not dest.store), None)
            if host:
                size, _ = self.host_row("store", host, None, host.rows, host.columns)
                return "store", size * host.columns
            return None
        _, sources, into = effects[0]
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
        self._output(into, source.format, rows, columns,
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
        self._output(into, None, into.rows, columns, sums)

    def products(self, lhs, rhs, rows, columns, depth):
        a, b = self.reader(lhs, None, rows, depth), self.reader(rhs, None, depth, columns)
        left = [[a(i, k) for k in range(depth)] for i in range(rows)]
        right = [[b(k, j) for k in range(depth)] for j in range(columns)]
        return {(i, j): self.dot(zip(left[i], right[j])) for i, j in product(range(rows), range(columns))}

    def elementwise(self, op, sources, into):
        rows, columns = self.extent(sources, into)
        read = [self.reader(s, into.format, rows, columns) if isinstance(s, Place) else (lambda r, c, n=s: ("constant", n)) for s in sources]
        self._output(into, None, rows, columns, {(r, c): ("apply", op, *(self.key(s(r, c)) for s in read))
                                              for r, c in product(range(rows), self.across(columns, into, *sources))}, loads=self.loads(sources))

    def loads(self, sources):
        """Whether these come from the host, and later loads do not wait for them."""
        return "load" in self.unordered and any(isinstance(p, Place) and not p.store for p in sources)

    def rescale(self, op, sources, into):
        rows, factor, relu = sources
        height, width = self.extent(sources, into)
        read = self.reader(rows, into.format, height, width)
        self._output(into, None, height, width, {
            (r, c): self.rescaled(read(r, c), factor, bool(relu), self.bits[into.format])
            for r, c in product(range(height), self.across(width, into, rows))}, loads=self.loads(sources))

    def pool(self, op, sources, into):
        rows, factor, relu, windows = sources
        read = self.reader(rows, into.format, rows.rows, rows.columns)

        def sample(pixel, c):
            if pixel is None:
                return self.zero
            return self.rescaled(read(pixel, c), factor, bool(relu), self.bits[into.format])

        self._output(into, None, into.rows, rows.columns, {
            (r, c): self.highest([sample(pixel, c) for pixel in window])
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
            return self.missing(name, row, lane * parts) if None in found else self.join(found)
        return read

    def join(self, parts):
        """Unknown byte provenance cannot establish symbolic equality."""
        return self.padding()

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


class Order(Machine):
    """Values here only tell two loads apart, so a computed one is a new name: its terms would grow with each addition.
    A command that loads nothing waits by whole rows, and one lane stands for each."""

    def name(self, *_):
        self.terms += 1
        return "computed", self.terms

    missing = plus = name

    def _apply(self, command, op, sources, into):
        self.lanes = self.loads(sources)
        super()._apply(command, op, sources, into)

    def across(self, columns, *places):
        local = [p for p in places if isinstance(p, Place) and p.store]
        whole = not self.lanes and not any(p.transposed for p in local)
        return range(0, columns, gcd(*(p.width for p in local)) or 1) if whole else range(columns)

    def products(self, lhs, rhs, rows, columns, depth):
        for place, height, width in (lhs, rows, depth), (rhs, depth, columns):
            read = self.reader(place, None, height, width)
            for r, c in product(range(height), self.across(width, place)):
                read(r, c)
        return {at: self.name() for at in product(range(rows), range(columns))}


def check_limits(design, stream):
    """Every command stays inside the declared memories and data-mover limits, and no two loads race."""
    machine = Order(design)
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
