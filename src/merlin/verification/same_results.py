"""Do two command streams leave the same results in host memory?

This judges any change to a program, whoever made it and at whatever level: a pass is right for a program when
the commands issued with it compute what the commands issued without it did. Nothing here knows what the program is
meant to compute, or what the pass is for. Both streams run on names instead of numbers
(:mod:`merlin.verification.command_stream`), using only the operations and operands of the design's spec.

A sum of products is compared as a polynomial over the inputs, so reordered or split work counts as equal. Any other
operation, such as a rounded readout, is a function of what it reads and of nothing else: two of its results are equal
when it read the same. The outcome is one of

    a report         every output element is provably equal
    ``Refuted``      an element differs, and both streams used the same unknown functions
    ``Abstained``    anything else, with the reason: host code computed it, or it is computed in another way

Host code between device routines is not described by a spec. When it is the same code in both programs, it computes
the same as long as it reads the same: what it reads of the device's results is compared, and what it writes is named by
everything read so far. Scalar code inside a routine is not explained either: what it writes is unknown, and when it reads
data, the commands may depend on that data, so nothing is concluded from one run.

Equal outputs are not enough. They must be written when the program ends, the inputs must still be there, and no load and
store may race for a host byte where the design leaves them unordered.
"""

from collections import Counter
from dataclasses import dataclass
from math import prod

from merlin.verification.command_stream import HOST, UNDESCRIBED, UNKNOWN, Abstained, Machine, Refuted

SIZES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8}


HOST_CODE = "host code"
LEFTOVER = "leftover"


@dataclass(frozen=True)
class HostAccess:
    """A load or store by host code, or by scalar code inside a device routine, which no spec explains."""

    kind: str
    in_routine: bool


class Values:
    """Numbers for the sums both runs meet, so equal sums get equal names and nested ones stay small."""

    def __init__(self):
        self.numbers, self.parts = {}, []

    def name(self, value):
        if isinstance(value, tuple) and value[0] == "part":
            return *value[:2], self.name(value[2])
        if not isinstance(value, Counter):
            return value
        content = frozenset(value.items())
        if len(content) == 1 and [len(factors) for factors in value] == [1] == [*value.values()]:
            return next(iter(value))[0]  # one element, not a sum
        if content not in self.numbers:
            self.numbers[content] = len(self.parts)
            self.parts.append((content, self.made_of(value)))
        return "sum", self.numbers[content]

    def after_reading(self, history, value):
        """The host's history once it has also read ``value``."""
        content = history, self.name(value)
        if content not in self.numbers:
            made = [self.parts[history][1] if history is not None else frozenset([HOST_CODE]), self.made_of(value)]
            self.numbers[content] = len(self.parts)
            self.parts.append((content, None if None in made else made[0] | made[1]))
        return self.numbers[content]

    def made_of(self, value):
        """The undefined functions a value went through, or None when some of it is not known at all.

        ``LEFTOVER`` stands for storage that no command wrote: whatever an earlier program left there.
        """
        if isinstance(value, Counter):
            found = [self.made_of(factor) for factors in value for factor in factors]
        elif value in (UNKNOWN, UNDESCRIBED, HOST):
            return None
        elif value == (LEFTOVER,):
            return frozenset([LEFTOVER])
        elif value[0] in ("sum", "host"):
            return self.parts[value[1]][1]
        elif value[0] == "part":
            return self.made_of(value[2])
        elif value[0] == "apply":
            found = [frozenset([value[1]]), *(self.made_of(v) for v in value[2:])]
        else:  # an input element or a constant
            return frozenset()
        return None if None in found else frozenset().union(*found)


class Results(Machine):
    """A machine that also follows data through host memory."""

    labelled = product = False  # whether to label every product with its command; whether one is being stored
    now = None  # the event being executed and its command

    def missing(self, name, row, lane):
        return (LEFTOVER,)

    def __init__(self, design, params, values, same_host):
        super().__init__(design, output=params)
        self.params, self.values, self.host = params, values, {}
        self.same_host, self.history, self.host_stores = same_host, values.after_reading(None, ("constant", 0)), 0
        self.reads = []  # what host code read of the device's results: in order
        self.from_device = set()  # host bytes whose last writer is a routine: a command or scalar code
        self.depends = None  # the event where scalar code in a routine read data, on which its commands may depend
        self.writing, self.reading = set(), {}  # host bytes that commands may still write; byte -> the loads that may still read it
        self.waits, self.users = [], {}  # which commands each one waits for; local row -> its last writers, and readers since
        self.loaders = set()  # the commands that load from the host
        self.writer = {}  # host byte -> the event and command that wrote it last

    def key(self, value):
        return self.values.name(value)

    def issue(self, at, command, this):
        self.now = at, command
        if command is None:
            self.writing.clear()
            self.reading.clear()
        if isinstance(command, HostAccess):
            return self.host_access(at, command, **this)
        return super().issue(at, command, this)

    def host_access(self, at, access, address, size):
        touched = range(address, address + (size or 8))
        if access.kind == "store":
            if any(b in self.reading for b in touched):
                raise Refuted(f"host code overwrites data at event {at} that a command may still be reading")
            if access.in_routine or not self.same_host:
                self.host.update(dict.fromkeys(touched, HOST))
            else:
                self.host_stores += 1
                made = "host", self.history, self.host_stores
                self.host.update({b: made if size == 1 else ("part", p, made) for p, b in enumerate(touched)})
            (self.from_device.update if access.in_routine else self.from_device.difference_update)(touched)
            for byte in touched:
                self.writer.pop(byte, None)
            return
        if access.in_routine and any(b in self.writer or array(self.params, b) for b in touched):
            self.depends = self.depends or at
        if not self.writing.isdisjoint(touched):
            raise Refuted(f"host code reads a result at event {at} that a command may still be writing")
        if not access.in_routine and not self.from_device.isdisjoint(touched):
            value = self.held(address, size) if size else UNKNOWN
            self.reads.append(value)
            self.history = self.values.after_reading(self.history, value)

    def follow(self, name, touch):
        """A command waits for the earlier ones that wrote a local row it uses, or used one it writes."""
        super().follow(name, touch)
        me, needs = len(self.waits), set()
        if touch.op == "move" and not touch.reads[0].store:
            self.loaders.add(me)
        for memory, rows in touch.rows(*touch.reads):
            for row in rows:
                writers, readers = self.users.setdefault((memory, row), (set(), set()))
                needs |= writers
                readers.add(me)
        for memory, rows in touch.rows(*touch.writes):
            for row in rows:
                writers, readers = self.users.setdefault((memory, row), (set(), set()))
                if me in self.loaders >= writers and not readers and "load" in self.unordered:
                    writers.add(me)  # loads do not wait for each other
                else:
                    needs |= writers | readers
                    self.users[memory, row] = {me}, set()
        self.waits.append(needs - {me})

    def finished(self, loads):
        """Whether this command waits for all these loads, directly or through others."""
        todo, seen = [len(self.waits) - 1], set()
        while todo and not loads <= seen:
            todo += (new := self.waits[todo.pop()] - seen)
            seen |= new
        return loads <= seen

    def matmul(self, op, sources, into):
        self.product = self.labelled
        super().matmul(op, sources, into)

    def _output(self, into, format, rows, columns, values, loads=False):
        # Label each product before simultaneous destinations are buffered for commit.
        if self.product:
            values = {at: Counter({(*factors, ("made by", *self.now)): n for factors, n in v.items()})
                      if isinstance(v, Counter) else v for at, v in values.items()}
        self.product = False
        super()._output(into, format, rows, columns, values, loads)

    def read_host(self, address, size):
        touched = range(address, address + size)
        if "store" in self.unordered and not self.writing.isdisjoint(touched):
            raise Refuted("loads host data that an earlier command may still be writing; wait in between")
        for byte in touched:
            self.reading.setdefault(byte, set()).add(len(self.waits) - 1)
        return self.held(address, size)

    def held(self, address, size):
        found = [self.host.get(address + p) for p in range(size)]
        if found == [None] * size:
            for x in self.params:
                index, byte = divmod(address - x["address"], SIZES[x["element"]])
                if 0 <= index < prod(x["shape"]) and not x["output"]:
                    element = ("input", x["name"], index)
                    whole = size == SIZES[x["element"]] and not byte
                    return element if whole else ("part", byte, element) if size == 1 else UNKNOWN
            return UNKNOWN
        if size == 1:
            return found[0]
        whole = found[0][2] if isinstance(found[0], tuple) and found[0][0] == "part" else UNKNOWN
        return whole if all(f == ("part", p, whole) for p, f in enumerate(found)) else UNKNOWN

    def write_host(self, address, value):
        if "load" in self.unordered and not self.finished(self.reading.get(address, set())):
            raise Refuted("overwrites host data that an earlier command may still be reading; wait in between")
        self.host[address], self.writer[address] = value, self.now
        self.writing.add(address)
        self.from_device.add(address)


def array(params, address):
    """The program's array that holds a host byte, if any does."""
    return next((x for x in params if 0 <= address - x["address"] < prod(x["shape"]) * SIZES[x["element"]]), None)


def run(design, stream, params, values, same_host, labelled=False):
    machine = Results(design, params, values, same_host)
    machine.labelled = labelled
    for at, command, fields in stream:
        machine.issue(at, command, fields)
    return machine


def blame(design, before, after, wrong) -> str:
    """The command that puts a wrong product into a result, or that no longer adds a right one."""
    values, found = Values(), []
    for (stream, params), address in zip((before, after), wrong, strict=True):
        value = run(design, stream, params, values, False, labelled=True).host[address]
        while isinstance(value, tuple) and value[0] in ("part", "apply"):
            value = value[2]
        if isinstance(value, tuple) and value[0] == "sum":
            value = dict(values.parts[value[1]][0])
        found.append({factors[:-1]: factors[-1] for factors in value if factors[-1][0] == "made by"}
                     if isinstance(value, dict) else {})
    say = lambda factors: "*".join(f"{f[1]}[{f[2]}]" if f[0] == "input" else "a sum" if f[0] == "sum" else str(f[0]) for f in factors)  # noqa: E731
    for (mine, other), what in (((found[1], found[0]), "adds {}"), ((found[0], found[1]), "adds {} only without it")):
        for factors, (_, at, command) in mine.items():
            if factors not in other:
                return f": {command} at event {at} {what.format(say(factors))}"
    if isinstance(value, dict) and ((LEFTOVER,),) in value and found[1]:
        _, at, command = min(found[1].values(), key=lambda made: made[1])
        return f": {command} at event {at} is the first to add to it"
    return ""


def check_same_results(design, before, after, *, same_host=False):
    """``before`` and ``after`` are ``(stream, params)`` of one program.

    A stream holds the commands, the fences (None) and every :class:`HostAccess`. ``same_host`` says that the host code
    outside device routines is the same in both.
    """
    values = Values()
    before, after = ((list(stream), params) for stream, params in (before, after))
    try:
        old = run(design, *before, values, same_host)
    except Refuted as error:
        raise Abstained(f"the program is already wrong without it: {error}") from None
    new = run(design, *after, values, same_host)
    same, undecided = 0, None

    def equal(was, now):
        made = values.made_of(was), values.made_of(now)
        return not any(m is None or LEFTOVER in m for m in made) and values.name(was) == values.name(now)

    def differ(was, now, where, reading=False, wrong=None):
        """Raise when two unequal values are certainly different; else say why that is not known."""
        made = values.made_of(was), values.made_of(now)
        if None in made:
            return f"{where} comes from scalar code in a routine or from data the spec does not explain"
        if LEFTOVER in made[0]:
            return f"{where} depends on storage nothing wrote, also without it"
        if LEFTOVER in made[1]:
            if HOST_CODE in made[1] or reading:  # host code may read a value and not use it
                return f"{where} depends on storage nothing wrote"
            raise Refuted(f"{where} depends on storage nothing wrote{blame(design, before, after, wrong)}")
        if made[0] == made[1] and HOST_CODE not in made[0]:
            raise Refuted(f"{where} holds another value{blame(design, before, after, wrong) if wrong else ''}")
        return f"{where} is computed in another way"

    for at, (was, now) in enumerate(zip(old.reads, new.reads)):
        if not equal(was, now):
            undecided = differ(was, now, f"result {at} that host code reads", reading=True)
            break
    else:
        if len(old.reads) != len(new.reads):
            undecided = f"host code reads {len(new.reads)} values that routines wrote, and {len(old.reads)} without it"
    outputs = [(a, b) for a, b in zip(before[1], after[1], strict=True) if a["output"]]
    for a, b in outputs:
        for at in range(prod(a["shape"]) * SIZES[a["element"]]):
            wrong = a["address"] + at, b["address"] + at
            was, now = old.host.get(wrong[0]), new.host.get(wrong[1])
            where = f"{a['name']} byte {at}"
            if was is None:
                undecided = undecided or f"{where} is not written without it"
            elif now is None:
                _, command = old.writer.get(wrong[0], (None, HOST_CODE))
                raise Refuted(f"{where} is no longer written, as {command} does without it")
            elif wrong[1] in new.writing and wrong[0] not in old.writing:
                raise Refuted(f"{where} may not be written yet when the program ends: no fence follows "
                              f"{new.writer[wrong[1]][1]} at event {new.writer[wrong[1]][0]}")
            elif equal(was, now):
                same += 1
            else:
                undecided = undecided or differ(was, now, where, wrong=wrong)
    shift = after[1][0]["address"] - before[1][0]["address"]  # the arrays move when the code changes size
    for address, (at, command) in new.writer.items():
        if address in old.writer or address - shift in old.writer:
            continue
        if (x := array(after[1], address)) is None:
            undecided = undecided or f"{command} at event {at} writes host memory that is no array of the program"
        elif not x["output"]:
            raise Refuted(f"{command} at event {at} overwrites the input {x['name']}")
    for found, when in ((new, ""), (old, ", also without it")):
        if found.depends is not None:
            undecided = undecided or f"scalar code in a routine reads data at event {found.depends}, on which its commands may depend{when}"
    if undecided:
        raise Abstained(undecided)
    return {"bytes": same}
