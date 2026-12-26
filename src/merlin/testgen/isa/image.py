"""A program for a device that fetches its own instructions: a device image.

``Image`` takes the same examples as :class:`merlin.testgen.isa.program.Program`. No host sends the commands, so they are
instruction words, and an operand can take several copies from host memory to where the operation reads it, such as local
memory, a register and a weight slot. Every copy is an operation of the design. A result that no copy brings back to the host is
seen through another operation that reads it (``observer``).

The rest comes from the description too. Addresses are in the scalar registers that ``registers`` of an operation names. After
every command come the ``wait_instructions`` of ``sw.py``, with their longest waits, since nothing here is about speed. The scalar
core has to be a RISC-V one: ``lui`` and ``addi`` fill its registers, and ``ecall`` ends the program.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np

from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.operations import argument_names, format_rows, layouts, lower, steps as steps_of
from merlin.contracts.numerics.data_format import BYTES

from .expected import unknown
from .program import DATA, END, FILL, RESULT, Program, _held, _take, pack, places
from .sizes import Unsupported, extents, register_operand, use

# region 1. Copies between memories


def ordered(record, row, name, sizes, axes=None):
    """The number of the element at every place of an operand. Without a layout it has the order of its indices."""
    own = record["operands"][name]
    layout = layouts(record, row).get(name, [(index, "", "") for index in own])
    return places(layout, own if axes is None else axes, sizes, {}).reshape(-1)


class Copy:
    """An operation that carries data of a format from ``x`` to ``y``, between ``least`` and ``most`` bytes with one use."""

    def __init__(self, target, operation, row):
        self.target, self.operation, self.row, self.record = target, operation, row, target.operations[operation]
        self.source, self.goal = (self.record["storage"][side][0] for side in ("x", "y"))
        extent, width = extents(target, operation, row), target.formats[row["x"]].bits
        self.free = next((name for name, e in extent.items() if e.step != e.maximum), None)
        self.sizes = {name: e.tile for name, e in extent.items()}
        self.line = prod(size for name, size in self.sizes.items() if name != self.free) * width // 8
        step, maximum = (extent[self.free].step, extent[self.free].maximum) if self.free else (1, 1)
        self.least, self.most = step * self.line, maximum * self.line

    def at(self, side, address, start):
        """Where the use begins that carries the bytes from ``start``."""
        if file := register_operand(self.target, self.operation, side):
            return address + start // self.most * file["span"]
        return address + start // self.target.memories[self.record["storage"][side][0]]["bytes_per_unit"]

    def turned(self, order, side, other):
        """The order of the elements at the ``other`` side of one use."""
        axes = self.record["operands"]["x"]
        if self.row["x"] == BYTES or not axes:
            return order
        logical = np.full(len(order), -1)
        logical[ordered(self.record, self.row, side, self.sizes, axes)] = order
        return logical[ordered(self.record, self.row, other, self.sizes, axes)]

    def uses(self, order, bits, x, y):
        for start in range(0, len(order) * bits // 8, self.most):
            size = min(self.most, len(order) * bits // 8 - start)
            sizes = self.sizes | ({self.free: size // self.line} if self.free else {})
            yield self.operation, self.row, sizes, {"x": self.at("x", x, start), "y": self.at("y", y, start)}


@lru_cache(maxsize=None)
def _copies(target, name):
    """The operations that carry data of a format."""
    found = []
    for operation, record in target.operations.items():
        if steps_of(record) == ["copy"] and set(record.get("storage", {})) == {"x", "y"}:
            rows = {formats["x"]: row for formats, row in format_rows(record) if formats["x"] == formats["y"]}
            if form := next((form for form in (name, BYTES) if form in rows), None):
                found.append(Copy(target, operation, rows[form]))
    return found


def route(target, unit, name, source, goal):
    """The shortest way from one memory to another, or None. A register file can belong to a unit, so the copies of ``unit``
    come first."""
    steps, queue, seen = sorted(_copies(target, name), key=lambda copy: copy.record["unit"] != unit), deque([(source, [])]), {source}
    while queue:
        place, path = queue.popleft()
        if place == goal:
            return path
        for step in steps:
            if step.source == place and step.goal not in seen:
                seen.add(step.goal)
                queue.append((step.goal, [*path, step]))
    return None


def observer(target, operation, row):
    """The (operation, format row, operand) that reads the result of an operation which no copy brings to the host, or None."""
    record = target.operations[operation]
    result, unit = record["results"][0], record["unit"]
    memory = record.get("storage", {}).get(result, ["host"])
    if route(target, unit, row[result], memory[0], "host") is not None:
        return None
    for name, other in sorted(target.operations.items(), key=lambda item: item[1]["unit"] != unit):
        after = other["results"][0]
        for operand in other["operands"]:
            for _, reads in format_rows(other):
                if (operand not in other["results"] and other.get("storage", {}).get(operand) == memory
                        and reads[operand] == row[result] and unknown(target, name, reads) is None and route(
                            target, other["unit"], reads[after], other["storage"][after][0], "host") is not None):
                    return name, reads, operand
    raise Unsupported(f"nothing shows what it leaves in {memory[0]}")


# endregion

# region 2. The program


class Image(Program):
    most = 256

    def add(self, example, *, spacing=0):
        """One use with its operands and expected results. ``spacing`` picks the part of each memory that it works in."""
        target, case = self.target, example.seen or example.case
        record, row, sizes = target.operations[case.operation], case.row, case.sizes
        self.examples.append(example)
        self.spacing, self.free = spacing, {}
        given, before, after = {}, [], []
        for name in dict.fromkeys([*example.drawn, *record["results"]]):
            memory, fmt = record.get("storage", {}).get(name, [None])[0], target.formats[row[name]]
            order, bits = ordered(record, row, name, sizes), _held(fmt.bits)
            if memory is None:
                given[name] = int(example.drawn[name]["elements"])
                continue
            if memory != "host":
                given[name] = self._room(memory, register_operand(target, case.operation, name), len(order) * bits // 8)
            if name in example.drawn:
                moves, address = self._bring(record["unit"], memory, given.get(name), row[name], order, bits, example.drawn[name][
                    "elements"], example.case if name == example.through else None)
                given[name], before = address, before + moves
            if name in record["results"]:
                moves, address = self._fetch(record["unit"], memory, given.get(name), row[name], order, bits, lambda place, name=name: (
                    self.room(name, place[None], len(place) * bits // 8, example.results[name], "elements", fmt.element, bits)))
                given[name], after = address, after + moves
        self.uses += [self._use(*one) for one in [*before, (case.operation, row, sizes, given), *after]]

    def _use(self, operation, row, sizes, given):
        """A use with the numbers of the scalar registers that hold its addresses."""
        numbers = {name: number for number, name in enumerate(self.target.operations[operation].get("registers", {}), 1)}
        return use(self.target, operation, row, sizes, {**given, **numbers})

    def _room(self, memory, file, size, count=1):
        """A free address for so many bytes of a memory, a multiple of their size, or the first of ``count`` free operands in a
        register file."""
        if file:
            total, step, taken = 1 << file["width"], file["span"], count * file["span"]
        else:
            unit = self.target.memories[memory]["bytes_per_unit"]
            total, taken = self.target.design.software["memories"][memory]["bytes"] // unit, -(-size // unit)
            step = max(self.target.tile, 1 << (taken - 1).bit_length())
        address = -(-self.free.get(memory, self.spacing * total // 3) // step) * step
        self.free[memory] = address + taken
        return address

    def _step(self, copy, side, address, order, bits, host):
        """Carry elements that lie in some ``order`` at one side of a copy to its other side. ``host`` gives the address
        there if that is host memory. Returns the uses, the address and the order at the other side."""
        other = "x" if side == "y" else "y"
        width, size = copy.most * 8 // bits, len(order) * bits // 8
        order = np.append(order, np.full(-size % copy.least * 8 // bits, -1))
        moved = np.concatenate([copy.turned(order[start:start + width], side, other) for start in range(0, len(order), width)])
        size, memory = len(order) * bits // 8, copy.record["storage"][other][0]
        there = host(moved) if memory == "host" else self._room(
            memory, register_operand(self.target, copy.operation, other), size, -(-size // copy.most))
        return [*copy.uses(order, bits, **{side: address, other: there})], there, moved

    def _bring(self, unit, memory, address, name, order, bits, codes, last=None):
        """The uses that carry an operand from host memory to its place, and its address. ``last`` is the case that brings it."""
        def host(place):
            return self.array(pack(_take(codes, place)[None], bits))

        if memory == "host":
            return [], host(order)
        if last is None:
            path = route(self.target, unit, name, "host", memory)
        elif steps_of(self.target.operations[last.operation]) == ["fill"]:
            return [(last.operation, last.row, last.sizes, {"x": int(codes), "y": address})], address
        else:
            step = Copy(self.target, last.operation, last.row)
            path = [*route(self.target, unit, name, "host", step.source), step]
        if path is None:
            raise Unsupported(f"no operations carry {name} to {memory}")
        uses, there = [], address
        for copy in reversed(path):
            moves, there, order = self._step(copy, "y", there, order, bits, host)
            uses = [*moves, *uses]
        return uses, address

    def _fetch(self, unit, memory, address, name, order, bits, host):
        """The uses that carry a result to host memory, and its address."""
        if memory == "host":
            return [], host(order)
        uses, there = [], address
        for copy in route(self.target, unit, name, memory, "host"):
            moves, there, order = self._step(copy, "x", there, order, bits, host)
            uses += moves
        return uses, address

    @property
    def start(self):
        """Where the results begin in the memory of the program."""
        return -(-len(self.data) // 64) * 64

    def _scalar(self, word):
        """The (name, fields) of a RISC-V instruction word in the table of the design."""
        return decode(self.target.isa["instructions"], word)

    def _load(self, register, value):
        upper = (value + 0x800) >> 12 & 0xFFFFF
        return [self._scalar(0x37 | register << 7 | upper << 12),
                self._scalar(0x13 | register << 7 | register << 15 | (value & 0xFFF) << 20)]

    def _waits(self, fields):
        """The waits for one command: those that name something of it, such as its channel, and those that count cycles."""
        found = []
        for name in self.target.design.software["programming"]["wait_instructions"]:
            operands = self.target.modes[name]["operands"]
            if all(row["name"] in fields or row.get("unit") == "cycle" for row in operands):
                found.append((name, {row["name"]: fields.get(row["name"], (1 << row["width"]) - 1) for row in operands}))
        return found

    def _instructions(self, base):
        """Every instruction as (name, fields), with the memory of the program at the address ``base``."""
        live, program = {}, []

        def absolute(value):
            return base + (value - DATA if value < RESULT else self.start + value - RESULT) if DATA <= value < END else value

        for one in self.uses:
            record, given = self.target.operations[one.operation], {name: absolute(value) for name, value in one.arguments.items()}
            commands, live = lower(self.target.design, [replace(one, arguments=given)], live)
            names = argument_names(record)
            known = {name: value for name, value in given.items() if name in names}
            held = {given[register]: Expr(text, names)(known) for register, text in record.get("registers", {}).items()}
            for command in commands:
                numbers = {field: number for number, field in enumerate(command.contents, 1)}
                fields = command.fields | numbers
                for register, value in ({numbers[field]: value for field, value in command.contents.items()} or held).items():
                    program += self._load(register, value)
                program += [(command.instruction, fields), *self._waits(fields)]
        return [*program, self._scalar(0x73)]

    def write(self, directory, name, base=0):
        """The instruction words, a list of them to read, and the host memory before the run, which lies at ``base``."""
        image, program = Path(directory) / f"{name}.image", self._instructions(base)
        words = [encode(self.target.isa["instructions"], *instruction) for instruction in program]
        np.array(words, "<u4").tofile(image)
        image.with_suffix(".txt").write_text("".join(
            f"{number:5} {word:08x} {name} {', '.join(f'{key}={value}' for key, value in fields.items())}\n"
            for number, (word, (name, fields)) in enumerate(zip(words, program))))
        image.with_suffix(".memory").write_bytes(
            self.data + bytes(self.start - len(self.data)) + bytes([FILL]) * max(self.size, 64))
        return image

    def run(self, name, out, tools, engine, timeout=600):
        from merlin.oot.engines import Job, Outcome

        directory = Path(out).resolve() / name
        directory.mkdir(parents=True, exist_ok=True)
        job = Job(self.write(directory, name, engine.base), directory, self.target.design.name, Outcome(name, "isa-tests", {}, False))
        with engine.hold(label="isa-tests"):
            engine.execute(tools, [job], timeout)
        if not job.outcome.passed:
            raise RuntimeError(f"{name} did not finish: {job.outcome.detail}")
        return np.fromfile(job.elf.with_suffix(".after"), np.uint8)[self.start:]

# endregion
