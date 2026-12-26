"""A bare-metal program that runs uses of operations on a device and gives back what they wrote.

``Program.add`` takes one use with the codes of its operands and results (:class:`merlin.testgen.isa.cases.Example`). It
puts each operand where the operation reads it, following the ``layout`` of the description, and finds the operations that
carry it there. Every device command comes from :func:`merlin.contracts.isa.operations.lower`. The C program fills its result
memory with a pattern, sends the commands and prints the memory. All comparisons happen here, so the C code knows nothing
about formats.

A command is sent with the host registers that its payload names. A device that fetches its own instructions has another writer,
:mod:`.image`, which shares the layouts, the regions and ``compare``.
"""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from merlin.contracts.isa.csr import encode_command
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operations import arguments, format_rows, layouts, lower, steps
from merlin.contracts.numerics.arrays import decode
from merlin.contracts.numerics.data_format import BYTES

from .expected import within
from .sizes import Unsupported, extents, previous, use

# Addresses that stand for the two arrays of the program until it is written.
DATA, RESULT, END = 1 << 32, 3 << 31, 1 << 33
FILL = 0x5A

# region 1. Where the elements of an operand lie


def places(layout, axes, sizes, given):
    """The number of the element at every place of a layout, with one axis for each entry, or -1 for a place without one."""
    extent, position = [], {}
    for entry in layout:
        if isinstance(entry, int):
            extent.append(entry)
        else:
            name, sign, size = entry
            size = given[size] if isinstance(size, str) and size else size
            extent.append({"": sizes[name], "/": -(-sizes[name] // (size or 1)), "%": size}[sign])
    grids = np.indices(extent)
    for entry, grid in zip(layout, grids):
        if not isinstance(entry, int):
            name, sign, size = entry
            size = given[size] if isinstance(size, str) and size else size
            position[name] = position.get(name, 0) + grid * (size if sign == "/" else 1)
    known = np.ones(extent, bool)
    flat = np.zeros(extent, np.int64)
    for name in axes:
        known &= position[name] < sizes[name]
        flat = flat * sizes[name] + position[name]
    return np.where(known, flat, -1)


def pack(codes, bits):
    """Rows of codes as bytes. The first code is in the lowest bits."""
    ones = codes[..., None] >> np.arange(bits) & 1
    return np.packbits(ones.astype(np.uint8).reshape(len(codes), -1), axis=1, bitorder="little")


def unpack(raw, bits):
    ones = np.unpackbits(raw, axis=1, bitorder="little").reshape(len(raw), -1, bits).astype(np.int64)
    return ones @ (1 << np.arange(bits, dtype=np.int64))


def _held(bits):
    """How many bits an element takes in memory: the next power of two."""
    return 1 << (bits - 1).bit_length()


def _rows(place, width=None):
    """One row for each step of the first axis. With a ``width``, rows of that many elements instead."""
    if width is None:
        return place.reshape(len(place), -1) if place.ndim else place.reshape(1, 1)
    return np.append(place, np.full(-place.size % width, -1)).reshape(-1, width)


def _take(codes, place):
    return np.where(place < 0, 0, np.asarray(codes).reshape(-1)[place])


# endregion

# region 2. Moving operands


def route(target, source, goal):
    """The operations of the shortest way from one memory to another, or None."""
    edges = defaultdict(list)
    for name, record in target.operations.items():
        where = record.get("storage", {})
        if steps(record) == ["copy"] and set(where) == {"x", "y"}:
            for start in where["x"]:
                edges[start] += [(end, name) for end in where["y"]]
    queue, seen = deque([(source, ())]), {source}
    while queue:
        place, path = queue.popleft()
        if place == goal:
            return list(path)
        for after, name in edges[place]:
            if after not in seen:
                seen.add(after)
                queue.append((after, (*path, name)))
    return None


@lru_cache(maxsize=None)
def _carrier(target, source, goal, name):
    """The copy that carries data of a format in one step: (operation, format row, elements per local row, most rows)."""
    path = route(target, source, goal)
    if path is None or len(path) != 1:
        raise Unsupported(f"no single operation moves data from {source} to {goal}")
    rows = {formats["x"]: row for formats, row in format_rows(target.operations[path[0]]) if formats["x"] == formats["y"]}
    form = next((form for form in (name, BYTES) if form in rows), None)
    if form is None:
        raise Unsupported(f"{path[0]} does not move {name}")
    lines, _ = target.operations[path[0]]["operands"]["x"]
    width = 8 * target.memories[goal if source == "host" else source]["bytes_per_unit"] // target.formats[form].bits
    return path[0], rows[form], width, extents(target, path[0], rows[form])[lines].maximum


# endregion

# region 3. The program


@dataclass
class Region:
    """A part of the result memory, and what must be in it."""
    example: int
    name: str
    plane: str
    start: int
    pitch: int
    place: np.ndarray          # the element at each place
    shape: tuple
    bits: int
    element: object
    codes: np.ndarray
    known: np.ndarray
    tolerance: dict | None


class Program:
    """The uses of a program, up to ``most``, with their data and the regions of their results."""
    most = 48

    def __init__(self, target):
        self.target, self.data, self.size = target, bytearray(), 0
        self.uses, self.regions, self.examples = [], [], []

    def length(self):
        return len(self.data), self.size, len(self.uses), len(self.regions), len(self.examples)

    def cut(self, length):
        """Go back to an earlier ``length``."""
        data, self.size, uses, regions, examples = length
        del self.data[data:], self.uses[uses:], self.regions[regions:], self.examples[examples:]

    def array(self, lines, pitch=None):
        """Put rows of bytes into the program, ``pitch`` bytes apart. Returns the address."""
        lines = np.asarray(lines, np.uint8)
        body = np.zeros((len(lines), pitch or lines.shape[1]), np.uint8)
        body[:, :lines.shape[1]] = lines
        address = DATA + len(self.data)
        self.data += body.tobytes() + bytes(-body.size % 64)
        return address

    def room(self, name, place, pitch, result, plane, kind, bits):
        """Reserve memory for a result, and say what must be in it. Returns the address."""
        known = result.known if plane == "elements" else np.ones(np.shape(result.planes[plane]), bool)
        start, codes = self.size, result.planes[plane]
        self.regions.append(Region(len(self.examples) - 1, name, plane, start, pitch, place, np.shape(codes), bits, kind,
                                   codes, known, result.tolerance if plane == "elements" else None))
        self.size += -(-(len(place) * pitch + 64) // 64) * 64
        return RESULT + start

    def add(self, example, *, spacing=0):
        """One use with its operands and expected results. ``spacing`` adds that many times 64 bytes between host rows."""
        operation, row, sizes = example.case.operation, example.case.row, example.case.sizes
        target, record, drawn, results = self.target, self.target.operations[operation], example.drawn, example.results
        if any(not target.modes[name].get("payloads") for name in record["instructions"]):
            raise Unsupported("its instructions are not sent by a host with a payload")
        self.examples.append(example)
        wanted, given, moved, free = arguments(record, row), {}, [], defaultdict(int)
        given |= {name: target.tile for name in wanted if name in record.get("arguments", {}) and name not in sizes}
        layout, old = layouts(record, row), previous(record, row)
        for name in [*record["results"], *drawn]:
            result, axes = name in record["results"], record["operands"][name]
            planes = results[name].planes if result else drawn[name]
            fmt = target.format(operation, name, row[name])
            if not axes:
                if result:
                    raise Unsupported(f"{name} is a single number")
                given[name] = int(planes["elements"])
                continue
            for plane, (kind, shape) in fmt.planes(axes, [sizes[index] for index in axes]).items():
                key = {"elements": name, "scale0": f"{name}.scales", "codebook": f"{name}.codebook"}[plane]
                bits = kind.bits if plane == "codebook" else _held(kind.bits)
                names = [*axes, "entry"] if plane == "codebook" else axes
                count, memory = dict(zip(names, shape)), record.get("storage", {}).get(name, [None])[0]
                if plane == "elements" and memory not in (None, "host"):
                    if (as_stored := old.get(name, name)) not in layout:
                        raise Unsupported(f"the description does not say how {name} lies in {memory}")
                    order = places(layout[as_stored], names, count, given)
                    if name in old:
                        address = given[old[name]]
                    else:
                        address = given[name] = free[memory]
                    rows = self._local(moved, memory, row[name], address, order, planes[plane], name if result else None,
                                       results.get(name), kind, bits)
                    free[memory] = max(free[memory], -(-(address + rows) // target.tile) * target.tile)
                    continue
                if key not in wanted:
                    raise Unsupported(f"no argument says where {key} is")
                order = _rows(places(layout.get(key, [(index, "", "") for index in names]), names, count, given))
                pitch = order.shape[1] * bits // 8
                if f"{key}.pitch" in wanted:
                    pitch = given[f"{key}.pitch"] = -(-pitch // 64) * 64 + 64 * spacing
                if result:
                    given[key] = self.room(key, order, pitch, results[name], plane, kind, bits)
                else:
                    given[key] = self.array(pack(_take(planes[plane], order), bits), pitch)
        before = [one for one, after in moved if not after]
        self.uses += [*before, use(target, operation, row, sizes, given, example.case.options),
                      *(one for one, after in moved if after)]

    def _local(self, moved, memory, name, address, order, codes, result, expected, kind, bits):
        """Carry an operand into a local memory, or a result out of it. Returns how many local rows it takes."""
        source, goal = (memory, "host") if result else ("host", memory)
        carrier, row, _, most = _carrier(self.target, source, goal, name)
        width = 8 * self.target.memories[memory]["bytes_per_unit"] // bits
        order = _rows(order, width)
        lines, columns = self.target.operations[carrier]["operands"]["x"]
        wanted, pitch = arguments(self.target.operations[carrier], row), width * bits // 8
        host = (self.room(result, order, pitch, expected, "elements", kind, bits) if result
                else self.array(pack(_take(codes, order), bits)))
        for start in range(0, len(order), most):
            ends = {"x": host + start * pitch, "y": address + start} if not result else {
                "x": address + start, "y": host + start * pitch}
            given = {key: self.target.tile for key in wanted} | ends | {("y" if result else "x") + ".pitch": pitch}
            sizes = {lines: min(most, len(order) - start), columns: 8 * pitch // self.target.formats[row["x"]].bits}
            moved.append((use(self.target, carrier, row, sizes, {k: v for k, v in given.items() if k not in sizes}), result))
        return len(order)

    def write(self, directory, name):
        """The C file and its data."""
        path = Path(directory) / f"{name}.c"
        blob = path.with_suffix(".bin")
        blob.write_bytes(bytes(self.data) or bytes(64))
        lines = [self._sent(command) for command in lower(self.target.design, self.uses)[0]]
        path.write_text(_SOURCE.format(data=blob.resolve(), size=max(self.size, 64), fill=FILL, commands="\n".join(lines)))
        return path

    def run(self, name, out, tools, engine, timeout=600):
        """Compile and run the program. Returns the result memory, or raises RuntimeError with the end of the log."""
        from merlin.oot.engines import Job, Outcome

        directory = Path(out).resolve() / name
        directory.mkdir(parents=True, exist_ok=True)
        source, elf = self.write(directory, name), directory / f"{name}.elf"
        if error := tools.link([source], elf):
            raise RuntimeError(f"{name} does not link: {error}")
        with engine.hold(label="isa-tests"):
            engine.execute(tools, [Job(elf, directory, self.target.design.name, Outcome(name, "isa-tests", {}, False))], timeout)
        log = (directory / f"{engine.name}.log").read_text(errors="replace").splitlines()
        if "DONE" not in log:
            raise RuntimeError(f"{name} did not finish: {' | '.join(line[:200] for line in log[-3:])}")
        return np.frombuffer(bytes.fromhex("".join(line[1:] for line in log if line.startswith(":"))), np.uint8)

    def _sent(self, command):
        """The C statement for one command. An address becomes an expression over the arrays of the program."""
        mode = self.target.modes[command.instruction]
        form = next(form for form in mode["payloads"] if form["name"] == command.form)
        layout = {field["name"]: (register["register"], field["offset"]) for register in form["registers"]
                  for field in register["fields"]}
        values = {name: value or 0 for name, value in command.fields.items()}
        symbols = {name: value for name, value in values.items() if DATA <= value < END}
        constant = encode_command(mode, type(command)(command.instruction, values | dict.fromkeys(symbols, 0), command.form))
        text = defaultdict(lambda: "0", {name: f"{value}ULL" for name, value in constant.items()})
        for name, value in symbols.items():
            register, offset = layout[name]
            at = f"data + {value - DATA}" if value < RESULT else f"result + {value - RESULT}"
            text[register] += f" | ((uint64_t)({at}) << {offset})"
        registers = [register["register"] for register in form["registers"]]
        word = dict.fromkeys((field["name"] for field in mode["operands"]), 0)
        for number, name in enumerate(registers):
            word[name] = 10 + number           # a0 and a1
        for operand in mode["register_operands"]:
            if operand["field"] in registers and "enable" in operand:
                word[operand["enable"]["field"]] = 1
        code = encode(self.target.isa["instructions"], command.instruction, word)
        first, second = ([text[name] for name in registers] + ["0", "0"])[:2]
        return f"  SEND({code:#x}, {first}, {second});"

    def compare(self, memory):
        """What the device wrote against what it had to write, for each of ``regions``: {"wrong": how many elements,
        "judged": of how many, "problems": [text], "codes": what is there}"""
        found = []
        for region in self.regions:
            part = memory[region.start:region.start + region.place.shape[0] * region.pitch + 64]
            width = region.place.shape[1] * region.bits // 8
            rows = np.append(part[:-64].reshape(-1, region.pitch), np.full((1, region.pitch), FILL, np.uint8), 0)
            codes = unpack(rows[:-1, :width], region.bits)
            judged = (region.place >= 0) & _take(region.known, region.place).astype(bool)
            wanted = _take(region.codes, region.place)
            low = codes & (1 << region.element.bits) - 1
            numbers, exact = decode(low, region.element), decode(wanted, region.element)
            right = (within(numbers, exact, region.tolerance, region.element) if region.tolerance
                     else (codes == wanted) | (numbers == exact))
            wrong = judged & ~(right & (codes == low))
            problems = [f"wrote {int((rows[:, width:] != FILL).sum() + (part[-64:] != FILL).sum())} bytes outside of its rows"
                        ] if (rows[:, width:] != FILL).any() or (part[-64:] != FILL).any() else []
            if wrong.any():
                at = tuple(np.argwhere(wrong)[0])
                index = [int(i) for i in np.unravel_index(region.place[at], region.shape)]
                problems.append(f"{region.name}{index} is {codes[at]:#x} ({numbers[at]:g}), "
                                f"not {wanted[at]:#x} ({exact[at]:g})")
            result = np.zeros(int(np.prod(region.shape)), np.int64)
            result[region.place[region.place >= 0]] = codes[region.place >= 0]
            found.append({"wrong": int(wrong.sum()), "judged": int(judged.sum()), "problems": problems,
                          "codes": result.reshape(region.shape)})
        return found


_SOURCE = '''#include <stdint.h>
#include <string.h>
void printstr(const char *);
#define SEND(word, x, y) do {{ register uint64_t a __asm__("a0") = (x); register uint64_t b __asm__("a1") = (y); \\
  __asm__ volatile(".4byte " #word :: "r"(a), "r"(b) : "memory"); }} while (0)
__asm__(".section .rodata\\n.balign 64\\ndata: .incbin \\"{data}\\"\\n.previous");
extern const uint8_t data[];
static uint8_t result[{size}] __attribute__((aligned(64)));
static void __attribute__((noinline)) run(void) {{
{commands}
}}
int main(void) {{
  static char line[1 << 14];
  memset(result, {fill}, sizeof result);
  run();
  __asm__ volatile("fence" ::: "memory");
  for (uint32_t i = 0; i < sizeof result;) {{
    char *end = line;
    for (*end++ = ':'; i < sizeof result && end < line + sizeof line - 3; i++) {{
      *end++ = "0123456789abcdef"[result[i] >> 4];
      *end++ = "0123456789abcdef"[result[i] & 15];
    }}
    *end++ = '\\n'; *end = 0;
    printstr(line);
  }}
  printstr("DONE\\n");
  return 0;
}}
'''


# endregion

# region 4. Running it


def execute_all(programs, out, tools, engine, processes=4):
    """Run {name: program}. Returns {name: the result of Program.compare, or the reason it did not finish}"""
    def one(item):
        name, program = item
        try:
            return name, program.compare(program.run(name, out, tools, engine))
        except RuntimeError as error:
            return name, str(error)
    with ThreadPoolExecutor(processes) as pool:
        return dict(pool.map(one, programs.items()))

# endregion
