"""Run one function of a RISC-V program on names: its host code, and the accelerator commands that it issues.

Host instructions follow the RISC-V manual, and commands follow the design's spec (:mod:`.command_stream`). A value that
depends on the inputs is a :class:`.terms.Term`, and one that depends on where the caller puts things is an
:class:`.addresses.Address`. Where a branch depends on an input, both sides run and their results are joined. Bytes that
an accelerator may still write or read are in flight until the host waits; using one before is wrong.

A function may write its outputs, its stack and its own static data. Its own data are what the linker took from the file
that the compiler produced; what they hold when it is called is unknown, because an earlier call may have changed it.
"""

import re
import struct
from functools import reduce
from math import prod
from types import SimpleNamespace

from merlin.contracts.isa.encoding import decode as decode_command
from merlin.contracts.isa.encoding import decode_payload
from merlin.contracts.isa.host import HostMachine
from merlin.tools.cca.riscv import BITS, IMMEDIATE, decode, expand_compressed
from merlin.verification.addresses import ALL, LINE, WORD, Address, Area, Places, Question, known
from merlin.verification.command_stream import Abstained, Machine, Refuted
from merlin.verification.terms import ROUND, Term, signed

RETURN, ROOM = -1, 1 << 20  # where a run ends; the most stack that a function may use
KEPT = (2, 3, 4, 8, 9, *range(18, 28))  # the registers that a function hands back as it found them
KEPT_FLOATS = (8, 9, *range(18, 28))
MSTATUS, UNITS = 0x300, 0x1E600  # the bits that switch on the float, vector and custom units
FRM, RNE = 0x002, 0  # floating-point rounding mode and round-to-nearest, ties-to-even
LIMIT, JOIN = 16_000_000, 400  # instructions to run, or to look at for the place where two sides meet
ANSWERS, ROUNDS = 128, 16  # runs of a function, and of a loop whose end depends on the inputs
SIZES = {"lb": 1, "lh": 2, "lw": 4, "ld": 8, "lbu": -1, "lhu": -2, "lwu": -4, "sb": 1, "sh": 2, "sw": 4, "sd": 8}
WRITABLE, LOADED, CODE = 1, 2, 4  # flags of a section


def own_data(linked, made):
    """[(address, bytes)] of the static data that one object file brought into a program, by the linker's map. A section
    that another file has as well may be shared with it, so it does not count."""
    dropped, _, kept = linked.partition("Linker script and memory map")
    entry = r"^ (\S+)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+) (.+)$"
    shared = {"COMMON", *(name for name, _, size, _ in re.findall(entry, dropped, re.M) if int(size, 16))}
    return [(int(at, 16), int(size, 16)) for name, at, size, file in re.findall(entry, kept, re.M)
            if file == str(made) and name not in shared and int(size, 16)]


class Elf:
    """The loaded bytes and the symbols of an executable. ``own`` are the places of the function's own static data."""

    def __init__(self, data, own=()):
        (programs, sections), (size, count), (step, many) = struct.unpack_from("<QQ", data, 32), struct.unpack_from("<HH", data, 54), struct.unpack_from("<HH", data, 58)
        self.segments, self.places = [], {}
        for at in range(programs, programs + size * count, size):
            kind, _, offset, address, physical, held, whole, _ = struct.unpack_from("<IIQQQQQQ", data, at)
            if kind == 1:
                if physical != address:
                    raise Abstained("the program is loaded at another address than it runs at")
                self.segments.append((address, data[offset:offset + held] + bytes(whole - held)))
        heads = [struct.unpack_from("<IIQQQQIIQQ", data, sections + step * i) for i in range(many)]
        self.code, self.constant, variable = ([range(h[3], h[3] + h[5]) for h in heads if h[2] & LOADED and test(h[2])] for test in (
            lambda flags: flags & CODE, lambda flags: not flags & WRITABLE, lambda flags: flags & (WRITABLE | CODE) == WRITABLE))
        self.own = [Area(("data", at), size, start=at, writes=True) for at, size in own if any(at in v and at + size <= v.stop for v in variable)]
        for head in (h for h in heads if h[1] == 2):
            names = heads[head[6]][4]
            for at in range(head[4], head[4] + head[5], 24):
                name, _, _, section, value, _ = struct.unpack_from("<IBBHQQ", data, at)
                if section:
                    self.places.setdefault(data[names + name:data.index(b"\0", names + name)].decode(), []).append(value)

    def symbol(self, name):
        """The address of the only symbol with this name, or None."""
        found = self.places.get(name, ())
        return found[0] if len(found) == 1 else None

    def byte(self, address):
        for start, data in self.segments:
            if start <= address < start + len(data):
                return data[address - start]


class Memory(dict):
    """The bytes that a function wrote. While a branch that depends on the inputs is open, ``old`` gets what a byte held
    before the branch, or None, when a side first writes it. So the two sides cost what they write, not what there is."""

    old = None

    def __setitem__(self, key, value):
        if self.old is not None and key not in self.old:
            self.old[key] = self.get(key)
        super().__setitem__(key, value)

    def update(self, pairs):
        if self.old is None:
            return super().update(pairs)
        for key, value in pairs:
            self[key] = value

    def pop(self, key, default=None):
        if self.old is not None and key not in self.old:
            self.old[key] = self.get(key)
        return super().pop(key, default)

    def put_back(self, values):
        """Make these bytes what they are on the other side of a branch: None is one that was not written."""
        for key, value in values:
            super().pop(key, None) if value is None else super().__setitem__(key, value)


class Row:
    """Numbers next to each other in host memory that one command stored. One term says what all of them are (:mod:`.rows`)."""

    def __init__(self, value, size, count):
        self.value, self.size, self.count = value, size, count


class Device(Machine):
    """The accelerator, on terms. An element in its memory is the number that its bits stand for."""

    def __init__(self, design, host, graph):
        super().__init__(design)
        self.host, self.graph = host, graph
        self.zero, self.read_host = 0, host.lent

    def missing(self, name, row, lane):
        found = self.memory[name, row, lane] = self.graph.unknown(f"{name} row {row}, which nothing has written")
        return found

    def padding(self):
        return self.graph.unknown("rows that the spec leaves open")

    def outcome(self, command):
        return self.graph.unknown(f"{command}, which the spec does not describe")

    def plus(self, old, new, format):
        return self.graph.wrap(self.bits[format], self.graph.add(old, new))

    def dot(self, pairs):
        total = 0
        for x, y in pairs:
            total = self.graph.add(total, self.graph.mul(x, y))
        return total

    def store(self, into, format, rows, columns, values, loads=False):
        if into.store:  # a memory keeps as many bits as its format has
            values = {at: self.graph.wrap(self.bits[into.format], v) for at, v in values.items()}
        super().store(into, format, rows, columns, values, loads)

    def write_host(self, address, value):
        part, value = value[1:] if isinstance(value, tuple) else (0, value)
        self.host.memory[self.host.receive(address, 1)] = value >> 8 * part & 255 if isinstance(value, int) else (value, part)

    def elementwise(self, op, sources, into):
        raise Abstained(f"nothing says yet what {op} computes")

    def rescaled(self, x, factor, relu, bits):
        """Convert to binary32, multiply, round to the nearest even integer and clip, as :mod:`~merlin.contracts.numerics.readout`."""
        g, limit = self.graph, 1 << bits - 1
        x = g.call("mul", g.call("from", g.max(x, 0) if relu else x), signed(factor, 32))
        return g.max(g.min(g.call("to.i32.rne", x), limit - 1), -limit)

    def highest(self, values):
        return reduce(self.graph.max, values)


class Host:
    """The registers, the memory and the instructions of the scalar processor."""

    def __init__(self, elf, design, graph, places, device=Device):
        self.elf, self.design, self.graph, self.places = elf, design, graph, places
        self.x = [0] + [graph.unknown(f"register x{i}, which nothing has set") for i in range(1, 32)]
        self.f = [("binary64", graph.unknown(f"register f{i}, which nothing has set")) for i in range(32)]
        self.memory, self.untouched = Memory(), {}  # what the function wrote, and what was there: key -> a number, or (term or Address, which of its bytes)
        self.areas = {}     # area -> the key of its first byte. The key of a byte of the program is its address
        self.pointers, self.given = [], {}  # the arguments; key >> 60 of an input -> (bytes of an element, element -> term)
        self.flying, self.lending, self.busy = set(), set(), False  # bytes that the accelerator may still write, or read; whether it may still be running
        self.code, self.joins, self.count = {}, {}, 0
        self.returns = (RETURN,)
        self.open = []  # the branches of which one side is running
        self.machine = HostMachine(extensions=HostMachine.extended("imafdc", design.software))
        self.device = device(design, self, graph)

    # ---- memory ----

    def add(self, area):
        """An area that the caller gives, as an address."""
        self.areas[area] = (len(self.areas) + 1) << 60
        return Address(((area, 1),), 0)

    def byte(self, key):
        found = self.memory.get(key)
        return self.before(key) if found is None else found

    def before(self, key):
        """What a byte held when the function was called."""
        if key >> 60 in self.given:
            size, value = self.given[key >> 60]
            i, part = divmod(key & (1 << 60) - 1, size)
            return value(i), part
        found = self.untouched.get(key)
        if found is None:
            constant = any(key in part for part in self.elf.constant)
            found = self.untouched[key] = self.elf.byte(key) if constant else (self.graph.unknown("memory that this call has not written"), 0)
        return found

    def place(self, at, size, writes):
        """The key of the first of these bytes, once it is clear that the function may use them."""
        verb = "writes" if writes else "reads"
        if isinstance(at, Address):
            area = at.area
            if area not in self.areas:
                raise Abstained(f"{verb} an address that depends on where the caller puts things")
            if area is self.stack and at.at < self.depth():
                raise Abstained(f"{verb} the stack below its stack pointer")
            if at.at > area.high - size or at.at < 0 and area is not self.stack or writes and not area.writes:
                raise Refuted(f"{verb} memory {'of an input' if 0 <= at.at < area.high else 'outside of what the caller gave it'}")
            return self.areas[area] + at.at
        at &= ALL
        if not any(o.start <= at <= o.start + o.high - size for o in self.elf.own):
            if writes or not any(at in part and at + size <= part.stop for part in self.elf.constant):
                # Symbol names explain provenance only. They grant no ownership.
                names = sorted(name for name, places in self.elf.places.items()
                               if at in places and name.isidentifier() and len(name) <= 80)
                detail = f" ({', '.join(names[:3])})" if names else ""
                raise Abstained(f"{verb} memory at {at:#x}{detail}, which is not the function's own. "
                                "Check external runtime calls and use bounded private or caller-owned scratch.")
        return at

    def depth(self):
        """Where the part of the stack that is in use now begins."""
        at = self.x[2]
        if not isinstance(at, Address) or at.area is not self.stack or at.at < -ROOM:
            raise Abstained("the stack pointer does not point into the stack")
        return min(at.at, 0)

    def load(self, address, size, sign=True):
        """The number that ``size`` bytes hold, with or without a sign."""
        found, g, pieces = [self.byte(address + i) for i in range(size)], self.graph, []
        for at, byte in enumerate(found):
            term, part = byte if isinstance(byte, tuple) else (None, byte)
            if pieces and term is not None and pieces[-1][0] is term and pieces[-1][1] + at - pieces[-1][2] == part:
                pieces[-1][3] += 1
            elif term is None and pieces and pieces[-1][0] is None:
                pieces[-1][1] += byte << 8 * (at - pieces[-1][2])
                pieces[-1][3] += 1
            else:
                pieces.append([term, part, at, 1])
        if any(isinstance(p[0], Row) for p in pieces):
            (row, part, _, count), *more = pieces
            if more or count != row.size or part % size:
                raise Abstained("the host computes with parts of numbers of the accelerator")
            found = g.make("element", row.value, part // size)  # :func:`.rows.whole` puts the row back for the number
            return found if sign else g.low(8 * size, found)
        if any(isinstance(p[0], Address) for p in pieces):
            return pieces[0][0] if pieces[0][1:] == [0, 0, 8] else g.unknown("part of an address")
        cut, total = (g.wrap if sign else g.low), 0
        for term, part, at, count in pieces:
            piece = part if term is None else g.shr(8 * part, term) if part else term
            whole = count == size
            total = g.add(total, g.mul(1 << 8 * at, piece if term is None or whole else g.low(8 * count, piece)))
        return cut(8 * size, total)

    def result(self, n, i, size):
        """Element ``i`` of argument ``n``."""
        found = self.load(self.areas[self.pointers[n].area] + i * size, size)
        return self.graph.unknown("where the caller puts things") if isinstance(found, Address) else found

    def put(self, address, size, value):
        for i in range(size):
            self.memory[address + i] = value >> 8 * i & 255 if type(value) is int else (value, i)

    def lent(self, address, size):
        """What the accelerator reads."""
        return self.load(self.lend(address, size), size)

    def lend(self, address, size):
        """Where the accelerator reads. The host must leave these bytes alone until it has waited."""
        address = self.place(address, size, False)
        if address >> 60 not in self.given:  # nobody can write an input
            if not self.flying.isdisjoint(range(address, address + size)):
                raise Refuted("reads host memory that an earlier command may still be writing; the host must wait in between")
            self.lending.update(range(address, address + size))
        return address

    def receive(self, address, size):
        """Where the accelerator writes."""
        address = self.place(address, size, True)
        if not self.lending.isdisjoint(range(address, address + size)):
            raise Refuted("writes host memory that an earlier command may still be reading; the host must wait in between")
        self.flying.update(range(address, address + size))
        return address

    def touch(self, address, size, writes):
        if address % size:
            raise Abstained(f"{'writes' if writes else 'reads'} {size} bytes at an address that is not a multiple of {size}")
        address = self.place(address, size, writes)
        for at in range(address, address + size):
            if at in self.flying or writes and at in self.lending:
                raise Refuted(f"the host {'writes' if writes else 'reads'} memory while an accelerator command may still be using it")
        return address

    # ---- instructions ----

    def fetch(self, pc):
        found = self.code.get(pc)
        if found is None:
            if not any(pc in code for code in self.elf.code):
                raise Abstained(f"runs {pc:#x}, which is not code")
            word = sum((self.elf.byte(pc + i) or 0) << 8 * i for i in range(4))
            size = 4 if word & 3 == 3 else 2
            word = word if size == 4 else expand_compressed(word & 0xFFFF, self.machine)
            found = self.code[pc] = word and decode(word, self.machine) or SimpleNamespace(kind="command", name="", word=word or 0), size, pc
        return found

    def run(self, pc, stop, inside=False):
        """Run up to one of these places; ``inside``: go on from one of them."""
        while inside or pc not in stop:
            inside = False
            self.count += 1
            if self.count > LIMIT:
                raise Abstained(f"runs more than {LIMIT} instructions")
            inst, size, _ = self.fetch(pc)
            step = getattr(self, "do_" + inst.kind, None)
            if step is None:
                raise Abstained(f"no rule for the instruction {inst.name or hex(inst.word)}")
            to = step(inst, pc)
            pc = pc + size if to is None else to
        return pc

    def set(self, register, value):
        if register == 2:
            self.move_stack(value)
        if register:
            self.x[register] = signed(value, WORD) if type(value) is int else value

    def move_stack(self, to):
        """An interrupt may use the stack below its pointer at any time, so what the function gives back is lost."""
        before, self.x[2] = self.depth(), to
        freed = range(self.areas[self.stack] + before, self.areas[self.stack] + self.depth())
        if not (self.flying.isdisjoint(freed) and self.lending.isdisjoint(freed)):
            raise Refuted("gives back a part of the stack while an accelerator command may still be using it")
        for at in freed:
            self.memory.pop(at, None)

    def arithmetic(self, name, a, b):
        g = self.graph
        if name in BITS:
            return BITS[name](self.arithmetic, a, b)
        if isinstance(a, Address) or isinstance(b, Address):
            term = next((v for v in (a, b) if isinstance(v, Term)), None)
            found = self.about(self.places.compute, name, a, b) if term is None else None
            return g.unknown(term and g.doubt(term) or "where the caller puts things") if found is None else found
        if name in ("addw", "subw", "mulw"):
            return g.wrap(32, self.arithmetic(name[:-1], a, b))
        narrow = name[-1] == "w"
        name = name[:-1] if narrow else name
        cut, uncut = (lambda v: g.wrap(32 if narrow else WORD, v)), (lambda v: g.low(32 if narrow else WORD, v))
        if name in ("sll", "srl", "sra"):
            if not isinstance(b, int):
                raise Abstained("shifts by an amount that depends on the inputs")
            b &= 31 if narrow else 63
            return (g.wrap(32, g.mul(a, 1 << b)) if narrow else g.mul(a, 1 << b)) if name == "sll" else cut(g.shr(b, uncut(a) if name == "srl" else cut(a)))
        if name in ("div", "divu", "rem", "remu"):
            if isinstance(a, Term) or isinstance(b, Term):
                raise Abstained("divides a number that depends on the inputs")
            a, b = (cut(a), cut(b)) if name[-1] != "u" else (uncut(a), uncut(b))
            quotient = (abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)) if b else -1
            return cut(quotient if name[:3] == "div" else a - b * quotient if b else a)
        if name in ("mulh", "mulhu", "mulhsu"):
            return g.shr(WORD, g.mul((uncut if name == "mulhu" else cut)(a), (cut if name == "mulh" else uncut)(b)))
        return {"add": g.add, "sub": g.sub, "mul": g.mul, "and": g.and_, "or": g.or_, "xor": g.xor,
                "slt": lambda a, b: g.lt(cut(a), cut(b)), "sltu": lambda a, b: g.lt(uncut(a), uncut(b)),
                "min": lambda a, b: g.min(cut(a), cut(b)), "max": lambda a, b: g.max(cut(a), cut(b)),
                "minu": lambda a, b: g.min(uncut(a), uncut(b)), "maxu": lambda a, b: g.max(uncut(a), uncut(b))}[name](a, b)

    def about(self, ask, *question):
        """Ask about addresses. No argument is inside the part of the stack that is in use now."""
        self.stack.low = self.depth()
        return ask(*question)

    def do_op(self, i, pc): self.set(i.rd, self.arithmetic(i.name, self.x[i.rs1], self.x[i.rs2]))
    def do_op_imm(self, i, pc): self.set(i.rd, self.arithmetic(IMMEDIATE[i.name], self.x[i.rs1], i.imm))
    def do_lui(self, i, pc): self.set(i.rd, i.imm)
    def do_auipc(self, i, pc): self.set(i.rd, pc + i.imm)

    def do_jal(self, i, pc):
        self.link(i, pc)
        return pc + i.imm

    def link(self, i, pc):
        """A call: where it returns to is a place where the two sides of a branch inside it meet."""
        self.set(i.rd, pc + self.fetch(pc)[1])
        if i.rd == 1:
            self.returns = (*self.returns, pc + self.fetch(pc)[1])

    def do_jalr(self, i, pc):
        to = self.address(i)
        if isinstance(to, Address) and to != self.back:
            raise Abstained("jumps to an address that is not in the program")
        self.link(i, pc)
        to = RETURN if to == self.back else to & ~1
        if to == self.returns[-1]:
            self.returns = self.returns[:-1]
        return to

    def do_csr(self, i, pc):
        # The caller supplies RNE and no accepted instruction changes it.
        # fsrmi 0 writes only frm. Its rs1 field is an immediate, not a GPR.
        if i.name == "csrrwi" and i.imm == FRM and i.rs1 == RNE and self.machine.has("f"):
            self.set(i.rd, RNE)
            return
        value = self.x[i.rs1]
        if (i.name, i.imm) != ("csrrs", MSTATUS) or type(value) is not int or value & ALL & ~UNITS:
            raise Abstained("uses a control register")
        self.set(i.rd, self.graph.unknown("a control register"))

    def address(self, i):
        base = self.x[i.rs1]
        if isinstance(base, Term):
            raise Abstained(f"an address depends on {self.graph.doubt(base) or 'the inputs'}")
        return base + i.imm if isinstance(base, Address) else base + i.imm & ALL

    def do_load(self, i, pc):
        size = abs(SIZES[i.name])
        self.set(i.rd, self.load(self.touch(self.address(i), size, False), size, SIZES[i.name] > 0))

    def do_store(self, i, pc):
        size = SIZES[i.name]
        self.put(self.touch(self.address(i), size, True), size, self.x[i.rs2])

    def do_fence(self, i, pc):
        if i.name != "fence" or i.word >> 20 & 0xF33 != 0x33:
            return  # only one that orders all reads and writes waits for the accelerator
        if self.open:
            raise Abstained("waits for the accelerator on only one side of a branch")
        self.device.issue(self.count, None, {})
        self.flying.clear()
        self.lending.clear()
        self.busy = False

    def do_command(self, i, pc):
        if self.open:
            raise Abstained("a command is issued or not depending on the inputs")
        rows, places = self.design.isa["instructions"], "where the caller puts things"
        try:
            name, operands = decode_command(rows, i.word)
            row, values = next(r for r in rows if r["id"] == name), {}
            for r in row.get("register_operands", ()):
                if operands[r["enable"]["field"]] == (r["access"] == "write"):
                    raise Abstained(f"{name} {'returns a number' if r['access'] == 'write' else 'does not pass its registers'}")
                value = values[r["field"]] = self.x[operands[r["field"]]]
                if isinstance(value, Term) and r["access"] != "write":
                    raise Abstained(f"{name} takes a number that depends on {self.graph.doubt(value) or 'the inputs'}")
            form, found = decode_payload(row, {k: v & ALL if isinstance(v, int) else 0 for k, v in values.items()})
        except ValueError as error:
            raise Abstained(f"no rule for the instruction {i.word:#x}: {error}") from None
        for register in next(p for p in row["payloads"] if p["name"] == form)["registers"]:
            value, fields = values[register["register"]], register["fields"]
            if isinstance(value, Address):
                if len(fields) != 1 or fields[0]["offset"]:
                    raise Abstained(f"{name} takes a number that depends on {places}")
                found[register["register"]] = {fields[0]["name"]: value}
        self.busy = True
        try:
            self.device.issue(self.count, f"{name}.{form}", {k: v for r in found.values() for k, v in r.items()})
        except TypeError:  # an address can only be moved by a distance, so it was used as another kind of number
            raise Abstained(f"{name} uses a number that depends on {places}") from None

    # ---- floats: binary32 in registers of 64 bits, whose upper half holds ones ----

    def single(self, register):
        value = self.f[register]
        if isinstance(value, tuple):
            raise Abstained("computes with binary64")
        return value

    def do_fp_load(self, i, pc):
        size = 4 if i.name == "flw" else 8
        found = self.load(self.touch(self.address(i), size, False), size)
        if size == 8:
            node = self.graph.nodes[found.at] if isinstance(found, Term) else None
            boxed = self.boxes.get(found) if node else found if type(found) is int and found >> 32 == -1 else None
            found = ("binary64", found) if boxed is None else boxed if node else signed(found, 32)
        self.f[i.rd] = found

    boxes = {}

    def do_fp_store(self, i, pc):
        size = 4 if i.name == "fsw" else 8
        at, value = self.touch(self.address(i), size, True), self.f[i.rs2]
        if isinstance(value, tuple):
            value = value[1]
        elif size == 8:
            value = self.graph.add(self.graph.low(32, value), -1 << 32)
            self.boxes = {**self.boxes, value: self.f[i.rs2], self.graph.wrap(64, value): self.f[i.rs2]}
        self.put(at, size, value)

    def do_fp(self, i, pc):
        g, name, kind, rounding = self.graph, i.name, i.word >> 12 & 7, ROUND[(i.word >> 12 & 7) % 7 if i.word >> 12 & 7 < 5 else 0]
        if i.word >> 25 & 3:
            raise Abstained("computes with binary64")
        rounds = name[:4] == "fcvt" or name in ("fadd", "fsub", "fmul", "fdiv", "fsqrt")
        if (kind in (5, 6) if rounds else kind > {"fminmax": 1, "fcmp": 2, "fsgnj": 2}.get(name, 0)) or i.rs2 > {"fsqrt": 0, "fmv.x.f": 0, "fmv.f.x": 0, "fcvt.x.f": 3, "fcvt.f.x": 3}.get(name, 31):
            raise Abstained(f"no rule for the instruction {i.word:#x}")
        if name in ("fmv.f.x", "fcvt.f.x") and isinstance(self.x[i.rs1], Address):
            self.f[i.rd] = g.unknown("where the caller puts things")
        elif name == "fmv.f.x":
            self.f[i.rd] = g.wrap(32, self.x[i.rs1])
        elif name == "fcvt.f.x":
            if rounding != "rne":
                raise Abstained(f"rounds {rounding}")
            bits = 32 if i.rs2 < 2 else 64
            self.f[i.rd] = g.call("from", (g.low if i.rs2 & 1 else g.wrap)(bits, self.x[i.rs1]))
        elif name == "fmv.x.f" and not kind:
            self.set(i.rd, self.single(i.rs1))
        elif name == "fcvt.x.f" and rounding != "rmm":
            self.set(i.rd, g.call(f"to.{'u' if i.rs2 & 1 else 'i'}{32 if i.rs2 < 2 else 64}.{rounding}", self.single(i.rs1)))
        elif name == "fcmp":
            self.set(i.rd, g.test(("le", "lt", "eq")[kind], self.single(i.rs1), self.single(i.rs2)))
        elif name == "fsgnj":
            a, b = self.single(i.rs1), self.single(i.rs2)
            sign = g.lt(b, 0) if kind == 0 else g.lt(-1, b) if kind == 1 else g.eq(g.eq(g.lt(a, 0), g.lt(b, 0)), 0)
            self.f[i.rd] = g.sub(g.low(31, a), g.mul(1 << 31, sign))
        elif name in ("fadd", "fsub", "fmul", "fdiv", "fminmax", "fsqrt"):
            if name != "fminmax" and rounding != "rne":
                raise Abstained(f"rounds {rounding}")
            op = ("min", "max")[kind] if name == "fminmax" else name[1:]
            self.f[i.rd] = g.call(op, *(self.single(r) for r in (i.rs1, i.rs2)[:1 if op == "sqrt" else 2]))
        else:
            raise Abstained(f"no rule for the instruction {name}")

    # ---- branches ----

    def do_branch(self, i, pc):
        a, b, g = self.x[i.rs1], self.x[i.rs2], self.graph
        less, equal = "sltu" if i.name[-1] == "u" else "slt", i.name in ("beq", "bne")
        if isinstance(a, Address) or isinstance(b, Address):
            test = self.arithmetic("equal" if equal else less, a, b)
        else:
            test = g.eq(g.wrap(WORD, a), g.wrap(WORD, b)) if equal else self.arithmetic(less, a, b)
        if isinstance(test, int):
            return pc + i.imm if bool(test) == (i.name[:3] in ("beq", "blt")) else None
        sides = (pc + i.imm, pc + self.fetch(pc)[1])
        taken, other = sides if i.name[:3] in ("beq", "blt") else sides[::-1]
        return self.both(test, taken, other, pc)

    def both(self, test, yes, no, pc):
        """Run what follows when the test holds and when it does not, up to the place where both meet: after
        the branch, or back at a branch that is still open, when both sides go on to the next round of a loop."""
        if self.open.count(pc) == ROUNDS:
            raise Abstained("a loop runs a number of times that depends on the inputs")
        end = self.joins.get(pc) or self.joins.setdefault(pc, self.join(pc, yes, no))
        end = self.returns[-1] if end == RETURN else end
        self.open.append(pc)
        memory, outer = self.memory, self.memory.old
        memory.old = old = {}
        places, sides, wrote, now = [yes, no], [(list(self.x), list(self.f), self.returns), (self.x, self.f, self.returns)], [{}, {}], []

        def go(side, inside=False):
            if now and now[-1] != side:  # the memory is what the other side made of it
                wrote[1 - side] = {at: memory.get(at) for at in old}
                memory.put_back((at, wrote[side].get(at, before)) for at, before in old.items())
            now.append(side)
            self.x, self.f, self.returns = sides[side]
            try:
                places[side] = self.run(places[side], {end, *self.open}, inside)
            except Refuted as error:
                raise Abstained(f"{error}. This is after a branch that perhaps no input takes") from None
            sides[side] = self.x, self.f, self.returns

        go(0)
        go(1)
        while places[0] != places[1]:  # at least one of them is at a branch that is still open
            go(int(places[0] == end), inside=True)
        self.open.pop()
        memory.old, wrote[now[-1]] = outer, {at: memory.get(at) for at in old}
        after, (self.x, self.f, self.returns), g = *sides, self.graph
        for mine, theirs in ((self.x, after[0]), (self.f, after[1])):
            for i, (a, b) in enumerate(zip(theirs, mine)):
                if a is not b and a != b:
                    kinds = type(a), type(b)
                    mine[i] = (("binary64", g.unknown("one of two binary64 numbers")) if tuple in kinds
                               else g.unknown("one of two addresses") if Address in kinds else g.ite(test, a, b))
        for at, before in old.items():
            if outer is not None:
                outer.setdefault(at, before)
            a, b = (side.get(at, before) for side in wrote)
            if a is b or (a := self.before(at) if a is None else a) == (b := self.before(at) if b is None else b):
                continue
            (s, p), (t, q) = (v if isinstance(v, tuple) else (v, None) for v in (a, b))
            if {Address, Row} & {type(s), type(t)}:
                found = g.unknown("one of two addresses or rows"), 0
            elif None not in (p, q) and p == q:
                found = g.ite(test, s, t), p
            else:
                found = g.ite(test, *(v if r is None else g.low(8, g.shr(8 * r, v) if r else v) for v, r in ((s, p), (t, q)))), 0
            memory.put_back([(at, found)])
        return places[0]

    def join(self, pc, yes, no):
        """The first instruction that every way from both sides goes through inside this function, or RETURN."""
        follow, todo = {}, [yes, no]
        while todo and len(follow) < JOIN:
            at = todo.pop(0)
            if at in follow or at == RETURN:
                continue
            i, size, _ = self.fetch(at)
            if i.kind == "branch":
                follow[at] = [at + size, at + i.imm]
            elif i.kind == "jal" and i.rd == 0:
                follow[at] = [at + i.imm]
            elif i.kind == "jalr" and i.rd == 0:
                follow[at] = [RETURN]
            else:
                follow[at] = [at + size]
            todo += follow[at]
        after = {at: None for at in follow}  # None: every instruction
        order, changed = sorted(follow, reverse=True), True
        while changed:
            changed = False
            for at in order:
                sets = [{RETURN} if n == RETURN else after.get(n, set()) for n in follow[at]]
                known = [s for s in sets if s is not None]
                new = None if not known else {at} | set.intersection(*known)
                if new != after[at]:
                    after[at], changed = new, True
        common = (after[yes] or set()) & (after[no] or set())
        if not common:
            raise Abstained("a branch that depends on the inputs has two sides that do not meet soon")
        return max(common, key=lambda at: len(after.get(at) or ()))


def runs(elf, design, arguments, graph, function="forward", device=Device):
    """Run a function that takes pointers. ``arguments`` = [(name, element bytes, count, element -> term, or None)].

    Returns the :class:`Host` afterwards, once for each answer to the questions about its surroundings. The function is
    right if it is right in all of them."""
    if elf.symbol(function) is None:
        raise Abstained(f"the binary does not have exactly one function {function}")
    todo, done = [{}], []
    while todo:
        answers = todo.pop()
        try:
            done.append(once(elf, design, arguments, graph, function, answers, device))
        except Question as question:
            asked, possible = question.args
            todo += [{**answers, asked: answer} for answer in possible]
        if len(todo) + len(done) > ANSWERS:
            raise Abstained("depends in too many ways on where the caller puts things")
    return done


def once(elf, design, arguments, graph, function, answers, device):
    """:func:`run` in the surroundings that these answers describe."""
    host = Host(elf, design, graph, Places(answers, elf.own), device)
    line = {"unit": LINE, "rest": answers["line"]} if "line" in answers else {"unit": 16}
    host.stack = Area("stack", 8 * max(len(arguments) - 8, 0), writes=True, **line)
    host.x[2], host.back = host.add(host.stack), host.add(Area("return", 2, unit=2))
    host.x[1], gp, pointers = host.back, elf.symbol("__global_pointer$"), host.pointers
    host.x[3] = host.x[3] if gp is None else gp
    for n, (_, size, count, value) in enumerate(arguments):
        pointers.append(host.add(Area(n, size * count, LINE, writes=value is None)))
        if value:
            host.given[host.areas[pointers[n].area] >> 60] = size, value
        if n < 8:
            host.x[10 + n] = pointers[n]
        else:
            host.put(host.areas[host.stack] + 8 * (n - 8), 8, pointers[n])
    kept = lambda: [host.x[r] for r in KEPT] + [host.f[r] for r in KEPT_FLOATS]  # noqa: E731
    before = kept()
    host.run(elf.symbol(function), {RETURN})
    if host.busy:
        raise Refuted(f"{function}() returns while an accelerator command may still be running; it must wait first")
    if before != kept():
        raise Refuted(f"{function}() does not restore a register that its caller still uses")
    return host
