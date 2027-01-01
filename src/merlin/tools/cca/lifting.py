"""Lift accelerator commands and their operands from machine code.

A program runs on the scalar machine of ``riscv.py`` from an entry symbol. Words the scalar
machine does not execute are classified against the command catalog extracted from the RTL
(``merlin circt``): the catalog's patterns are placed in the instruction word, and the most
specific named pattern wins. Each command records the values of its register operands, the
writes that produced them, its operand fields (each linked to the RTL slices that read those
bits), and the loops it sits in. Execution stops at a return from the entry, a halt, a branch
on an unknown value, or the step budget, and the stop reason is part of the result.

A command the target declares as writing memory makes the bytes it may have written unknown
(``effects.py``), so a later branch on them stops instead of following a path the program never
took. A declared assumption replaces that stop with a direction (or, for an indirect jump through
an unknown register, a target), for every execution of the instruction or for one; a recorded
execution path (``ExecutedPath``, such as an oracle's trace) supplies the rest. Every assumption
used is part of the result, with where it came from.

A relocatable object (a compiler's ``forward.o``) is placed and relocated first (``objects.py``)
and lifted from a chosen entry, its pointer arguments bound to buffers. A call to a function the
object does not define runs as its C semantics when the lift summarises it (``memset``,
``memcpy``, ``memmove``), is skipped or stops as the target says, and otherwise stops the lift.

A hardware loop (``hardware_loops``) is a command the accelerator unrolls into primitive commands
from configuration that earlier commands set. The RTL keeps that configuration in ``slots`` banks
and launches loops into them in turn, so each configuration command fills the bank the next launch
uses. Values the RTL clears when a loop retires (``resets``) return to their reset value in that
bank after each launch. A launch is recorded as a loop operation: its configuration and the pc of
each command that set it, the declared shape, addresses and strides, the bytes it writes and reads,
the primitive commands it unrolls into, and which values are unknown or never configured.
"""

from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from string import ascii_letters

from merlin.common.text import identifier
from merlin.contracts.hardware.bank_ports import BankPort
from merlin.contracts.isa.command_binding import (
    CommandBindingError as LiftError,
    HardwareLoop as HardwareLoop,
    Layout,
    Pattern,
    Target,
    _bank_names as _bank_names,
    _hardware_loops as _hardware_loops,
    _spec_layout as _spec_layout,
    load_command_binding as load_target,
)
from merlin.contracts.isa.effect_memory import WriteCursors
from merlin.contracts.isa.encoding import padding_error
from merlin.contracts.isa.live_settings import LiveSettings
from merlin.contracts.isa.plane_history import PlaneHistory
from merlin.contracts.isa.transitions import channel_rings
from merlin.contracts.isa.execution import (
    loop_env as _loop_env, loop_operation as _loop_operation, remember as _remember, resolve_product,
)
from merlin.tools.cca.bank_timing import ScalarAccesses, bank_timing
from merlin.tools.cca.branch_constraints import BranchConstraints
from merlin.tools.cca.effects import write_note
from merlin.tools.cca.loops import natural_loops
from merlin.tools.cca.riscv import (
    CALLER_SAVED,
    FP_CALLER_SAVED,
    REG_NAMES,
    Machine,
    State,
    Step,
    decode,
    execute,
    expand_compressed,
    field_of,
    text,
    written_registers,
)

SCHEMA = "merlin.cca_lift"
RETURN_SENTINEL = 0xFFFF_FFF0


# ---- programs ---------------------------------------------------------------------------------

@dataclass
class Program:
    path: str
    sha256: str
    kind: str  # "elf", "object" (relocatable, placed by ``objects.py``) or "words"
    segments: list  # (base, bytes, label)
    symbols: dict  # name -> address
    words: list | None = None  # one 32-bit instruction per line
    lines: dict = field(default_factory=dict)  # pc -> (source file:line, text)
    code: list = field(default_factory=list)  # (first, end) of each executable section
    externals: dict = field(default_factory=dict)  # address -> a symbol the object uses but does not define
    placement: dict = field(default_factory=dict)  # section -> address an object's section was placed at
    relocations: dict = field(default_factory=dict)  # "applied"/"skipped" -> relocation name -> count

    def symbol_at(self, address: int) -> str | None:
        return next((n for n, a in self.symbols.items() if a == address), None)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_elf(path: Path, place: dict[str, int] | None = None, *, object_base: int = 0) -> Program:
    """A linked executable as its loadable segments, or a relocatable object placed (``objects.py``).

    For objects, allocation starts at ``object_base`` (zero for a platform-independent lift).
    ``place`` overrides individual section addresses. A linked executable supplies its own addresses.
    """
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[5] != 1:
        raise LiftError(f"{path}: not a little-endian ELF file")
    is64 = data[4] == 2
    if struct.unpack_from("<H", data, 16)[0] == 1:  # ET_REL
        from merlin.tools.cca.objects import ObjectError, load_object

        try:
            return load_object(path, data, place, object_base=object_base)
        except ObjectError as error:
            raise LiftError(str(error)) from None
    if place:
        raise LiftError(f"{path}: a linked executable is already placed; place applies to relocatable objects")
    hdr = struct.unpack_from("<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH", data)
    phoff, shoff, phentsize, phnum, shentsize, shnum = hdr[5], hdr[6], hdr[9], hdr[10], hdr[11], hdr[12]
    segments = []
    for i in range(phnum):
        off = phoff + i * phentsize
        if is64:
            p_type, _, p_offset, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack_from("<IIQQQQQQ", data, off)
        else:
            p_type, p_offset, p_vaddr, _, p_filesz, p_memsz, _, _ = struct.unpack_from("<IIIIIIII", data, off)
        if p_type == 1:  # PT_LOAD
            body = bytearray(data[p_offset : p_offset + p_filesz]) + bytearray(p_memsz - p_filesz)
            segments.append((p_vaddr, body, f"segment@0x{p_vaddr:x}"))
    sections, code = [], []
    for i in range(shnum):
        off = shoff + i * shentsize
        if is64:
            _, sh_type, flags, addr, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        else:
            _, sh_type, flags, addr, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIIIIIIIII", data, off)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))
        if flags & 0x6 == 0x6 and sh_size:  # SHF_ALLOC | SHF_EXECINSTR
            code.append((addr, addr + sh_size))
    symbols = {}
    for sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type != 2:  # SHT_SYMTAB
            continue
        strtab = sections[sh_link]
        for k in range(sh_size // sh_entsize):
            off = sh_offset + k * sh_entsize
            if is64:
                name, info, _, _, value, _ = struct.unpack_from("<IBBHQQ", data, off)
            else:
                name, value, _, info, _, _ = struct.unpack_from("<IIIBBH", data, off)
            if name and (info & 0xF) in (0, 1, 2):
                start = strtab[1] + name
                symbols[data[start : data.index(b"\0", start)].decode()] = value
    return Program(str(path), _sha256(data), "elf", segments, symbols, code=sorted(code))


def _li_words(source: str) -> tuple[int, ...] | None:
    """The one- or two-word RISC-V expansion of a literal load."""
    fields = source.lower().replace(",", " ").split()
    if len(fields) != 3 or fields[0] != "li" or not fields[1].startswith("x") or not fields[1][1:].isdecimal():
        return None
    rd = int(fields[1][1:])
    if rd >= 32:
        return None
    try:
        value = int(fields[2], 0) & 0xffffffff
    except ValueError:
        return None
    value -= (value >> 31) << 32
    low = (value & 0xfff) - ((value >> 11) & 1) * 0x1000
    if -2048 <= value <= 2047:
        return ((low & 0xfff) << 20 | rd << 7 | 0x13,)
    upper = ((value - low) & 0xfffff000) | rd << 7 | 0x37
    return (upper, (low & 0xfff) << 20 | rd << 15 | rd << 7 | 0x13) if low else (upper,)


def load_words(path: Path, source: Path | None = None) -> Program:
    """Load hex and index source labels by instruction until the target selects the PC unit."""
    raw = Path(path).read_text()
    words = [int(line.strip(), 16) for line in raw.splitlines() if line.strip()]
    program = Program(str(path), _sha256(raw.encode()), "words", [], {}, words)
    if source is not None:
        rows, symbols = [], {}
        valid = True
        for number, line in enumerate(Path(source).read_text().splitlines(), 1):
            code = line.split("#")[0].split("//")[0].strip()
            if not code:
                continue
            if code.endswith(":") and identifier(code[:-1], first=ascii_letters + "_."):
                symbols[code[:-1]] = len(rows)
                continue
            expansion = _li_words(code)
            size = len(expansion) if expansion else 1
            if expansion and tuple(words[len(rows):len(rows) + size]) != expansion:
                valid = False
            rows.extend([(f"{source}:{number}", code)] * size)
        if valid and len(rows) == len(words):
            program.lines = dict(enumerate(rows))
            program.symbols = symbols
    return program


# ---- control-flow decisions -------------------------------------------------------------------

@dataclass
class ExecutedPath:
    """Where one execution's branches and indirect jumps went, execution by execution.

    ``branches`` holds one byte per execution of a branch (1 when it was taken), ``jumps`` the
    target of each execution of an indirect jump. Executions count from the entry, leaving out the
    calls the lift skips, so the n-th execution here is the n-th the lift reaches on the same path.
    """

    branches: dict[int, bytearray] = field(default_factory=dict)
    jumps: dict[int, list[int]] = field(default_factory=dict)
    source: str = "trace"


def _ranges(visits: list[int]) -> list[list[int]]:
    out = []
    for v in visits:
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


class Decisions:
    """The directions and targets a lift follows where the values deciding them are unknown.

    ``branches`` maps a branch's pc, or ``(pc, visit)`` for its visit-th execution (from 1), to
    whether it is taken; ``jumps`` maps an indirect jump's pc, or ``(pc, visit)``, to its target.
    A given decision for the visit wins over one for every visit; ``path`` decides the rest, as the
    execution it was recorded from went. Every decision taken is kept for the result: the lift
    follows nothing it does not report.
    """

    def __init__(self, branches: dict | None = None, jumps: dict | None = None, path: ExecutedPath | None = None,
                 *, count_visits=False):
        self.given = {"branch direction": dict(branches or {}), "jump target": dict(jumps or {})}
        self.path = path
        self.counting = count_visits or path is not None or any(isinstance(k, tuple) for d in self.given.values() for k in d)
        self.visits: dict[int, int] = defaultdict(int)
        self.used: dict[tuple, list] = {}  # (kind, pc, value, source, per visit) -> [times applied, visits]
        for kind, given in self.given.items():
            for key, value in given.items():
                if not isinstance(key, tuple):
                    self.used[(kind, key, value, "given", False)] = [0, []]

    def visit(self, pc: int) -> int:
        """Count one more execution of the transfer at ``pc``; its number, or 0 when nothing is per visit."""
        if not self.counting:
            return 0
        self.visits[pc] += 1
        return self.visits[pc]

    def _executed(self, kind: str, pc: int, visit: int):
        if self.path is None or not visit:
            return None
        rows = self.path.branches.get(pc) if kind == "branch direction" else self.path.jumps.get(pc)
        if rows is None or visit > len(rows):
            return None
        return bool(rows[visit - 1]) if kind == "branch direction" else rows[visit - 1]

    def decide(self, kind: str, pc: int, visit: int):
        """The direction (``branch direction``) or target (``jump target``) to follow, or ``None``."""
        given = self.given[kind]
        if visit and (pc, visit) in given:
            value, key = given[(pc, visit)], (kind, pc, given[(pc, visit)], "given", True)
        elif pc in given:
            value, key = given[pc], (kind, pc, given[pc], "given", False)
        else:
            value = self._executed(kind, pc, visit)
            if value is None:
                return None
            key = (kind, pc, value, self.path.source, True)
        row = self.used.setdefault(key, [0, []])
        row[0] += 1
        if key[4]:
            row[1].append(visit)
        return value

    def departure(self, pc: int, visit: int, inst, nxt: int, to: int, unit: str) -> str | None:
        """Why a transfer the lift computed leaves the recorded path, or ``None`` when it follows it."""
        kind = "branch direction" if inst.kind == "branch" else "jump target"
        went = self._executed(kind, pc, visit)
        if went is None:
            return None
        if kind == "branch direction":
            went = pc + (inst.imm if unit == "byte" else inst.imm >> 1) if went else nxt
        if went == to:
            return None
        return f"execution {visit} went to 0x{to:x}; in the {self.path.source} it went to 0x{went:x}"

    def rows(self, texts: dict) -> list[dict]:
        out = []
        for (kind, pc, value, source, per_visit), (applied, visits) in sorted(
                self.used.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][3], kv[0][4], kv[0][2])):
            row = {"kind": kind, "pc": pc, "text": texts.get(pc),
                   **({"taken": value} if kind == "branch direction" else {"target": value})}
            if per_visit:
                row["visits"] = _ranges(visits)
            out.append({**row, "applied": applied, "from": source})
        return out


# ---- lifting ----------------------------------------------------------------------------------

class Stats:
    """Values one operand or field took over every execution of a command site."""

    LIMIT = 16

    def __init__(self):
        self.count, self.unknown, self.first, self.last = 0, 0, None, None
        self.low = self.high = self.step = None
        self.values: set | None = set()
        self.progression = True

    def add(self, value) -> None:
        self.count += 1
        if value is None:
            self.unknown += 1
            self.progression = False
            return
        if self.last is not None and self.progression:
            step = value - self.last
            if self.step is None:
                self.step = step
            elif step != self.step:
                self.progression = False
        if self.first is None:
            self.first = value
        self.last = value
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)
        if self.values is not None:
            self.values.add(value)
            if len(self.values) > self.LIMIT:
                self.values = None

    def to_json(self) -> dict:
        out = {"count": self.count, "unknown": self.unknown, "min": self.low, "max": self.high,
               "first": self.first, "last": self.last}
        if self.values is not None:
            out["values"] = sorted(self.values)
        else:
            out["distinct"] = f"more than {self.LIMIT}"
        if self.progression and self.step and self.count > 2:
            out["step"] = self.step
        return out


def _fetch(program: Program, machine: Machine, pc: int, state: State):
    if program.kind == "words":
        index, offset = divmod(pc, machine.word_step)
        if offset or not 0 <= index < len(program.words):
            return None, 0
        return program.words[index], 4
    lo, _ = state.read_byte(pc)
    hi, _ = state.read_byte(pc + 1)
    if lo is None or hi is None:
        return None, 0
    half = lo | (hi << 8)
    if half & 3 != 3:
        return half, 2
    b2, _ = state.read_byte(pc + 2)
    b3, _ = state.read_byte(pc + 3)
    return (half | (b2 << 16) | (b3 << 24), 4) if b2 is not None and b3 is not None else (None, 0)


def _chain(state: State, roots, limit: int = 40) -> list[int]:
    """Write ids reachable backwards from ``roots``, nearest first."""
    seen, order, todo = set(), [], [r for r in roots if r]
    while todo and len(order) < limit:
        wid = todo.pop(0)
        if wid in seen or wid not in state.log:
            continue
        seen.add(wid)
        order.append(wid)
        todo.extend(state.log[wid].sources)
    return order


def _origins(state: State, roots) -> list[str]:
    """Why the values behind ``roots`` are unknown: the notes of the unknown writes no other write produced.

    Only unknown values are followed back, so known inputs (and the program image) are not origins.
    """
    seen, notes, todo = set(), set(), [r for r in roots if r]
    while todo:
        wid = todo.pop()
        w = state.log.get(wid)
        if wid in seen or w is None or w.value is not None:
            continue
        seen.add(wid)
        if not w.sources and not w.note.startswith("initial contents of"):
            notes.add(w.note or "unknown")
        todo.extend(w.sources)
    return sorted(notes)


def rtl_slices(target: Target, name: str, source: str, low: int, width: int) -> list[dict]:
    """RTL operand slices reading bits inside a field of command ``name``, the exact range first, then the widest.

    A whole-register field arrives on its own RTL port when the design names one; otherwise the
    RTL reads the register's index bits from the instruction word.
    """
    registers = target.layouts.get(name, Layout()).registers
    if source not in target.sources and source in registers and "word" in target.sources:
        source, (low, width) = "word", registers[source][:2]
    port = target.sources.get(source)
    inside = [s for s in target.slices.get(port, ()) if low <= s["low"] and s["low"] + s["width"] <= low + width]
    return sorted(inside, key=lambda s: (s["low"] != low or s["width"] != width, -s["width"], s["low"]))


def _clobbers(program: Program, state: State, entry: int) -> tuple[set[int], set[int]]:
    """Caller-saved registers a call to ``entry`` may change, from its reachable code.

    The scan follows branches, jumps and nested calls and stops at returns. Callee-saved registers
    are restored by the callee under the calling convention. An indirect jump or an unreadable word
    makes every caller-saved register a possible result.
    """
    m = state.machine
    everything = (set(CALLER_SAVED), set(FP_CALLER_SAVED))
    regs, fregs, seen, todo = {1}, set(), set(), [entry]
    while todo:
        pc = todo.pop()
        if pc in seen:
            continue
        seen.add(pc)
        word, size = _fetch(program, m, pc, state)
        full = None if word is None else (word if size == 4 else expand_compressed(word, m))
        inst = decode(full, m) if full is not None else None
        if inst is None:
            return everything
        nxt = pc + (size if m.pc_unit == "byte" else 1)
        written, fwritten = written_registers(inst)
        regs |= written
        fregs |= fwritten
        offset = inst.imm if m.pc_unit == "byte" else inst.imm >> 1
        if inst.kind == "jal":
            todo += [pc + offset, nxt] if inst.rd else [pc + offset]
        elif inst.kind == "jalr":
            if not (inst.rd == 0 and inst.rs1 == 1 and inst.imm == 0):
                return everything
        elif inst.kind == "branch":
            todo += [nxt, pc + offset]
        elif not (inst.kind == "system" and inst.name in ("ecall", "ebreak")):
            todo.append(nxt)
    return regs & set(CALLER_SAVED), fregs & set(FP_CALLER_SAVED)


def _entry_pc(program: Program, entry) -> int:
    if isinstance(entry, int):
        return entry
    name = entry or ("main" if program.kind != "words" else None)
    if name is None:
        return 0
    if program.kind == "object" and entry is None and name not in program.symbols:
        raise LiftError(f"{program.path}: an object has no main; pass the entry symbol")
    if name not in program.symbols:
        raise LiftError(f"entry symbol {name!r} not in {program.path}")
    return program.symbols[name]


def lift(program: Program, target: Target, *, entry: str | int | None = None, registers: dict | None = None,
         budget: int = 1_000_000_000, objdump: dict | None = None, max_events: int = 5_000,
         assume_branches: dict | None = None, assume_jumps: dict | None = None,
         path: ExecutedPath | None = None, buffers: dict | None = None, explore_branches: bool = False,
         write_cursors_at_origin: bool = False) -> dict:
    """Run ``program`` from ``entry`` and return its commands, loops and operand provenance.

    ``buffers`` maps an argument register to ``(name, bytes, address or None)``: a buffer of unknown
    contents, at the address given or one the lift chooses above the stack, whose address the
    register holds, such as an input or output pointer of a compiled function.

    ``assume_branches`` maps a branch's pc, or ``(pc, visit)`` for its visit-th execution, to the
    direction (taken or not) to follow when its operands are unknown; ``assume_jumps`` likewise gives
    the target of an indirect jump through an unknown register. ``path`` decides the rest as one
    execution went (:class:`Decisions`), and the lift stops where a transfer it computes leaves that
    path. A branch with known operands runs as computed.

    ``explore_branches`` relates comparisons of unchanged or copied values across assumed branches.
    ``write_cursors_at_origin`` supplies the initial position of all streaming writers. A possible
    advance consumes that fact until the program explicitly resets the corresponding cursor.
    """
    if type(max_events) is not int or max_events < 0:
        raise ValueError("max_events must be a nonnegative integer")
    m = target.machine
    if program.kind == "words" and m.word_step != 1:
        program = replace(program, symbols={k: i * m.word_step for k, i in program.symbols.items()},
                          lines={i * m.word_step: line for i, line in program.lines.items()})
    state = State(m, regs=[0] * 32 if m.reset_zero else [0] + [None] * 31, reg_ids=[0] * 32,
                  image=program.segments, reg_identities=list(range(32)) if explore_branches else None)
    stack_top = None

    def setup(reg: int, value: int, why: str, relative: bool = False) -> None:
        state.set_reg(reg, value, state.new_write(0, (), value, why, relative))
        state.pinned.add(state.reg_ids[reg])

    if program.kind != "words":
        top = max((b + len(d) for b, d, _ in program.segments), default=0)
        stack_top = (top + (1 << 20) + 0xFFF) & ~0xFFF
        setup(2, stack_top, "initial stack pointer (chosen by the lift)", relative=True)
        if "__global_pointer$" in program.symbols:
            setup(3, program.symbols["__global_pointer$"], "__global_pointer$")
        setup(1, RETURN_SENTINEL, "return address of the entry")
    for name, value in (registers or {}).items():
        setup(_reg_index(name), value, f"given {name} = 0x{value:x}")
    placed = _place_buffers(buffers or {}, (stack_top or 0x1000_0000) + 0x10000, program)
    for reg, row in placed.items():
        setup(_reg_index(reg), row["address"], f"buffer {row['name']} ({row['bytes']} bytes at 0x{row['address']:x})")
    pc = entry_pc = _entry_pc(program, entry)
    called = {**program.externals, **{a: n for n, a in program.symbols.items()}}
    skip = {a: n for a, n in called.items() if n in target.skip_calls}
    stops = {a: n for a, n in called.items() if n in target.stop_calls}
    external_calls: dict[str, int] = {}

    decoded: dict[int, tuple] = {}  # pc -> (word, size, inst, text)
    edges: dict[tuple[int, int], int] = defaultdict(int)
    calls: dict[int, tuple[int, int]] = {}  # call site -> (resume address, calls)
    callees: dict[int, int] = defaultdict(int)  # function entry -> times entered
    events, sites, skipped, clobbers = [], {}, {}, {}
    linear = True
    scalar = None
    if target.timing_isa and program.kind == "words":
        scalar = ScalarAccesses(BankPort.read(target.spec["semantics"]["bank_port"]))
    steps, stop, slot = 0, None, None  # slot: the redirect waiting for its delay slot
    decisions = Decisions(assume_branches, assume_jumps, path, count_visits=explore_branches)
    predicates = BranchConstraints() if explore_branches else None
    implications = []
    latest: dict[str, int | None] = {}  # "<command>.<field>" -> its value at the command's last execution
    planes = PlaneHistory(target.plane_program) if target.plane_program else None
    latest_relative: set[str] = set()  # those of them computed from the chosen stack pointer
    lost_controller_state = False
    semantics = (target.spec or {}).get("semantics", {})
    controllers = semantics.get("controllers", {})
    rings = channel_rings(controllers)
    settings = LiveSettings(controllers, semantics.get("forms", {}))
    cursors = WriteCursors(target.memory_writes, at_origin=write_cursors_at_origin)
    initial_cursors = sorted(cursors.ready)
    positions = {n: {} for n in target.hardware_loops}
    launches = {n: 0 for n in target.hardware_loops}  # hardware loop -> launches so far
    banks = {n: [{"values": dict(hl.resets), "relative": set(), "pcs": {}} for _ in range(hl.slots)]
             for n, hl in target.hardware_loops.items()}
    configures = {c: n for n, hl in target.hardware_loops.items() for c in hl.configured_by}
    operations = []  # hardware loop launches, as loop operations
    outside: dict[tuple[int, str], dict] = {}  # (pc, field) -> a local row outside its memory
    written = {"commands": 0, "bytes": 0, "unbounded": 0}
    host_writes = []
    while stop is None:
        if pc == RETURN_SENTINEL:
            stop = {"reason": "returned from the entry", "pc": pc}
            break
        if steps >= budget:
            stop = {"reason": f"step budget of {budget} instructions reached", "pc": pc}
            break
        if pc in program.externals:  # a function the object uses but does not define
            name = program.externals[pc]
            why = _summarise(name, state, pc, program)
            if why is not None:
                stop = {"reason": why, "pc": pc}
                break
            external_calls[name] = external_calls.get(name, 0) + 1
            if target.effects:
                host_writes = [{"pc": pc, "unknown": f"summarized call to {name}"}]
            steps += 1
            pc = state.regs[1]
            continue
        cached = decoded.get(pc)
        if cached is None:
            word, size = _fetch(program, m, pc, state)
            if word is None:
                end = program.kind == "words" and pc == len(program.words) * m.word_step
                stop = {"reason": "ran past the last instruction" if end else "the program counter left the program",
                        "pc": pc}
                break
            full = word if size == 4 else expand_compressed(word, m)
            inst = decode(full, m) if full is not None else None
            if inst is not None and size == 2:
                inst = replace(inst, size=2)
            line = (objdump or {}).get(pc) or program.lines.get(pc, (None, None))[1]
            cached = decoded[pc] = (word, size, inst, line or (text(inst, m) if inst else f".word 0x{word:08x}"))
        word, size, inst, asm = cached
        linear = linear and pc == steps
        steps += 1
        nxt = pc + (size if m.pc_unit == "byte" else 1)
        kind = None  # "call" or "ret" when this transfer leaves the function

        if inst is None or inst.kind == "fence":
            pattern = target.classify(word) if size == 4 else None
            if inst is None and pattern is None:
                stop = {"reason": f"word 0x{word:08x} is neither a scalar instruction nor a decoded command", "pc": pc}
                break
            event, values, fields, relative, form = _record(
                state, target, program, pc, word, pattern, asm, inst is not None, sites, events, max_events,
            )
            if event is not None and target.effects:
                event["host_writes_since_previous"] = host_writes
                host_writes = []
                if scalar and scalar.written:
                    event["local_writes_since_previous"] = list(scalar.written.values())
                    scalar.written.clear()
                if inst is not None:
                    event["effects"] = {"local_reads": [], "local_writes": [], "host_writes": {"ranges": []}}
            if inst is not None and m.memory_fence(word):
                settings.fence()
            if inst is None and pattern is not None:
                name = pattern.name
                if (rings or settings.enabled) and (command := target.layouts[name].spec):
                    try:
                        if command in rings:
                            rings[command].observe(command, fields)
                        if settings.isolation or command in settings.readers or command in settings.writers:
                            payload = {f["name"].split(".")[-1]: fields.get(f["name"])
                                       for f in target.layouts[name].fields if f["form"] == form
                                       and f["from"] not in relative}
                            settings.observe(command, form, payload)
                    except ValueError as error:
                        if event is not None:
                            event["effects"] = {"unknown": str(error)}
                        stop = {"pc": pc, "reason": str(error)}
                        break
                env = {**target.constants, **latest, **{r: v[0] for r, v in values.items()}, **fields}
                relative |= latest_relative
                hl = target.hardware_loops.get(name)
                # An opaque controller can overwrite persistent configuration,
                # including the selector of a bank of launch parameters.
                opaque = target.roles.get(name) == "unsupported"
                if opaque:
                    lost_controller_state = True
                    latest.clear()
                    latest_relative.clear()
                if hl is not None and lost_controller_state:
                    stop = {"pc": pc, "reason": "controller slot is unknown after an unsupported command"}
                    break
                if hl is not None or name in configures or target.roles.get(name) == "config":
                    problem = target.layouts[name].setting_error(form, fields, relative)
                    if problem:
                        stop = {"pc": pc, "reason": f"{name}: {problem}"}
                        break
                if hl is not None and hl.progress is not None:
                    guard = hl.progress
                    live = guard({k: fields.get(k) for k in guard.names if k not in relative})
                    if live != 1:
                        why = "launch cannot start" if live == 0 else "indeterminate launch progress"
                        stop = {"pc": pc, "reason": f"{name}: {why} ({guard.text})"}
                        break
                if hl is not None:
                    in_slot = launches[name] % hl.slots
                    bank = banks[name][in_slot]
                    env, relative = _loop_env(hl, bank, env, relative)
                    if hl.requires:
                        sampled = {key: env.get(key) for key in hl.requires.names if key not in relative}
                        if hl.requires(sampled) != 1:
                            stop = {"pc": pc, "reason": f"{name}: slot {in_slot} does not establish {hl.requires.text}"}
                            break
                if target.local is not None:
                    local, bad = target.local.decode(fields)
                    for field_name, memory in bad:
                        row = outside.setdefault((pc, field_name), {
                            "pc": pc, "command": name, "field": field_name, "memory": memory.name,
                            "message": f"{field_name} names a row outside the {memory.name} ({memory.rows} rows)",
                            "count": 0, "values": []})
                        row["count"] += 1
                        if len(row["values"]) < Stats.LIMIT and fields[field_name] not in row["values"]:
                            row["values"].append(fields[field_name])
                    if event is not None and local:
                        event["local"] = local
                cursors.observe(name, fields, relative, opaque=opaque)
                footprint = target.memory_writes.get(name)
                effect = read = None
                if footprint is not None:
                    effect = footprint.evaluate(env, (1 << (target.host_address_bits or m.xlen)) - 1, cursors=cursors)
                    keep = _kept(program, state, stack_top) if "unbounded" in effect else []
                    effect = _shown(effect, relative & footprint.names, stack_top)
                    host_only = scalar and name in target.effects and target.effects[name].host_write
                    if not host_only and ("unbounded" in effect or effect["ranges"]):
                        wid = state.new_write(pc, (), None, write_note(name, effect, keep))
                        if "unbounded" in effect:
                            state.memory.forget(keep, wid)
                            written["unbounded"] += 1
                        else:
                            ranges = effect.get("absolute", effect["ranges"])
                            state.forget_bytes(ranges, wid)
                            written["bytes"] += sum(hi - lo for lo, hi in ranges)
                        written["commands"] += 1
                    effect.pop("absolute", None)
                    if event is not None:
                        event["memory"] = effect
                if name in target.memory_reads:
                    footprint = target.memory_reads[name]
                    read = _shown(footprint.evaluate(env, (1 << (target.host_address_bits or m.xlen)) - 1),
                                  relative & footprint.names, stack_top)
                    read.pop("absolute", None)
                    if event is not None:
                        event["reads"] = read
                if target.effects and (event is not None or scalar):
                    declared = target.effects.get(name)
                    effects = (declared.evaluate(env, relative, read, effect) if declared is not None
                               else {"unknown": f"{name} has no declared effects"})
                    if event is not None:
                        event["effects"] = effects
                    if scalar:
                        if "unknown" in effects and declared and (declared.issues or declared.completes):
                            stop = {"pc": pc, "reason": f"{name}: {effects['unknown']}"}
                            break
                        scalar.observe(effects)
                if hl is not None:
                    if len(operations) < max_events:
                        if event is not None:
                            event["loop"] = len(operations)
                        operations.append(_loop_operation(hl, len(operations), pc, event and event["seq"], in_slot, bank,
                                                          env, relative, fields, effect, read))
                        if hl.rotation:
                            known = {k: v for k, v in env.items() if k not in relative}
                            operations[-1]["rotation"] = hl.rotation.sample(positions[name], known)
                        resolve_product(operations[-1], target, env, relative)
                    for prefix, condition in hl.overwrites:
                        if condition(env) != 0:  # holds, or unknown
                            for key in [k for k in latest if k.startswith(prefix + ".")]:
                                latest[key] = None  # executed, value now unknown
                    bank["values"].update(hl.resets)
                    bank["relative"] -= {k for k, _ in hl.resets}
                    for key, _ in hl.resets:
                        bank["pcs"].pop(key, None)
                    launches[name] += 1
                if planes and event is not None:
                    operation = operations[event["loop"]] if "loop" in event else None
                    issued = planes.observe(name, event["seq"], env, relative, read, effect, operation)
                    if issued:
                        event["plane_write"] = issued
                owner = configures.get(name)
                if owner is not None:
                    bank = banks[owner][launches[owner] % target.hardware_loops[owner].slots]
                    bank["values"].update({name: 1} | {f"{name}.{k}": v for k, v in fields.items()})
                    bank["relative"] = {k for k in bank["relative"] if not k.startswith(name + ".")}
                    bank["relative"] |= {f"{name}.{k}" for k in fields if k in relative}
                    bank["pcs"][name] = pc
                if not opaque:
                    _remember(target, latest, latest_relative, name,
                              {r: value[0] for r, value in values.items()} | fields, relative)
                for low, width, enable in target.layouts[name].writes:
                    if enable is None or (word >> enable) & 1:
                        state.set_reg(field_of(word, low, width), None, state.new_write(pc, (), None, "accelerator response"))
            to = nxt
        else:
            if inst.kind == "jal" and inst.rd != 0:
                callee = pc + (inst.imm if m.pc_unit == "byte" else inst.imm >> 1)
                if callee in stops:
                    stop = {"reason": f"the program called {stops[callee]}", "pc": pc,
                            "argument": None if state.relative(state.reg_ids[10]) else state.regs[10]}
                    break
                if callee in skip:
                    regs, fregs = clobbers.setdefault(callee, _clobbers(program, state, callee))
                    state.forget(pc, f"skipped call to {skip[callee]}", regs, fregs)
                    skipped[skip[callee]] = skipped.get(skip[callee], 0) + 1
                    if target.effects:
                        host_writes = [{"pc": pc, "unknown": f"skipped call to {skip[callee]}"}]
                    edges[(pc, nxt)] += 1
                    pc = nxt
                    continue
            visit = decisions.visit(pc) if inst.kind in ("branch", "jalr") else 0
            base = state.reg_ids[inst.rs1]  # before a jalr links over it
            if scalar and inst.kind in ("load", "store"):
                if state.regs[inst.rs1] is None or state.relative(base):
                    stop = {"pc": pc, "reason": f"{scalar.port.memory}: unresolved scalar address"}
                    break
                try:
                    result = execute(state, pc, inst, local_address=scalar.address)
                except ValueError as error:
                    stop = {"pc": pc, "reason": str(error)}
                    break
            else:
                result = execute(state, pc, inst)
            if not scalar and target.effects and len(events) < max_events and result.memory_write is not None:
                address, size = result.memory_write
                if address is None or address + size > m.mask + 1:
                    host_writes = [{"pc": pc, "unknown": "unresolved scalar store range"}]
                elif not host_writes or "unknown" not in host_writes[0]:
                    if len(host_writes) == 4096:
                        host_writes = [{"pc": pc, "unknown": "too many scalar stores between commands"}]
                    else:
                        host_writes.append({"pc": pc, "range": [address, address + size]})
            if result.unknown_jump:
                jump_to = decisions.decide("jump target", pc, visit)
                if jump_to is not None:
                    result = Step(jump_to, taken=True, call=inst.rd != 0,
                                  ret=inst.rd == 0 and inst.rs1 == 1 and inst.imm == 0)
            if result.halt:
                stop = {"reason": result.halt, "pc": pc}
                if result.unknown_jump:
                    roots = (base,)
                    state.pinned.update(roots)
                    stop |= {"writes": _chain(state, roots, 12), "unknown": _origins(state, roots)}
                break
            if result.unknown_branch:
                taken = decisions.decide("branch direction", pc, visit)
                if predicates is not None:
                    key, fallthrough, redirect = predicates.split(state, inst)
                    if taken is None and bool(fallthrough) != bool(redirect):
                        taken = bool(redirect)
                        if len(implications) < max_events:
                            implications.append({"pc": pc, "visit": visit, "taken": taken})
                    elif taken is not None:
                        relations = redirect if taken else fallthrough
                        if not relations:
                            stop = {"reason": "contradictory branch assumption", "pc": pc}
                            break
                        predicates.assume(key, relations)
                if taken is None:
                    roots = (state.reg_ids[inst.rs1], state.reg_ids[inst.rs2])
                    state.pinned.update(roots)
                    stop = {"reason": f"branch on an unknown value ({asm})", "pc": pc,
                            "writes": _chain(state, roots, 12), "unknown": _origins(state, roots)}
                    if explore_branches:
                        stop["unresolved_branch"] = {"pc": pc, "visit": visit}
                    break
                result.next_pc = pc + (inst.imm if m.pc_unit == "byte" else inst.imm >> 1) if taken else nxt
            elif visit and decisions.path is not None and result.next_pc != RETURN_SENTINEL:
                why = decisions.departure(pc, visit, inst, nxt, result.next_pc, m.pc_unit)
                if why is not None:
                    stop = {"reason": f"left the executed path at {asm}: {why}", "pc": pc}
                    break
            to = result.next_pc
            if result.taken and (result.call or result.ret):
                kind = "call" if result.call else "ret"
                if result.call:
                    calls[pc] = (nxt, calls.get(pc, (nxt, 0))[1] + 1)
                    callees[to] += 1

        if slot is not None:  # this instruction filled a delay slot: now redirect
            to, kind, slot = slot[0], slot[1], None
        elif m.delay_slots and to != nxt:
            slot, to = (to, kind), nxt
            kind = None
        if kind is None:
            edges[(pc, to)] += 1
        pc = to

    callees[entry_pc] += 1
    loops = natural_loops(edges, calls, callees)
    texts = {p: c[3] for p, c in decoded.items()}
    writes = {}
    for ev in events:
        for operand in ev["operands"].values():
            for wid in _chain(state, [operand["write"]]):
                writes[wid] = state.log[wid]
    for wid in stop.get("writes", []):
        writes[wid] = state.log[wid]
    site_rows = []
    for site in sorted(sites.values(), key=lambda s_: s_["pc"]):
        inner = [lp for lp in loops if site["pc"] in lp["body"]]
        site_rows.append({**site, "text": texts[site["pc"]], "source": program.lines.get(site["pc"], (None,))[0],
                          "operands": {k: {"register": v[0], **v[1].to_json()} for k, v in site["operands"].items()},
                          "forms": dict(site["forms"]),
                          "fields": [{"name": f["name"], "form": f["form"], **st.to_json()} for f, st in site["fields"] if st.count],
                          "loops": [lp["id"] for lp in sorted(inner, key=lambda lp: len(lp["body"]))]})
    commands = sum(site["count"] for site in sites.values())
    entry_name = entry if isinstance(entry, str) and entry else program.symbol_at(entry_pc)
    timing = {}
    if scalar and target.timing_isa:
        if linear and commands == len(events) and stop["reason"] in ("ecall", "ebreak", "ran past the last instruction"):
            timing["bank_timing"] = bank_timing(target.timing_isa, scalar.port, events, program.words[:steps], scalar.addresses)
        else:
            timing["bank_timing"] = {"status": "unresolved", "reason": "requires a complete straight-line word stream"}
    return {
        "schema": SCHEMA,
        "program": {"path": program.path, "sha256": program.sha256, "kind": program.kind,
                    "entry": entry_name or entry_pc,
                    "registers": {k: f"0x{v:x}" for k, v in (registers or {}).items()},
                    **({"write_cursors_at_origin": initial_cursors} if initial_cursors else {}),
                    **({"buffers": {r["name"]: {"register": reg, "address": r["address"], "bytes": r["bytes"]}
                                    for reg, r in placed.items()}} if placed else {}),
                    **({"placement": program.placement, "relocations": program.relocations,
                        "externals": sorted(program.externals.values())} if program.kind == "object" else {})},
        "target": {"design": target.design, "description": target.description, "facts": target.facts_dir,
                   "spec": target.spec,
                   **({"effect_identity": target.effect_identity} if target.effect_identity else {}),
                   **({"effect_sources": target.effect_sources} if target.effect_sources else {}),
                   "machine": {"xlen": m.xlen, "pc_unit": m.pc_unit, "delay_slots": m.delay_slots,
                               "extensions": m.extensions, "reset_zero": m.reset_zero,
                               "csr_storage": [f"0x{lo:x}-0x{hi:x}" for lo, hi in m.csr_storage]}},
        "status": {**stop, "steps": steps, "commands": commands,
                   "registers": {_reg_name(target, r): v for r, v in enumerate(state.regs)
                                 if r and v is not None and not state.relative(state.reg_ids[r])},
                   "events_kept": len(events), "truncated": len(events) < commands, "skipped_calls": skipped,
                   "external_calls": external_calls,
                   "assumptions": decisions.rows(texts),
                   **({"derived_branches": implications} if implications else {}),
                   "memory_writes": written, "hardware_loops": dict(launches)},
        **timing,
        "findings": list(outside.values()),
        "hardware_loops": operations,
        "commands": _command_table(target, sites),
        "sites": site_rows,
        "loops": [{"id": lp["id"], "parent": lp["parent"], "header": lp["header"], "back_edges": lp["back_edges"],
                   "instructions": len(lp["body"]), "entries": lp["entries"], "iterations": lp["iterations"],
                   "commands": sum(s_["count"] for s_ in sites.values() if s_["pc"] in lp["body"]),
                   "text": texts.get(lp["header"])} for lp in loops],
        "events": events,
        "writes": {str(wid): {"pc": w.pc, "text": texts.get(w.pc, w.note), "sources": list(w.sources),
                              "value": None if w.relative else w.value, "note": w.note,
                              **({"relative": True} if w.relative else {})} for wid, w in sorted(writes.items())},
    }


def _command_table(target: Target, sites: dict) -> dict:
    """Static facts per command name: role, RTL catalog entry, described instruction, and each field's RTL slices."""
    table = {}
    for name in sorted({s["name"] for s in sites.values()}):
        pattern = next((p for p in target.patterns if p.name == name), None)
        layout = target.layouts.get(name, Layout())
        fields = [{"name": f["name"], "form": f["form"], "from": f["from"], "bits": f["bits"],
                   "rtl": rtl_slices(target, name, f["from"], *(f["bits"] or [0, target.machine.xlen]))}
                  for f in layout.fields]
        table[name] = {"role": target.roles.get(name) or ("sync" if pattern is None else None),
                       "catalog": pattern.fact if pattern else None,
                       "pattern": f"mask 0x{pattern.mask:x} match 0x{pattern.match:x}" if pattern else None,
                       "defined_at": pattern.defined_at if pattern else None,
                       "described_as": layout.spec,
                       "registers": {r: {"bits": [lo, w], "enable": e} for r, (lo, w, e) in layout.registers.items()},
                       "forms": [f for f, _ in layout.forms], "fields": fields}
    return table


def _form(layout: Layout, word: int, values: dict) -> str | None:
    """The payload form a command takes, or ``None`` when its selector value is unknown or none matches."""
    for name, selector in layout.forms:
        if selector is None:
            return name
        source, low, width, value = selector
        whole = word if source == "word" else values.get(source, (None,))[0]
        if whole is None:
            return None
        if field_of(whole, low, width) == value:
            return name
    return None


def _kept(program: Program, state: State, stack_top: int | None) -> list:
    """Memory a command with an unbounded footprint is taken not to write: the code, and the stack above sp."""
    sp = state.regs[2]
    stack = [(sp, stack_top)] if stack_top is not None and sp is not None and sp < stack_top else []
    kept = []
    for lo, hi in sorted(program.code + stack):
        if kept and lo <= kept[-1][1]:
            kept[-1] = (kept[-1][0], max(hi, kept[-1][1]))
        else:
            kept.append((lo, hi))
    return kept


def _shown(effect: dict, relative: set, stack_top: int | None) -> dict:
    """An effect as recorded: relative to the chosen stack pointer when an input comes from it.

    ``absolute`` keeps the ranges the lift applies; the caller drops it once applied.
    """
    if not relative or not effect.get("ranges") or stack_top is None:
        return effect
    return {**effect, "absolute": effect["ranges"],
            "ranges": [[lo - stack_top, hi - stack_top] for lo, hi in effect["ranges"]],
            "regions": [{**r, "address": r["address"] - stack_top} for r in effect["regions"]],
            "relative_to": "the initial stack pointer"}


def _record(state, target, program, pc, word, pattern, asm, native, sites, events, max_events):
    """Account one command execution at its site, and keep it as an event while under the limit.

    Returns the event (``None`` past the limit), the register operand values, the field values, and
    the names of the operands and fields computed from the stack pointer the lift chose, which are
    used for effects but recorded as unknown. Keep the selected form even past the event limit.
    """
    name = pattern.name if pattern else asm.split()[0]
    site = sites.get(pc)
    layout = target.layouts.get(name, Layout())
    registers = {} if native else {r: b[:2] for r, b in layout.registers.items() if b[2] is None or (word >> b[2]) & 1}
    if site is None:
        site = sites[pc] = {"pc": pc, "name": name, "role": target.roles.get(name) or ("sync" if native else None),
                            "word": f"0x{word:08x}", "count": 0, "forms": defaultdict(int),
                            "operands": {r: (_reg_name(target, field_of(word, *b)), Stats()) for r, b in registers.items()},
                            "fields": [(f, Stats()) for f in layout.fields]}
    site["count"] += 1
    values, relative = {}, set()
    for r, bits in registers.items():
        index = field_of(word, *bits)
        values[r] = (state.regs[index], state.reg_ids[index], _reg_name(target, index))
        if state.relative(state.reg_ids[index]):
            relative.add(r)
        site["operands"][r][1].add(None if r in relative else state.regs[index])
    form = _form(layout, word, {k: v for k, v in values.items() if k not in relative})
    if layout.forms:
        site["forms"][form or "unknown"] += 1
    # Retain the first example and the count even when the event prefix is full.
    # Synthetic stack addresses do not establish the reserved bits of a register.
    if form is not None:
        for register in layout.padded_registers.get(form, ()):
            source = register["register"]
            value = values.get(source, (None,))[0]
            if source not in relative and value is not None and (error := padding_error(register, value)):
                issue = site.setdefault("noncanonical", {}).setdefault(form, {"first": error, "count": 0})
                issue["count"] += 1
                break
    field_values, shown = {}, {}
    for spec, stats in site["fields"]:
        if spec["form"] is not None and spec["form"] != form:
            continue
        low, width = spec["bits"] or [0, target.machine.xlen]
        whole = word if spec["from"] == "word" else values.get(spec["from"], (None,))[0]
        value = None if whole is None else field_of(whole, low, width)
        field_values[spec["name"]] = value
        shown[spec["name"]] = None if spec["from"] in relative else value
        stats.add(shown[spec["name"]])
    event = None
    if len(events) < max_events:
        for _, wid, _ in values.values():
            state.pinned.add(wid)
        event = {"seq": len(events), "pc": pc, "name": name, "form": form,
                 "operands": {r: {"register": n, "value": None if r in relative else v, "write": w,
                                  **({"relative": True} if r in relative else {})} for r, (v, w, n) in values.items()},
                 "fields": shown}
        events.append(event)
    relative.update(f["name"] for f, _ in site["fields"] if f["from"] in relative)
    return event, values, field_values, relative, form


def _reg_index(name: str) -> int:
    return REG_NAMES.index(name) if name in REG_NAMES else int(name.lstrip("x"))


def _place_buffers(buffers: dict, start: int, program: Program) -> dict:
    """Each argument register's buffer with its address: the one given, or the next free one from ``start``."""
    out, cursor = {}, start
    taken = [(b, b + len(d)) for b, d, _ in program.segments]
    for reg, (name, size, address) in buffers.items():
        if address is None:
            address = cursor
        for lo, hi in taken:
            if address < hi and lo < address + size:
                raise LiftError(f"buffer {name} [0x{address:x}, 0x{address + size:x}) overlaps [0x{lo:x}, 0x{hi:x})")
        taken.append((address, address + size))
        cursor = max(cursor, (address + size + 0xFFFF) & ~0xFFF)
        out[reg] = {"name": name, "address": address, "bytes": size}
    return out


SUMMARIES = ("memcpy", "memmove", "memset")
_SUMMARY_LIMIT = 1 << 26  # bytes a summarised call may move


def _summarise(name: str, state: State, pc: int, program: Program) -> str | None:
    """Run a call to an external C library function as its C semantics; ``None``, or why it cannot.

    ``memset`` writes the byte ``a1`` (unknown when ``a1`` is), ``memcpy`` and ``memmove`` copy
    ``a2`` bytes keeping where each came from; each returns its destination in ``a0`` and, under the
    calling convention, leaves the other caller-saved registers unknown.
    """
    if name not in SUMMARIES:
        return f"called {name}, which {program.path} does not define and the lift does not summarise"
    dst, src, n = state.regs[10], state.regs[11], state.regs[12]
    if dst is None or n is None or (name != "memset" and src is None):
        return f"called {name} with an unknown {'destination' if dst is None else 'size' if n is None else 'source'}"
    if n > _SUMMARY_LIMIT:
        return f"called {name} for {n} bytes, more than the {_SUMMARY_LIMIT} a summary moves"
    if state.regs[1] is None:
        return f"called {name} with an unknown return address"
    if name == "memset":
        value = None if src is None else src & 0xFF
        wid = state.new_write(pc, (state.reg_ids[11],), value, "memset")
        for k in range(n):
            state.memory.write((dst + k) & state.machine.mask, value, wid, state)
    else:
        moved = [state.read_byte((src + k) & state.machine.mask) for k in range(n)]
        for k, (byte, wid) in enumerate(moved):
            state.memory.write((dst + k) & state.machine.mask, byte, wid, state)
    kept = state.regs[10], state.reg_ids[10]
    state.forget(pc, f"call to {name} (summarised)", set(CALLER_SAVED) - {1, 10}, FP_CALLER_SAVED)
    state.set_reg(10, *kept)
    return None


def _reg_name(target: Target, index: int) -> str:
    return REG_NAMES[index] if target.machine.xlen == 64 else f"x{index}"
