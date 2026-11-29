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
took. A declared branch assumption replaces that stop with a fixed direction; every assumption
used is part of the result.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from merlin.tools.cca.effects import EffectError, footprints, local_addresses, write_note
from merlin.tools.cca.loops import natural_loops
from merlin.tools.cca.riscv import (CALLER_SAVED, FP_CALLER_SAVED, REG_NAMES, Machine, State, decode, execute,
                                    expand_compressed, field_of, text, written_registers)
from merlin.tools.cca.roles import bind_roles
from merlin.tools.circt.facts import FactSet

SCHEMA = "merlin.cca_lift.v1"
RETURN_SENTINEL = 0xFFFF_FFF0


class LiftError(ValueError):
    pass


# ---- target -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Pattern:
    name: str
    mask: int
    match: int
    fact: str
    defined_at: str | None


@dataclass(frozen=True)
class Layout:
    """Where one command carries its operands.

    ``registers`` are the host registers the command reads, as the bits of their index in the word
    and the word bit that enables each (``None`` when always read); ``writes`` are the host registers
    it writes. ``fields`` are named bit ranges of the word or of a register value. A field with a
    ``form`` belongs to one payload form; ``forms`` lists the forms in order with the field value
    that selects each (``None`` for a form without a selector).
    """

    registers: dict[str, tuple[int, int, int | None]] = field(default_factory=dict)
    writes: tuple[tuple[int, int, int | None], ...] = ()
    fields: tuple[dict, ...] = ()
    forms: tuple[tuple[str, tuple | None], ...] = ()
    spec: str | None = None


@dataclass
class Target:
    """A design's machine, command catalog, operand layouts and roles."""

    design: str
    machine: Machine
    patterns: list[Pattern]
    layouts: dict[str, Layout]  # command name -> where its operands are
    sources: dict[str, str]  # "word" or a register name -> the RTL command source it arrives on
    roles: dict[str, str]
    skip_calls: tuple[str, ...]
    stop_calls: tuple[str, ...]
    slices: dict[str, list[dict]]  # RTL source port -> operand facts
    description: str
    facts_dir: str
    spec: dict | None = None  # the design description the layouts came from, and where it and the RTL differ
    memory_writes: dict = field(default_factory=dict)  # command name -> effects.Footprint
    local: object = None  # effects.LocalAddresses
    constants: dict = field(default_factory=dict)  # "sw.<key>" -> the spec's selected configuration

    def classify(self, word: int) -> Pattern | None:
        hits = [p for p in self.patterns if word & p.mask == p.match]
        return max(hits, key=lambda p: bin(p.mask).count("1")) if hits else None

    @property
    def formats(self) -> dict[str, list[dict]]:
        return {name: list(layout.fields) for name, layout in self.layouts.items() if layout.fields}


def _pattern_bits(pattern: str) -> tuple[int, int]:
    mask = match = 0
    for i, c in enumerate(reversed(pattern[1:])):
        if c != "?":
            mask |= 1 << i
            match |= int(c) << i
    return mask, match


def _declared_layouts(doc: dict, names: set[str], catalog: str) -> dict[str, Layout]:
    """Layouts written in the target description: one register set for every command."""
    registers = {k: (v[0], v[1], None) for k, v in doc.get("registers", {}).items()}
    bit = doc["commands"].get("writes_rd_bit")
    writes = ((7, 5, bit),) if bit is not None else ()
    formats: dict[str, list[dict]] = {}
    for fmt in doc.get("formats", []):
        for name in fmt["names"]:
            if name not in names:
                raise LiftError(f"format names {name!r}, which the RTL catalog {catalog} does not decode")
            formats[name] = [{"name": f["name"], "form": None, "from": f.get("from", "word"), "bits": f.get("bits")}
                             for f in fmt["fields"]]
    layouts = {}
    for name in names:
        fields = formats.get(name, [])
        used = {f["from"] for f in fields} - {"word"}
        layouts[name] = Layout({r: b for r, b in registers.items() if not fields or r in used}, writes, tuple(fields))
    return layouts


def _spec_layout(instruction: dict, host: str) -> Layout:
    """A layout from one instruction of a design description (``merlin.contracts``)."""
    registers, writes, own = {}, [], set()
    for ro in instruction.get("register_operands", ()):
        if ro["register_file"] != host:
            continue
        own.add(ro["field"])
        enable = ro["enable"]["offset"] if ro.get("enable") else None
        if "read" in ro["access"]:
            registers[ro["field"]] = (ro["offset"], ro["width"], enable)
        if "write" in ro["access"]:
            writes.append((ro["offset"], ro["width"], enable))
    enables = {ro["enable"]["field"] for ro in instruction.get("register_operands", ()) if ro.get("enable")}
    fields = [{"name": o["name"], "form": None, "from": "word", "bits": [o["offset"], o["width"]]}
              for o in instruction["operands"] if o["name"] not in own | enables]
    payloads = instruction.get("payloads", ())
    forms = []
    for payload in payloads:
        prefix = payload["name"] + "." if len(payloads) > 1 else ""
        for register in payload["registers"]:
            if register["register"] not in registers:
                raise LiftError(f"{instruction['id']}: payload {payload['name']!r} reads {register['register']!r}, "
                                f"which is not a {host} operand of the instruction")
            fields += [{"name": prefix + f["name"], "form": payload["name"], "from": register["register"],
                        "bits": [f["offset"], f["width"]]} for f in register["fields"]]
        selector = payload.get("selector")
        if selector:
            reg = next(r for r in payload["registers"] if r["register"] == selector["register"])
            f = next(f for f in reg["fields"] if f["name"] == selector["field"])
            selector = (selector["register"], f["offset"], f["width"], selector["value"])
        forms.append((payload["name"], selector))
    return Layout(registers, tuple(writes), tuple(fields), tuple(forms), instruction["id"])


def _spec_layouts(spec: dict, description: Path, patterns: list[Pattern], field_mask: int):
    """Layouts, the word bits outside the RTL catalog, and the host register width, from a description.

    A description's instruction joins the RTL commands with the same mask and match once the bits
    the RTL catalog does not cover are fixed; those bits must be the same in every instruction.
    """
    from merlin.contracts.io import load_design

    design = load_design(description.parent / spec["path"])
    instructions = design.isa["instructions"]
    fixed = ~field_mask & 0xFFFF_FFFF
    for ins in instructions:
        fixed &= ins["mask"]
    matches = {ins["match"] & fixed for ins in instructions}
    if len(matches) != 1:
        raise LiftError(f"{spec['path']}: instructions differ in the bits the RTL catalog leaves out (mask 0x{fixed:x})")
    fixed_match = matches.pop()
    patterns = [replace(p, mask=p.mask | fixed, match=p.match | fixed_match) for p in patterns]
    by_bits = defaultdict(list)
    for ins in instructions:
        by_bits[(ins["mask"], ins["match"])].append(ins)
    layouts, joined = {}, set()
    for p in patterns:
        for ins in by_bits.get((p.mask, p.match), ()):
            if p.name in layouts:
                raise LiftError(f"{p.name}: the description gives two instructions with its encoding")
            layouts[p.name] = _spec_layout(ins, spec["host_registers"])
            joined.add(ins["id"])
    info = {"path": str(description.parent / spec["path"]), "target": design.name, "sha256": design.sha256,
            "host_registers": spec["host_registers"],
            "described_not_decoded": [i["id"] for i in instructions if i["id"] not in joined],
            "decoded_not_described": sorted({p.name for p in patterns} - set(layouts)),
            "names": {p.name: layouts[p.name].spec for p in patterns if p.name in layouts and layouts[p.name].spec != p.name}}
    if "stream" in design.isa:
        info["delay_slots"] = design.isa["stream"]["delay_slots"]
    for p in patterns:
        layouts.setdefault(p.name, Layout())
    return layouts, patterns, design, info


def load_target(description: Path, facts_dir: Path | FactSet) -> Target:
    """A design's target description, joined with its RTL facts and, when it names one, its design description.

    With ``spec``, the description's instructions give the host register width, the word bits the RTL
    catalog leaves out (such as Gemmini's RoCC opcode, decoded outside the accelerator), the registers
    each command reads and writes, and its operand fields and payload forms. ``facts_dir`` may be an
    already loaded :class:`FactSet`; the target then records no facts directory.
    """
    description = Path(description)
    doc = json.loads(description.read_text())
    if doc.get("schema") != "merlin.cca_target.v1":
        raise LiftError(f"{description}: expected schema merlin.cca_target.v1")
    facts = facts_dir if isinstance(facts_dir, FactSet) else FactSet.read(Path(facts_dir) / "facts.json")
    m = doc["machine"]
    cmd = doc["commands"]
    catalog = facts.get(cmd["catalog"])
    low, width = cmd["field"]
    fixed_mask = fixed_match = 0
    if cmd.get("opcode") is not None:
        fixed_mask, fixed_match = 0x7F, cmd["opcode"]
    patterns = []
    decoded_in = set(cmd.get("decoded_in", ()))
    for entry in catalog.value["entries"]:
        if entry["compare"] != "==" or not entry["name"]:
            continue
        if decoded_in and not decoded_in & set(entry["decoded_in"]):
            continue
        mask, match = _pattern_bits(entry["pattern"])
        patterns.append(Pattern(entry["name"], (mask << low) | fixed_mask, (match << low) | fixed_match,
                                catalog.id, entry["defined_at"]))
    # values the RTL accepts only through a range compare, such as Gemmini's LOOP_WS_CONFIG_SPAD_C
    field_mask = ((1 << catalog.value.get("field_width", width)) - 1) << low
    where = {e["name"].split()[-1]: e["defined_at"] for e in catalog.value["entries"] if e["name"]}
    for row in catalog.value.get("accepted", ()):
        word = row["value"] << low
        modules = {how.rpartition(" in ")[2] for how in row["how"]}
        if (not row["name"] or (decoded_in and not decoded_in & modules)
                or any(word & p.mask & field_mask == p.match & field_mask for p in patterns)):
            continue
        patterns.append(Pattern(row["name"], field_mask | fixed_mask, word | fixed_match, catalog.id, where.get(row["name"])))
    names = {p.name for p in patterns}
    spec_info, xlen, design = None, m.get("xlen"), None
    if "spec" in doc:
        if "formats" in doc or "registers" in doc or cmd.get("opcode") is not None or "writes_rd_bit" in cmd:
            raise LiftError(f"{description}: with a spec, formats, registers, opcode and writes_rd_bit come from it")
        layouts, patterns, design, spec_info = _spec_layouts(doc["spec"], description, patterns,
                                                             ((1 << width) - 1) << low)
        if xlen is not None and xlen != design.isa["xlen"]:
            raise LiftError(f"{description}: machine xlen {xlen} differs from the description's {design.isa['xlen']}")
        xlen = design.isa["xlen"]
    else:
        layouts = _declared_layouts(doc, names, catalog.id)
    try:
        writes = footprints(doc.get("memory_writes", {}), layouts, names, design)
        local = local_addresses(doc["local_addresses"], design, facts) if "local_addresses" in doc else None
    except (EffectError, KeyError) as error:
        raise LiftError(f"{description}: {error}") from None
    if local is not None:
        spec_info["local_memories"] = {mem.name: mem.to_json() for mem in local.memories}
    csrs = tuple((int(lo, 0), int(hi, 0)) for lo, _, hi in (r.partition("-") if "-" in r else (r, "", r)
                                                             for r in m.get("csr_storage", ())))
    slots = m.get("delay_slots", (spec_info or {}).get("delay_slots", 0))
    if slots not in (0, 1):
        raise LiftError(f"{description}: scalar lifting supports zero or one branch delay slot")
    machine = Machine(xlen, m.get("pc_unit", "byte"), slots, m.get("extensions", ""),
                      m.get("reset_zero", False), csrs)
    slices: dict[str, list[dict]] = {}
    for fact in facts.of_kind("operand"):
        port = fact.value["source"].rpartition(":")[2]
        slices.setdefault(port, []).append({"id": fact.id, "low": fact.value["low"], "width": fact.value["width"],
                                            "names": fact.value["names"]})
    constants = {f"sw.{k}": v for k, v in design.software["configuration"].items() if type(v) is int} if design else {}
    return Target(facts.design, machine, patterns, layouts, doc.get("sources", {}), bind_roles(doc.get("roles", {}), names),
                  tuple(doc.get("skip_calls", ())), tuple(doc.get("stop_calls", ())), slices,
                  str(description), "" if isinstance(facts_dir, FactSet) else str(Path(facts_dir)), spec_info,
                  writes, local, constants)


# ---- programs ---------------------------------------------------------------------------------

@dataclass
class Program:
    path: str
    sha256: str
    kind: str  # "elf" or "words"
    segments: list  # (base, bytes, label)
    symbols: dict  # name -> address
    words: list | None = None  # for word-addressed programs
    lines: dict = field(default_factory=dict)  # pc -> (source file:line, text)
    code: list = field(default_factory=list)  # (first, end) of each executable section

    def symbol_at(self, address: int) -> str | None:
        return next((n for n, a in self.symbols.items() if a == address), None)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_elf(path: Path) -> Program:
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[5] != 1:
        raise LiftError(f"{path}: not a little-endian ELF file")
    is64 = data[4] == 2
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


_LABEL = re.compile(r"^\s*[A-Za-z_.][\w.]*:\s*$")


def load_words(path: Path, source: Path | None = None) -> Program:
    """One hexadecimal 32-bit word per line, word-addressed from 0, with optional assembly source."""
    raw = Path(path).read_text()
    words = [int(line.strip(), 16) for line in raw.splitlines() if line.strip()]
    program = Program(str(path), _sha256(raw.encode()), "words", [], {}, words)
    if source is not None:
        rows = []
        for number, line in enumerate(Path(source).read_text().splitlines(), 1):
            code = line.split("#")[0].split("//")[0].strip()
            if code and not _LABEL.match(code):
                rows.append((f"{source}:{number}", code))
            elif code.endswith(":"):
                program.symbols[code[:-1]] = len(rows)
        if len(rows) == len(words):
            program.lines = dict(enumerate(rows))
    return program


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
        return (program.words[pc], 4) if 0 <= pc < len(program.words) else (None, 0)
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
    name = entry or ("main" if program.kind == "elf" else None)
    if name is None:
        return 0
    if name not in program.symbols:
        raise LiftError(f"entry symbol {name!r} not in {program.path}")
    return program.symbols[name]


def lift(program: Program, target: Target, *, entry: str | int | None = None, registers: dict | None = None,
         budget: int = 1_000_000_000, objdump: dict | None = None, max_events: int = 5_000,
         assume_branches: dict[int, bool] | None = None) -> dict:
    """Run ``program`` from ``entry`` and return its commands, loops and operand provenance.

    ``assume_branches`` maps a branch's pc to the direction (taken or not) to follow when its operands
    are unknown. A branch with known operands runs as computed.
    """
    m = target.machine
    state = State(m, regs=[0] * 32 if m.reset_zero else [0] + [None] * 31, reg_ids=[0] * 32, image=program.segments)
    stack_top = None

    def setup(reg: int, value: int, why: str, relative: bool = False) -> None:
        state.set_reg(reg, value, state.new_write(0, (), value, why, relative))
        state.pinned.add(state.reg_ids[reg])

    if program.kind == "elf":
        top = max((b + len(d) for b, d, _ in program.segments), default=0)
        stack_top = (top + (1 << 20) + 0xFFF) & ~0xFFF
        setup(2, stack_top, "initial stack pointer (chosen by the lift)", relative=True)
        if "__global_pointer$" in program.symbols:
            setup(3, program.symbols["__global_pointer$"], "__global_pointer$")
        setup(1, RETURN_SENTINEL, "return address of the entry")
    for name, value in (registers or {}).items():
        reg = REG_NAMES.index(name) if name in REG_NAMES else int(name.lstrip("x"))
        setup(reg, value, f"given {name} = 0x{value:x}")
    pc = entry_pc = _entry_pc(program, entry)
    skip = {program.symbols[s]: s for s in target.skip_calls if s in program.symbols}
    stops = {program.symbols[s]: s for s in target.stop_calls if s in program.symbols}

    decoded: dict[int, tuple] = {}  # pc -> (word, size, inst, text)
    edges: dict[tuple[int, int], int] = defaultdict(int)
    calls: dict[int, tuple[int, int]] = {}  # call site -> (resume address, calls)
    callees: dict[int, int] = defaultdict(int)  # function entry -> times entered
    events, sites, skipped, clobbers = [], {}, {}, {}
    steps, stop, slot = 0, None, None  # slot: the redirect waiting for its delay slot
    assumed = {pc_: [taken, 0] for pc_, taken in (assume_branches or {}).items()}  # pc -> [taken, times applied]
    latest: dict[str, int | None] = {}  # "<command>.<field>" -> its value at the command's last execution
    outside: dict[tuple[int, str], dict] = {}  # (pc, field) -> a local row outside its memory
    written = {"commands": 0, "bytes": 0, "unbounded": 0}
    while stop is None:
        if pc == RETURN_SENTINEL:
            stop = {"reason": "returned from the entry", "pc": pc}
            break
        if steps >= budget:
            stop = {"reason": f"step budget of {budget} instructions reached", "pc": pc}
            break
        cached = decoded.get(pc)
        if cached is None:
            word, size = _fetch(program, m, pc, state)
            if word is None:
                end = program.kind == "words" and pc == len(program.words)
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
        steps += 1
        nxt = pc + (size if m.pc_unit == "byte" else 1)
        kind = None  # "call" or "ret" when this transfer leaves the function

        if inst is None or inst.kind == "fence":
            pattern = target.classify(word) if size == 4 else None
            if inst is None and pattern is None:
                stop = {"reason": f"word 0x{word:08x} is neither a scalar instruction nor a decoded command", "pc": pc}
                break
            event, values, fields = _record(state, target, program, pc, word, pattern, asm, inst is not None, sites,
                                            events, max_events)
            if inst is None and pattern is not None:
                env = {**target.constants, **latest, **{r: v[0] for r, v in values.items()}, **fields}
                if target.local is not None:
                    local, bad = target.local.decode(fields)
                    for name, memory in bad:
                        row = outside.setdefault((pc, name), {
                            "pc": pc, "command": pattern.name, "field": name, "memory": memory.name,
                            "message": f"{name} names a row outside the {memory.name} ({memory.rows} rows)",
                            "count": 0, "values": []})
                        row["count"] += 1
                        if len(row["values"]) < Stats.LIMIT and fields[name] not in row["values"]:
                            row["values"].append(fields[name])
                    if event is not None and local:
                        event["local"] = local
                footprint = target.memory_writes.get(pattern.name)
                if footprint is not None:
                    effect = footprint.evaluate(env, m.mask)
                    keep = _kept(program, state, stack_top) if "unbounded" in effect else []
                    if effect.get("ranges") and any(state.relative(wid) for _, wid, _ in values.values()):
                        # an operand comes from the chosen stack pointer: state the bytes relative to it
                        shown = {**effect, "ranges": [[lo - stack_top, hi - stack_top] for lo, hi in effect["ranges"]],
                                 "relative_to": "the initial stack pointer"}
                    else:
                        shown = effect
                    if "unbounded" in effect or effect["ranges"]:
                        wid = state.new_write(pc, (), None, write_note(pattern.name, shown, keep))
                        if "unbounded" in effect:
                            state.memory.forget(keep, wid)
                            written["unbounded"] += 1
                        else:
                            state.forget_bytes(effect["ranges"], wid)
                            written["bytes"] += sum(hi - lo for lo, hi in effect["ranges"])
                        written["commands"] += 1
                    if event is not None:
                        event["memory"] = shown
                latest.update({f"{pattern.name}.{k}": v for k, v in fields.items()})
                for low, width, enable in target.layouts[pattern.name].writes:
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
                    edges[(pc, nxt)] += 1
                    pc = nxt
                    continue
            result = execute(state, pc, inst)
            if result.halt:
                stop = {"reason": result.halt, "pc": pc}
                break
            if result.unknown_branch and pc in assumed:
                assumed[pc][1] += 1
                result.next_pc = pc + (inst.imm if m.pc_unit == "byte" else inst.imm >> 1) if assumed[pc][0] else nxt
            elif result.unknown_branch:
                roots = (state.reg_ids[inst.rs1], state.reg_ids[inst.rs2])
                state.pinned.update(roots)
                stop = {"reason": f"branch on an unknown value ({asm})", "pc": pc, "writes": _chain(state, roots, 12),
                        "unknown": _origins(state, roots)}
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
    return {
        "schema": SCHEMA,
        "program": {"path": program.path, "sha256": program.sha256, "kind": program.kind,
                    "entry": program.symbol_at(entry_pc) or entry_pc,
                    "registers": {k: f"0x{v:x}" for k, v in (registers or {}).items()}},
        "target": {"design": target.design, "description": target.description, "facts": target.facts_dir,
                   "spec": target.spec,
                   "machine": {"xlen": m.xlen, "pc_unit": m.pc_unit, "delay_slots": m.delay_slots,
                               "extensions": m.extensions, "reset_zero": m.reset_zero,
                               "csr_storage": [f"0x{lo:x}-0x{hi:x}" for lo, hi in m.csr_storage]}},
        "status": {**stop, "steps": steps, "commands": sum(s_["count"] for s_ in sites.values()),
                   "registers": {_reg_name(target, r): v for r, v in enumerate(state.regs)
                                 if r and v is not None and not state.relative(state.reg_ids[r])},
                   "events_kept": len(events), "truncated": len(events) >= max_events, "skipped_calls": skipped,
                   "assumptions": [{"kind": "branch direction", "pc": a, "text": texts.get(a),
                                    "taken": taken, "applied": n} for a, (taken, n) in sorted(assumed.items())],
                   "memory_writes": written},
        "findings": list(outside.values()),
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


def _record(state, target, program, pc, word, pattern, asm, native, sites, events, max_events):
    """Account one command execution at its site, and keep it as an event while under the limit.

    Returns the event (``None`` past the limit), the register operand values and the field values. A
    value computed from the stack pointer the lift chose is used for effects but recorded as unknown.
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
    form = _form(layout, word, values)
    if layout.forms:
        site["forms"][form or "unknown"] += 1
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
    return event, values, field_values


def _reg_name(target: Target, index: int) -> str:
    return REG_NAMES[index] if target.machine.xlen == 64 else f"x{index}"
