"""Lift accelerator commands and their operands from machine code.

A program runs on the scalar machine of ``riscv.py`` from an entry symbol. Words the scalar
machine does not execute are classified against the command catalog extracted from the RTL
(``merlin circt``): the catalog's patterns are placed in the instruction word, and the most
specific named pattern wins. Each command records the values of its register operands, the
writes that produced them, its operand fields (each linked to the RTL slices that read those
bits), and the loops it sits in. Execution stops at a return from the entry, a halt, a branch
on an unknown value, or the step budget, and the stop reason is part of the result.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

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


@dataclass
class Target:
    """A design's machine, command catalog, operand layouts and roles."""

    design: str
    machine: Machine
    patterns: list[Pattern]
    registers: dict[str, tuple[int, int]]  # operand register name -> its index field in the word
    sources: dict[str, str]  # "word" or a register name -> the RTL command source it arrives on
    formats: dict[str, list[dict]]  # command name -> operand fields
    roles: dict[str, str]
    writes_rd_bit: int | None
    skip_calls: tuple[str, ...]
    stop_calls: tuple[str, ...]
    slices: dict[str, list[dict]]  # RTL source port -> operand facts
    description: str
    facts_dir: str

    def classify(self, word: int) -> Pattern | None:
        hits = [p for p in self.patterns if word & p.mask == p.match]
        return max(hits, key=lambda p: bin(p.mask).count("1")) if hits else None


def _pattern_bits(pattern: str) -> tuple[int, int]:
    mask = match = 0
    for i, c in enumerate(reversed(pattern[1:])):
        if c != "?":
            mask |= 1 << i
            match |= int(c) << i
    return mask, match


def load_target(description: Path, facts_dir: Path) -> Target:
    doc = json.loads(Path(description).read_text())
    if doc.get("schema") != "merlin.cca_target.v1":
        raise LiftError(f"{description}: expected schema merlin.cca_target.v1")
    facts = FactSet.read(Path(facts_dir) / "facts.json")
    m = doc["machine"]
    csrs = tuple((int(lo, 0), int(hi, 0)) for lo, _, hi in (r.partition("-") if "-" in r else (r, "", r)
                                                             for r in m.get("csr_storage", ())))
    machine = Machine(m["xlen"], m.get("pc_unit", "byte"), m.get("delay_slots", 0), m.get("extensions", ""),
                      m.get("reset_zero", False), csrs)
    cmd = doc["commands"]
    catalog = facts.get(cmd["catalog"])
    low = cmd["field"][0]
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
    slices: dict[str, list[dict]] = {}
    for fact in facts.of_kind("operand"):
        port = fact.value["source"].rpartition(":")[2]
        slices.setdefault(port, []).append({"id": fact.id, "low": fact.value["low"], "width": fact.value["width"],
                                            "names": fact.value["names"]})
    names = {p.name for p in patterns}
    formats: dict[str, list[dict]] = {}
    for fmt in doc.get("formats", []):
        for name in fmt["names"]:
            if name not in names:
                raise LiftError(f"format names {name!r}, which the RTL catalog {catalog.id} does not decode")
            formats[name] = fmt["fields"]
    return Target(facts.design, machine, patterns, {k: tuple(v) for k, v in doc.get("registers", {}).items()},
                  doc.get("sources", {}), formats, bind_roles(doc.get("roles", {}), names),
                  cmd.get("writes_rd_bit"), tuple(doc.get("skip_calls", ())), tuple(doc.get("stop_calls", ())), slices,
                  str(Path(description)), str(Path(facts_dir)))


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
    sections = []
    for i in range(shnum):
        off = shoff + i * shentsize
        if is64:
            _, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        else:
            _, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIIIIIIIII", data, off)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))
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
    return Program(str(path), _sha256(data), "elf", segments, symbols)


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


def _rtl_slices(target: Target, source: str, low: int, width: int) -> list[dict]:
    """RTL operand slices reading bits inside a field, the exact range first, then the widest.

    A whole-register field arrives on its own RTL port when the design names one; otherwise the
    RTL reads the register's index bits from the instruction word.
    """
    if source not in target.sources and source in target.registers and "word" in target.sources:
        source, (low, width) = "word", target.registers[source]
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
         budget: int = 1_000_000_000, objdump: dict | None = None, max_events: int = 5_000) -> dict:
    """Run ``program`` from ``entry`` and return its commands, loops and operand provenance."""
    m = target.machine
    state = State(m, regs=[0] * 32 if m.reset_zero else [0] + [None] * 31, reg_ids=[0] * 32, image=program.segments)

    def setup(reg: int, value: int, why: str) -> None:
        state.set_reg(reg, value, state.new_write(0, (), value, why))
        state.pinned.add(state.reg_ids[reg])

    if program.kind == "elf":
        top = max((b + len(d) for b, d, _ in program.segments), default=0)
        setup(2, (top + (1 << 20) + 0xFFF) & ~0xFFF, "initial stack pointer")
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
            _record(state, target, program, pc, word, pattern, asm, inst is not None, sites, events, max_events)
            if inst is None and target.writes_rd_bit is not None and (word >> target.writes_rd_bit) & 1:
                state.set_reg((word >> 7) & 31, None, state.new_write(pc, (), None, "accelerator response"))
            to = nxt
        else:
            if inst.kind == "jal" and inst.rd != 0:
                callee = pc + (inst.imm if m.pc_unit == "byte" else inst.imm >> 1)
                if callee in stops:
                    stop = {"reason": f"the program called {stops[callee]}", "pc": pc}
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
            if result.unknown_branch:
                roots = (state.reg_ids[inst.rs1], state.reg_ids[inst.rs2])
                state.pinned.update(roots)
                stop = {"reason": f"branch on an unknown value ({asm})", "pc": pc, "writes": _chain(state, roots, 12)}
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
                          "fields": [{"name": n, **st.to_json()} for n, st in site["fields"]],
                          "loops": [lp["id"] for lp in sorted(inner, key=lambda lp: len(lp["body"]))]})
    return {
        "schema": SCHEMA,
        "program": {"path": program.path, "sha256": program.sha256, "kind": program.kind,
                    "entry": program.symbol_at(entry_pc) or entry_pc,
                    "registers": {k: f"0x{v:x}" for k, v in (registers or {}).items()}},
        "target": {"design": target.design, "description": target.description, "facts": target.facts_dir,
                   "machine": {"xlen": m.xlen, "pc_unit": m.pc_unit, "delay_slots": m.delay_slots,
                               "extensions": m.extensions, "reset_zero": m.reset_zero,
                               "csr_storage": [f"0x{lo:x}-0x{hi:x}" for lo, hi in m.csr_storage]}},
        "status": {**stop, "steps": steps, "commands": sum(s_["count"] for s_ in sites.values()),
                   "registers": {_reg_name(target, r): v for r, v in enumerate(state.regs) if r and v is not None},
                   "events_kept": len(events), "truncated": len(events) >= max_events, "skipped_calls": skipped},
        "commands": _command_table(target, sites),
        "sites": site_rows,
        "loops": [{"id": lp["id"], "parent": lp["parent"], "header": lp["header"], "back_edges": lp["back_edges"],
                   "instructions": len(lp["body"]), "entries": lp["entries"], "iterations": lp["iterations"],
                   "commands": sum(s_["count"] for s_ in sites.values() if s_["pc"] in lp["body"]),
                   "text": texts.get(lp["header"])} for lp in loops],
        "events": events,
        "writes": {str(wid): {"pc": w.pc, "text": texts.get(w.pc, w.note), "sources": list(w.sources),
                              "value": w.value, "note": w.note} for wid, w in sorted(writes.items())},
    }


def _command_table(target: Target, sites: dict) -> dict:
    """Static facts per command name: role, RTL catalog entry, and each field's RTL slices."""
    table = {}
    for name in sorted({s["name"] for s in sites.values()}):
        pattern = next((p for p in target.patterns if p.name == name), None)
        fields = [{"name": f["name"], "from": f.get("from", "word"), "bits": f.get("bits"),
                   "rtl": _rtl_slices(target, f.get("from", "word"), *(f.get("bits") or [0, target.machine.xlen]))}
                  for f in target.formats.get(name, [])]
        table[name] = {"role": target.roles.get(name) or ("sync" if pattern is None else None),
                       "catalog": pattern.fact if pattern else None,
                       "pattern": f"mask 0x{pattern.mask:x} match 0x{pattern.match:x}" if pattern else None,
                       "defined_at": pattern.defined_at if pattern else None, "fields": fields}
    return table


def _record(state, target, program, pc, word, pattern, asm, native, sites, events, max_events) -> None:
    """Account one command execution at its site, and keep it as an event while under the limit."""
    name = pattern.name if pattern else asm.split()[0]
    site = sites.get(pc)
    specs = target.formats.get(name, [])
    used = {f.get("from", "word") for f in specs} - {"word"}
    registers = {} if native else {r: b for r, b in target.registers.items() if not specs or r in used}
    if site is None:
        site = sites[pc] = {"pc": pc, "name": name, "role": target.roles.get(name) or ("sync" if native else None),
                            "word": f"0x{word:08x}", "count": 0,
                            "operands": {r: (_reg_name(target, field_of(word, *b)), Stats()) for r, b in registers.items()},
                            "fields": [(f["name"], Stats()) for f in specs]}
    site["count"] += 1
    values = {}
    for r, bits in registers.items():
        index = field_of(word, *bits)
        values[r] = (state.regs[index], state.reg_ids[index], _reg_name(target, index))
        site["operands"][r][1].add(state.regs[index])
    field_values = []
    for spec, (_, stats) in zip(specs, site["fields"]):
        source = spec.get("from", "word")
        low, width = spec.get("bits") or [0, target.machine.xlen]
        whole = word if source == "word" else values.get(source, (None,))[0]
        value = None if whole is None else field_of(whole, low, width)
        stats.add(value)
        field_values.append(value)
    if len(events) < max_events:
        for _, wid, _ in values.values():
            state.pinned.add(wid)
        events.append({"seq": len(events), "pc": pc, "name": name,
                       "operands": {r: {"register": n, "value": v, "write": w} for r, (v, w, n) in values.items()},
                       "fields": field_values})


def _reg_name(target: Target, index: int) -> str:
    return REG_NAMES[index] if target.machine.xlen == 64 else f"x{index}"
