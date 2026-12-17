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
import json
import struct
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from string import ascii_letters

from merlin.common.text import identifier
from merlin.tools.cca.branch_constraints import BranchConstraints
from merlin.tools.cca.command_effects import CommandEffect, command_effects, effect_memories
from merlin.tools.cca.effects import (
    EffectError,
    Expr,
    constants,
    footprints,
    local_addresses,
    write_note,
)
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
from merlin.tools.cca.roles import bind_roles
from merlin.tools.circt.facts import FactSet

SCHEMA = "merlin.cca_lift"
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
    that selects each (``None`` for a form without a selector). ``register_operands`` retains the
    non-host register access, group size and operand domain from the joined ISA.
    """

    registers: dict[str, tuple[int, int, int | None]] = field(default_factory=dict)
    writes: tuple[tuple[int, int, int | None], ...] = ()
    fields: tuple[dict, ...] = ()
    forms: tuple[tuple[str, tuple | None], ...] = ()
    spec: str | None = None
    register_operands: tuple[dict, ...] = ()


@dataclass(frozen=True)
class HardwareLoop:
    """A command the accelerator unrolls from the configuration in one of ``slots`` banks.

    ``values`` are named expressions, in order, over the launch's fields, its bank's configuration
    (``<command>.<field>``, and ``<command>``, 1 once that command configured the bank) and the
    target's constants; ``shape``, ``addresses`` and ``strides`` name the values a loop operation
    shows. ``unrolls_to`` counts primitive commands by name, when ``unrolls_when`` holds. ``resets``
    gives the bank values the RTL sets when a loop retires and at reset; a bank holds them before its
    first launch and again after each. After a launch, the latest values of each ``overwrites``
    prefix are unknown when its condition holds or is unknown.
    """

    name: str
    configured_by: tuple[str, ...]
    slots: int
    values: tuple[tuple[str, Expr], ...]
    shape: tuple[str, ...] = ()
    addresses: tuple[str, ...] = ()
    strides: tuple[str, ...] = ()
    unrolls_to: tuple[tuple[str, Expr], ...] = ()
    unrolls_when: Expr | None = None
    overwrites: tuple[tuple[str, Expr], ...] = ()
    resets: tuple[tuple[str, int], ...] = ()
    source: str = ""


def _bank_names(banks: dict, layouts: dict) -> set[str]:
    """``<command>.<form>.<selector><value>.<field>`` for each selector value of each banked form."""
    out = set()
    for prefix, selector in banks.items():
        name, _, form = prefix.partition(".")
        fields = [f for f in layouts.get(name, Layout()).fields if f["name"].startswith(form + ".")]
        sel = next((f for f in fields if f["name"] == f"{form}.{selector}"), None)
        if sel is None:
            raise LiftError(f"config_banks: {prefix} has no field {selector!r}")
        out |= {f"{prefix}.{selector}{v}.{f['name'][len(form) + 1:]}" for v in range(1 << sel["bits"][1]) for f in fields}
    return out


def _hardware_loops(doc: dict, layouts: dict, names: set[str], common: set[str]) -> dict[str, HardwareLoop]:
    out = {}
    for name, d in doc.items():
        where = f"hardware_loops.{name}"
        for n in [name, *d["configured_by"], *d.get("unrolls_to", {})]:
            if n not in names:
                raise LiftError(f"{where} names {n!r}, which the RTL catalog does not decode")
        own = {f["name"] for f in layouts[name].fields} | set(layouts[name].registers)
        scope, values = own | common | set(d["configured_by"]), []
        resets = d.get("resets", {})
        for key, value in resets.items():
            if key.split(".", 1)[0] not in d["configured_by"] or key not in scope or type(value) is not int:
                raise LiftError(f"{where}: resets {key!r} is not an integer value of a configuring command")
        for key, text in d.get("values", {}).items():
            if key in own:
                raise LiftError(f"{where}: value {key!r} is also a field of {name}")
            values.append((key, Expr(text, scope)))
            scope = scope | {key}
        shown = {k: tuple(d.get(k, ())) for k in ("shape", "addresses", "strides")}
        for key in (k for keys in shown.values() for k in keys):
            if key not in scope:
                raise LiftError(f"{where} shows {key!r}, which is not one of its values")
        out[name] = HardwareLoop(name, tuple(d["configured_by"]), d.get("slots", 1), tuple(values), **shown,
                                 unrolls_to=tuple((k, Expr(t, scope)) for k, t in d.get("unrolls_to", {}).items()),
                                 unrolls_when=Expr(d["unrolls_when"], scope) if "unrolls_when" in d else None,
                                 overwrites=tuple((k, Expr(t, scope)) for k, t in d.get("overwrites", {}).items()),
                                 resets=tuple(resets.items()), source=d.get("source", ""))
    return out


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
    constants: dict = field(default_factory=dict)  # "sw.<key>", "config.<KEY>", "bytes.<format>" -> value
    memory_reads: dict = field(default_factory=dict)  # command name -> effects.Footprint
    hardware_loops: dict = field(default_factory=dict)  # command name -> HardwareLoop
    banks: dict = field(default_factory=dict)  # "<command>.<form>" -> the field whose value keys its latest values
    object_base: int = 0  # origin for relocatable ELF sections in the platform's address map
    effects: dict[str, CommandEffect] = field(default_factory=dict)
    effect_identity: dict = field(default_factory=dict)
    host_address_bits: int | None = None
    effect_sources: tuple[str, ...] = ()
    facts_sha256: str | None = None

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
    by_name = {op["name"]: op for op in instruction["operands"]}
    register_operands = tuple({**op, "domain": by_name.get(op["field"])}
                              for op in instruction.get("register_operands", ())
                              if op["register_file"] != host)
    return Layout(registers, tuple(writes), tuple(fields), tuple(forms), instruction["id"], register_operands)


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
    if doc.get("schema") != "merlin.cca_target":
        raise LiftError(f"{description}: expected schema merlin.cca_target")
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
        banks = doc.get("config_banks", {})
        banked = _bank_names(banks, layouts)
        common = ({f"{n}.{f['name']}" for n, layout in layouts.items() for f in layout.fields}
                  | {f"{n}.{register}" for n, layout in layouts.items() for register in layout.registers}
                  | set(constants(design)) | banked)
        loops = _hardware_loops(doc.get("hardware_loops", {}), layouts, names, common)
        values = {n: {k for k, _ in hl.values} for n, hl in loops.items()}
        writes = footprints(doc.get("memory_writes", {}), layouts, names, design, banked, values)
        reads = footprints(doc.get("memory_reads", {}), layouts, names, design, banked, values)
        local = local_addresses(doc["local_addresses"], design, facts) if "local_addresses" in doc else None
        named_memories = effect_memories(doc.get("effect_memories", {}), design, facts)
        operand_slices = {(fact.value["low"], fact.value["width"]): fact.id for fact in facts.of_kind("operand")
                          if fact.value["source"].rpartition(":")[2] == doc.get("sources", {}).get("word")}
        effects = command_effects(doc.get("command_effects", {}), local, layouts, common, reads, writes,
                                  named_memories, operand_slices=operand_slices, spec_constants=constants(design))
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
    host_address_bits = doc.get("host_address_bits", xlen)
    if type(host_address_bits) is not int or not xlen <= host_address_bits <= 64:
        raise LiftError(f"{description}: host_address_bits must be between XLEN and 64")
    object_base = m.get("object_base", 0)
    if type(object_base) is not int or not 0 <= object_base < (1 << xlen):
        raise LiftError(f"{description}: machine.object_base must be an unsigned {xlen}-bit byte address")
    slices: dict[str, list[dict]] = {}
    for fact in facts.of_kind("operand"):
        port = fact.value["source"].rpartition(":")[2]
        slices.setdefault(port, []).append({"id": fact.id, "low": fact.value["low"], "width": fact.value["width"],
                                            "names": fact.value["names"]})
    facts_sha256 = facts.digest()
    effect_identity = ({"binding_sha256": _sha256(json.dumps(doc, sort_keys=True).encode()),
                        "facts_sha256": facts_sha256} if effects else {})
    effect_sources = doc.get("effect_sources", ())
    if not isinstance(effect_sources, (list, tuple)) or any(not isinstance(source, str) for source in effect_sources):
        raise LiftError(f"{description}: effect_sources must list source references")
    return Target(facts.design, machine, patterns, layouts, doc.get("sources", {}), bind_roles(doc.get("roles", {}), names),
                  tuple(doc.get("skip_calls", ())), tuple(doc.get("stop_calls", ())), slices,
                  str(description), "" if isinstance(facts_dir, FactSet) else str(Path(facts_dir)), spec_info,
                  writes, local, constants(design), reads, loops, banks, object_base, effects, effect_identity,
                  host_address_bits, tuple(effect_sources), facts_sha256)


# ---- programs ---------------------------------------------------------------------------------

@dataclass
class Program:
    path: str
    sha256: str
    kind: str  # "elf", "object" (relocatable, placed by ``objects.py``) or "words"
    segments: list  # (base, bytes, label)
    symbols: dict  # name -> address
    words: list | None = None  # for word-addressed programs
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


def _atlas_li_words(source: str) -> tuple[int, ...] | None:
    """The Atlas assembler's one- or two-word expansion of a literal load."""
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
    """Load word-addressed hex and map optional assembly, including Atlas literal loads."""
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
            expansion = _atlas_li_words(code)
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
         path: ExecutedPath | None = None, buffers: dict | None = None, explore_branches: bool = False) -> dict:
    """Run ``program`` from ``entry`` and return its commands, loops and operand provenance.

    ``buffers`` maps an argument register to ``(name, bytes, address or None)``: a buffer of unknown
    contents, at the address given or one the lift chooses above the stack, whose address the
    register holds, such as an input or output pointer of a compiled function.

    ``assume_branches`` maps a branch's pc, or ``(pc, visit)`` for its visit-th execution, to the
    direction (taken or not) to follow when its operands are unknown; ``assume_jumps`` likewise gives
    the target of an indirect jump through an unknown register. ``path`` decides the rest as one
    execution went (:class:`Decisions`), and the lift stops where a transfer it computes leaves that
    path. A branch with known operands runs as computed.

    ``explore_branches`` relates comparisons of unchanged registers across assumed branches.
    """
    if type(max_events) is not int or max_events < 0:
        raise ValueError("max_events must be a nonnegative integer")
    m = target.machine
    state = State(m, regs=[0] * 32 if m.reset_zero else [0] + [None] * 31, reg_ids=[0] * 32,
                  image=program.segments, reg_versions=[0] * 32 if explore_branches else None)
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
    steps, stop, slot = 0, None, None  # slot: the redirect waiting for its delay slot
    decisions = Decisions(assume_branches, assume_jumps, path, count_visits=explore_branches)
    predicates = BranchConstraints() if explore_branches else None
    implications = []
    latest: dict[str, int | None] = {}  # "<command>.<field>" -> its value at the command's last execution
    latest_relative: set[str] = set()  # those of them computed from the chosen stack pointer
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
            event, values, fields, relative = _record(state, target, program, pc, word, pattern, asm, inst is not None,
                                                      sites, events, max_events)
            if event is not None and target.effects:
                event["host_writes_since_previous"] = host_writes
                host_writes = []
                if inst is not None:
                    event["effects"] = {"local_reads": [], "local_writes": [], "host_writes": {"ranges": []}}
            if inst is None and pattern is not None:
                name = pattern.name
                env = {**target.constants, **latest, **{r: v[0] for r, v in values.items()}, **fields}
                relative |= latest_relative
                hl = target.hardware_loops.get(name)
                if hl is not None:
                    in_slot = launches[name] % hl.slots
                    bank = banks[name][in_slot]
                    env, relative = _loop_env(hl, bank, env, relative)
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
                footprint = target.memory_writes.get(name)
                effect = read = None
                if footprint is not None:
                    effect = footprint.evaluate(env, (1 << (target.host_address_bits or m.xlen)) - 1)
                    keep = _kept(program, state, stack_top) if "unbounded" in effect else []
                    effect = _shown(effect, relative & footprint.names, stack_top)
                    if "unbounded" in effect or effect["ranges"]:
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
                if event is not None and target.effects:
                    declared = target.effects.get(name)
                    event["effects"] = (declared.evaluate(env, relative, read, effect) if declared is not None
                                        else {"unknown": f"{name} has no declared effects"})
                if hl is not None:
                    if len(operations) < max_events:
                        if event is not None:
                            event["loop"] = len(operations)
                        operations.append(_loop_operation(hl, len(operations), pc, event and event["seq"], in_slot, bank,
                                                          env, relative, fields, effect, read))
                    for prefix, condition in hl.overwrites:
                        if condition(env) != 0:  # holds, or unknown
                            for key in [k for k in latest if k.startswith(prefix + ".")]:
                                latest[key] = None  # executed, value now unknown
                    bank["values"].update(hl.resets)
                    bank["relative"] -= {k for k, _ in hl.resets}
                    for key, _ in hl.resets:
                        bank["pcs"].pop(key, None)
                    launches[name] += 1
                owner = configures.get(name)
                if owner is not None:
                    bank = banks[owner][launches[owner] % target.hardware_loops[owner].slots]
                    bank["values"].update({name: 1} | {f"{name}.{k}": v for k, v in fields.items()})
                    bank["relative"] = {k for k in bank["relative"] if not k.startswith(name + ".")}
                    bank["relative"] |= {f"{name}.{k}" for k in fields if k in relative}
                    bank["pcs"][name] = pc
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
            result = execute(state, pc, inst)
            if target.effects and len(events) < max_events and result.memory_write is not None:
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
    return {
        "schema": SCHEMA,
        "program": {"path": program.path, "sha256": program.sha256, "kind": program.kind,
                    "entry": program.symbol_at(entry_pc) or entry_pc,
                    "registers": {k: f"0x{v:x}" for k, v in (registers or {}).items()},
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


def _remember(target: Target, latest: dict, relative_keys: set, name: str, fields: dict, relative: set) -> None:
    """Keep a command's field values as the latest, and a banked form's also under its selector value."""
    keys = {f"{name}.{k}": k for k in fields}  # latest key -> field
    for prefix, selector in target.banks.items():
        command, _, form = prefix.partition(".")
        if command != name or f"{form}.{selector}" not in fields:
            continue
        value, head = fields[f"{form}.{selector}"], f"{prefix}.{selector}"
        if value is None:  # any bank may have changed
            for key in [k for k in latest if k.startswith(head) and k[len(head):len(head) + 1].isdigit()]:
                latest[key] = None
            continue
        keys |= {f"{head}{value}.{k[len(form) + 1:]}": k for k in fields if k.startswith(form + ".")}
    for key, f in keys.items():
        latest[key] = fields[f]
        (relative_keys.add if f in relative else relative_keys.discard)(key)


def _loop_env(hl: HardwareLoop, bank: dict, env: dict, relative: set) -> tuple[dict, set]:
    """A launch's environment: its bank's configuration in place of the latest, then its values in order."""
    own = set(hl.configured_by)
    env = {k: v for k, v in env.items() if k.split(".", 1)[0] not in own} | bank["values"]
    relative = {k for k in relative if k.split(".", 1)[0] not in own} | bank["relative"]
    for key, expr in hl.values:
        env[key] = expr(env)
        if expr.names & relative:
            relative = relative | {key}
    return env, relative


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


def _inputs(hl: HardwareLoop, key: str) -> set[str]:
    """The names a loop value depends on, through other values."""
    values, out, todo = dict(hl.values), set(), [key]
    while todo:
        name = todo.pop()
        if name in values:
            todo += [n for n in values[name].names if n not in out]
        out.add(name)
    return out


def _loop_operation(hl: HardwareLoop, index: int, pc: int, seq, slot: int, bank: dict, env: dict, relative: set,
                    fields: dict, writes: dict | None, reads: dict | None) -> dict:
    """One launch of a hardware loop, built from the configuration its bank held."""
    missing = [c for c in hl.configured_by if c not in bank["pcs"]]
    unknown = {}
    for key in (*hl.shape, *hl.addresses, *hl.strides):
        if key in relative:
            unknown[key] = "computed from the stack pointer the lift chose"
        elif env.get(key) is None:
            gone = sorted({n.split(".", 1)[0] for n in _inputs(hl, key)} & set(missing))
            unknown[key] = f"{', '.join(gone)} not issued for this slot" if gone else "an input is unknown"

    def show(keys):
        return {k: None if k in unknown else env[k] for k in keys}

    exact = 1 if hl.unrolls_when is None else hl.unrolls_when(env)
    counts = {k: None if not exact or expr.names & relative else expr(env) for k, expr in hl.unrolls_to}
    if hl.unrolls_to and not exact:
        unknown["unrolls_to"] = f"{hl.unrolls_when.text} {'is unknown' if exact is None else 'does not hold'}"

    return {"index": index, "command": hl.name, "pc": pc, "event": seq, "slot": slot,
            "configured_by": {c: bank["pcs"].get(c) for c in hl.configured_by}, "missing": missing,
            "shape": show(hl.shape), "addresses": show(hl.addresses), "strides": show(hl.strides),
            "flags": {k: None if k in relative else v for k, v in fields.items()}, "unknown": unknown,
            "writes": writes, "reads": reads,
            "unrolls_to": counts, "derived_from": hl.source}


def _record(state, target, program, pc, word, pattern, asm, native, sites, events, max_events):
    """Account one command execution at its site, and keep it as an event while under the limit.

    Returns the event (``None`` past the limit), the register operand values, the field values, and
    the names of the operands and fields computed from the stack pointer the lift chose, which are
    used for effects but recorded as unknown.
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
    return event, values, field_values, relative | {f["name"] for f, _ in site["fields"] if f["from"] in relative}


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
