"""Bind an ISA's encoded command layout and effects to a CIRCT command catalog.

Scheduling and CCA share this declaration. Loading it does not inspect or
execute any application code.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.contracts.hardware.completion import obligations
from merlin.contracts.isa.command_effects import (
    CommandEffect,
    command_effects,
    effect_memories,
)
from merlin.contracts.isa.command_roles import bind_roles
from merlin.contracts.isa.effect_expression import EffectError, Expr
from merlin.contracts.isa.effect_memory import (
    Footprint,
    constants,
    footprints,
    local_addresses,
)
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.host import HostMachine
from merlin.contracts.isa.launch_rows import BoundRows
from merlin.contracts.isa.plane_history import PlaneProgram
from merlin.contracts.isa.rotations import Partitioning
from merlin.contracts.isa.semantics import bind_storage, describe
from merlin.tools.circt.facts import FactSet

if TYPE_CHECKING:
    from ..model import Design
    from ..views import Record


class CommandBindingError(ValueError):
    """The spec, RTL or authored target command binding disagree."""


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
    limits: dict[str, range] = field(default_factory=dict)
    unavailable: frozenset[str] = frozenset()
    padded_registers: dict[str, tuple[dict, ...]] = field(default_factory=dict)

    def setting_error(self, form: str | None, fields: dict, relative: set) -> str | None:
        """An unknown selector cannot preserve old settings. Check only the selected bank."""
        if self.forms and form not in dict(self.forms):
            return "unknown configuration selector"
        if form in self.unavailable:
            return f"unavailable configuration form {form}"
        prefix = f"{form}." if len(self.forms) > 1 else ""
        for key, domain in self.limits.items():
            if key.startswith(prefix) and (key in relative or fields.get(key) not in domain):
                return f"invalid or unknown configuration field {key}"
        return None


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
    product_when: Expr | None = None
    overwrites: tuple[tuple[str, Expr], ...] = ()
    resets: tuple[tuple[str, int], ...] = ()
    source: str = ""
    product_order: tuple[str, ...] = ()
    visit_axes: tuple[tuple[str, ...], ...] = ()
    progress: Expr | None = None
    requires: Expr | None = None
    rotation: Partitioning | None = None
    local_rows: tuple[BoundRows, ...] = ()


def _bank_names(banks: dict, layouts: dict) -> set[str]:
    """``<command>.<form>.<selector><value>.<field>`` for each selector value of each banked form."""
    out = set()
    for prefix, selector in banks.items():
        name, _, form = prefix.partition(".")
        fields = [f for f in layouts.get(name, Layout()).fields if f["name"].startswith(form + ".")]
        sel = next((f for f in fields if f["name"] == f"{form}.{selector}"), None)
        if sel is None:
            raise CommandBindingError(f"config_banks: {prefix} has no field {selector!r}")
        out |= {f"{prefix}.{selector}{v}.{f['name'][len(form) + 1:]}" for v in range(1 << sel["bits"][1]) for f in fields}
    return out


def _hardware_loops(doc: dict, layouts: dict, names: set[str], common: set[str]) -> dict[str, HardwareLoop]:
    out = {}
    for name, d in doc.items():
        where = f"hardware_loops.{name}"
        for n in [name, *d["configured_by"], *d.get("unrolls_to", {})]:
            if n not in names:
                raise CommandBindingError(f"{where} names {n!r}, which the RTL catalog does not decode")
        own = {f["name"] for f in layouts[name].fields} | set(layouts[name].registers)
        scope, values = own | common | set(d["configured_by"]), []
        resets = d.get("resets", {})
        for key, value in resets.items():
            if key.split(".", 1)[0] not in d["configured_by"] or key not in scope or type(value) is not int:
                raise CommandBindingError(f"{where}: resets {key!r} is not an integer value of a configuring command")
        for key, text in d.get("values", {}).items():
            if key in own:
                raise CommandBindingError(f"{where}: value {key!r} is also a field of {name}")
            values.append((key, Expr(text, scope)))
            scope = scope | {key}
        shown = {k: tuple(d.get(k, ())) for k in ("shape", "addresses", "strides")}
        for key in (k for keys in shown.values() for k in keys):
            if key not in scope:
                raise CommandBindingError(f"{where} shows {key!r}, which is not one of its values")
        order = tuple(d.get("product_order", ()))
        if order and (len(order) != 3 or len(set(order)) != 3 or not set(order) <= d.get("unrolls_to", {}).keys()):
            raise CommandBindingError(f"{where}: expected setup, first and reuse commands with counts")
        axes = d.get("visit_axes", [])
        if not isinstance(axes, list) or (axes and not order) or any(
            not isinstance(axis, list) or len(axis) < 2 or
            any(not isinstance(k, str) or k not in scope for k in axis) for axis in axes
        ):
            raise CommandBindingError(f"{where}: invalid product visit axes")
        out[name] = HardwareLoop(name, tuple(d["configured_by"]), d.get("slots", 1), tuple(values), product_order=order, **shown,
                                 visit_axes=tuple(tuple(axis) for axis in axes),
                                 unrolls_to=tuple((k, Expr(t, scope)) for k, t in d.get("unrolls_to", {}).items()),
                                 unrolls_when=Expr(d["unrolls_when"], scope) if "unrolls_when" in d else None,
                                 product_when=Expr(d["product_when"], scope) if "product_when" in d else None,
                                 overwrites=tuple((k, Expr(t, scope)) for k, t in d.get("overwrites", {}).items()),
                                 local_rows=BoundRows.bind(d.get("local_rows", []), scope),
                                 resets=tuple(resets.items()), source=d.get("source", ""))
    return out


@dataclass
class Target:
    """A design's machine, command catalog, operand layouts and roles."""

    design: str
    machine: HostMachine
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
    reductions: dict[str, dict] = field(default_factory=dict)
    plane_program: PlaneProgram | None = None
    timing_isa: dict | None = None
    partial_updates: dict[str, dict[str, tuple[str, frozenset[str]]]] = field(default_factory=dict)

    def classify(self, word: int) -> Pattern | None:
        hits = [p for p in self.patterns if word & p.mask == p.match]
        return max(hits, key=lambda p: bin(p.mask).count("1")) if hits else None

    @property
    def formats(self) -> dict[str, list[dict]]:
        return {name: list(layout.fields) for name, layout in self.layouts.items() if layout.fields}


def _declared_layouts(doc: dict, names: set[str], catalog: str) -> dict[str, Layout]:
    """Layouts written in the target description: one register set for every command."""
    registers = {k: (v[0], v[1], None) for k, v in doc.get("registers", {}).items()}
    bit = doc["commands"].get("writes_rd_bit")
    writes = ((7, 5, bit),) if bit is not None else ()
    formats: dict[str, list[dict]] = {}
    for fmt in doc.get("formats", []):
        for name in fmt["names"]:
            if name not in names:
                raise CommandBindingError(f"format names {name!r}, which the RTL catalog {catalog} does not decode")
            formats[name] = [{"name": f["name"], "form": None, "from": f.get("from", "word"), "bits": f.get("bits")}
                             for f in fmt["fields"]]
    layouts = {}
    for name in names:
        fields = formats.get(name, [])
        used = {f["from"] for f in fields} - {"word"}
        layouts[name] = Layout({r: b for r, b in registers.items() if not fields or r in used}, writes, tuple(fields))
    return layouts


def _spec_layout(instruction: dict, host: str, state=None) -> Layout:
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
    limits = {}
    payloads = instruction.get("payloads", ())
    forms = []
    for payload in payloads:
        prefix = payload["name"] + "." if len(payloads) > 1 else ""
        for register in payload["registers"]:
            if register["register"] not in registers:
                raise CommandBindingError(f"{instruction['id']}: payload {payload['name']!r} reads {register['register']!r}, "
                                f"which is not a {host} operand of the instruction")
            fields += [{"name": prefix + f["name"], "form": payload["name"], "from": register["register"],
                        "bits": [f["offset"], f["width"]]} for f in register["fields"]]
            for f in register["fields"]:
                if f.get("step", 1) != 1 or "minimum" in f or "maximum" in f:
                    limits[prefix + f["name"]] = OperandField(**f).domain(xlen=f["width"])
        selector = payload.get("selector")
        if selector:
            reg = next(r for r in payload["registers"] if r["register"] == selector["register"])
            f = next(f for f in reg["fields"] if f["name"] == selector["field"])
            selector = (selector["register"], f["offset"], f["width"], selector["value"])
        forms.append((payload["name"], selector))
    by_name = {op["name"]: op for op in instruction["operands"]}
    register_operands = tuple({**op, "domain": by_name.get(op["field"]),
                               "state": (state or {}).get(op["register_file"])}
                              for op in instruction.get("register_operands", ())
                              if op["register_file"] != host)
    unavailable = frozenset(p["name"] for p in payloads if p.get("availability") in ("disabled", "reserved"))
    padded = {p["name"]: tuple(r for r in p["registers"] if "padding" in r) for p in payloads}
    return Layout(registers, tuple(writes), tuple(fields), tuple(forms), instruction["id"], register_operands,
                  limits, unavailable, padded)


def _selector_names(spec, by_bits, named, anonymous):
    """Supply labels only for exact, unique matches to unnamed RTL comparisons."""
    aliases = spec.get("aliases", {})
    physical = {instruction: alias for alias, instruction in aliases.items()}
    if len(physical) != len(aliases):
        raise CommandBindingError("ambiguous physical command alias")
    occupied = {p.name: (p.mask, p.match) for p in named}
    known = set(occupied.values())
    for pattern in anonymous:
        bits = pattern.mask, pattern.match
        if bits in known or bits not in by_bits:
            continue
        matches = by_bits[bits]
        if len(matches) != 1:
            raise CommandBindingError("unnamed RTL comparison matches multiple instructions")
        instruction = matches[0]["id"]
        name = physical.get(instruction, instruction)
        if name in occupied:
            raise CommandBindingError(f"{name}: conflicting named and unnamed RTL selector encodings")
        occupied[name] = bits
        known.add(bits)
        yield replace(pattern, name=name)


def _spec_layouts(spec: dict, description: Path, patterns: list[Pattern], field_mask: int, *,
                  anonymous=(), shared_only=False):
    """Layouts, the word bits outside the RTL catalog, and the host register width, from a description.

    A description's instruction joins the RTL commands with the same mask and match once the bits
    the RTL catalog does not cover are fixed; those bits must be the same in every instruction.
    """
    from merlin.contracts.io import load_design

    root = description.parent
    if root.name != "spec" or spec["path"] != "spec":
        root = root / spec["path"]
    design = load_design(root)
    instructions = design.isa["instructions"]
    fixed = ~field_mask & 0xFFFF_FFFF
    for ins in instructions:
        fixed &= ins["mask"]
    matches = {ins["match"] & fixed for ins in instructions}
    if len(matches) != 1:
        raise CommandBindingError(f"{spec['path']}: instructions differ in the bits the RTL catalog leaves out (mask 0x{fixed:x})")
    fixed_match = matches.pop()
    patterns = [replace(p, mask=p.mask | fixed, match=p.match | fixed_match) for p in patterns]
    by_bits = defaultdict(list)
    for ins in instructions:
        by_bits[(ins["mask"], ins["match"])].append(ins)
    unnamed = (replace(p, mask=p.mask | fixed, match=p.match | fixed_match) for p in anonymous)
    inferred = list(_selector_names(spec, by_bits, patterns, unnamed))
    patterns.extend(inferred)
    layouts, joined = {}, set()
    for p in patterns:
        for ins in by_bits.get((p.mask, p.match), ()):
            if p.name in layouts:
                raise CommandBindingError(f"{p.name}: the description gives two instructions with its encoding")
            layouts[p.name] = _spec_layout(ins, spec["host_registers"], design.isa.get("state"))
            joined.add(ins["id"])
    info = {"path": str(root), "target": design.name, "sha256": design.sha256,
            "host_registers": spec["host_registers"],
            "described_not_decoded": [i["id"] for i in instructions if i["id"] not in joined],
            "decoded_not_described": sorted({p.name for p in patterns} - set(layouts)),
            "names": {p.name: layouts[p.name].spec for p in patterns if p.name in layouts and layouts[p.name].spec != p.name}}
    if inferred:
        info["names_from_encoding"] = sorted(p.name for p in inferred)
    if shared_only:
        info["shared_only"] = True
    # Keep the spec snapshot with the lift. Reopening a recorded path during
    # analysis could silently substitute another revision of the design.
    info["semantics"] = {
        "source_hashes": design.source_hashes,
        "instructions": describe(design),
        "controllers": design.isa.get("controllers", {}),
        "formats": design.numerics.get("formats", {}),
        "elementwise_rules": design.numerics.get("elementwise", {}),
        "projection_formats": (design.numerics.get("policy") or {}).get("projection_formats", []),
        "state": design.isa.get("state", {}),
        "timing": design.software.get("timing", {}),
        "completion": obligations(design.software["programming"].get("writeback", {})),
        "row_ports": design.software["programming"].get("row_ports"),
        **({"bank_port": design.software["programming"]["bank_port"]}
           if "bank_port" in design.software["programming"] else {}),
        **({"dataflow": design.software["dataflow"]} if "dataflow" in design.software else {}),
        "registers": {i["id"]: [v for v in i.get("register_operands", ())
                                 if v["register_file"] != spec["host_registers"]]
                      for i in instructions if i["id"] in joined},
        "numerics_sha256": canonical_sha256(design.numerics),
        "mappings": design.software.get("mappings", {}),
        "elementwise": design.software.get("elementwise_mappings", {}),
        "reductions": {name: {"policy_sha256": canonical_sha256(rule), "operand": rule.get("operand"),
                              "reference_limit": rule.get("unsupported")}
                       for name, rule in design.numerics.get("reductions", {}).items()},
        "forms": {i["id"]: [{k: form.get(k) for k in ("name", "op", "effect", "reads", "writes", "covers",
                                                         "cases", "then", "registers")} |
                              {k: form[k] for k in ("isolate_when",) if k in form}
                             for form in i.get("payloads") or [i]] for i in instructions if i["id"] in joined},
    }
    if "stream" in design.isa:
        info["delay_slots"] = design.isa["stream"]["delay_slots"]
    for p in patterns:
        layouts.setdefault(p.name, Layout())
    return layouts, patterns, design, info


def binding_path(spec: Path) -> Path:
    """Resolve the hardware effect declaration of a design or spec directory."""
    root = Path(spec)
    if (root / "spec").is_dir():
        root = root / "spec"
    for name in ("command-binding.json", "isa.py"):
        if (root / name).is_file():
            return root / name
    return root / "command-binding.json"


def binding_document(description: Path) -> dict:
    """Expand a trusted design or read a data-only binding. Never import an external file."""
    from merlin.contracts.authored import _call_bundled, bundled

    path = Path(description)
    if path.is_dir():
        path = binding_path(path)
    if path.suffix != ".py":
        return json.loads(path.read_text())
    if path.name != "isa.py" or not bundled(path.parent) or path.is_symlink():
        raise CommandBindingError("only bundled designs may declare controllers in Python")
    return _call_bundled(path.parent, "command_binding")[0]


def _snapshot_origin(reference: Path, design, doc: dict) -> tuple[str, str]:
    """Only the caller may choose a package to attest a data-only snapshot."""
    from merlin.contracts.authored import _call_bundled, bundled

    reference = Path(reference).resolve()
    if not bundled(reference):
        raise CommandBindingError("select a bundled reference design")
    (source, binding), _ = _call_bundled(reference, "bound_design")
    # Preserve declaration order and distinguish integers, floats and booleans.
    views, snapshot = source.record(), design.record()
    if source.rtl is None or views != snapshot or json.dumps(views) != json.dumps(snapshot):
        raise CommandBindingError("snapshot differs from the reference design or has no RTL declaration")
    if json.dumps(binding) != json.dumps(doc):
        raise CommandBindingError("snapshot differs from the reference command binding")
    return source.rtl


def load_command_binding(description: Path, facts_dir: Path | FactSet, *, shared_only=False,
                         reference: Path | None = None) -> Target:
    """A design's target description, joined with its RTL facts and, when it names one, its design description.

    With ``spec``, the description's instructions give the host register width, the word bits the RTL
    catalog leaves out (such as an opcode decoded outside the accelerator), the registers
    each command reads and writes, and its operand fields and payload forms. ``facts_dir`` may be an
    already loaded :class:`FactSet`. For a flat export, supply its original bundled package as
    ``reference`` to check both the views and the ordered equations before joining RTL facts.
    """
    description = Path(description)
    if description.is_dir():
        description = binding_path(description)
    doc = binding_document(description)
    if reference is not None and (description.suffix != ".json" or doc.get("spec", {}).get("path") != "."):
        raise CommandBindingError("a reference requires an exported binding and its local snapshot")
    if doc.get("schema") not in {"merlin.command_binding", "merlin.cca_target", "merlin.isa_effects.v1"}:
        raise CommandBindingError(f"{description}: expected merlin.isa_effects.v1, merlin.command_binding or merlin.cca_target")
    facts = facts_dir if isinstance(facts_dir, FactSet) else FactSet.read(Path(facts_dir) / "facts.json")
    m = doc["machine"]
    cmd = doc["commands"]
    catalog = facts.get(cmd["catalog"])
    if catalog.kind != "command" or sum(f.id == catalog.id for f in facts.facts) != 1:
        raise CommandBindingError(f"{catalog.id}: expected one RTL command catalog")
    low, width = cmd["field"]
    from merlin.contracts.hardware.facts import FactDisagreement, command_patterns

    try:
        bits = command_patterns(catalog)
    except FactDisagreement as error:
        raise CommandBindingError(str(error)) from error
    rtl_width = catalog.value["field_width"]
    if low < 0 or width < 1 or low + width > 32 or low + rtl_width > 32:
        raise CommandBindingError(f"{catalog.id}: invalid command field placement")
    fixed_mask = fixed_match = 0
    if cmd.get("opcode") is not None:
        fixed_mask, fixed_match = 0x7F, cmd["opcode"]
    patterns: list[Pattern] = []
    anonymous: list[Pattern] = []
    decoded_in = set(cmd.get("decoded_in", ()))
    for entry in catalog.value["entries"]:
        if entry["compare"] != "==":
            continue
        if decoded_in and not decoded_in & set(entry["decoded_in"]):
            continue
        mask, match = bits[entry["pattern"]]
        selected = patterns if entry["name"] else anonymous
        selected.append(Pattern(entry["name"] or "", (mask << low) | fixed_mask, (match << low) | fixed_match,
                                catalog.id, entry["defined_at"]))
    # values the RTL accepts only through a range compare
    field_mask = ((1 << rtl_width) - 1) << low
    where = {e["name"].split()[-1]: e["defined_at"] for e in catalog.value["entries"] if e["name"]}
    for row in catalog.value.get("accepted", ()):
        word = row["value"] << low
        modules = {how.rpartition(" in ")[2] for how in row["how"]}
        if ((decoded_in and not decoded_in & modules)
                or any(word & p.mask & field_mask == p.match & field_mask for p in patterns)):
            continue
        if not row["name"] and not any(how.startswith("range ") and
                                       (not decoded_in or how.rpartition(" in ")[2] in decoded_in)
                                       for how in row["how"]):
            continue
        selected = patterns if row["name"] else anonymous
        selected.append(Pattern(row["name"] or "", field_mask | fixed_mask, word | fixed_match, catalog.id,
                                where.get(row["name"])))
    names = {p.name for p in patterns}
    spec_info, xlen, design = None, m.get("xlen"), None
    if "spec" in doc:
        if "formats" in doc or "registers" in doc or cmd.get("opcode") is not None or "writes_rd_bit" in cmd:
            raise CommandBindingError(f"{description}: with a spec, formats, registers, opcode and writes_rd_bit come from it")
        layouts, patterns, design, spec_info = _spec_layouts(doc["spec"], description, patterns,
                                                             ((1 << width) - 1) << low, anonymous=anonymous,
                                                             shared_only=shared_only)
        # A data-only target may borrow a word format. A controller binding
        # or an inferred hardware label must match the actual design and top.
        rtl = doc["spec"].get("rtl")
        origin = design.rtl if reference is None else _snapshot_origin(reference, design, doc)
        bound = (reference is not None or rtl is not None or doc["schema"] == "merlin.isa_effects.v1"
                 or spec_info.get("names_from_encoding"))
        if bound and ((facts.design, facts.top) != origin
                      or rtl is not None and (rtl.get("name"), rtl.get("top")) != origin):
            raise CommandBindingError("RTL selectors require matching design and top")
        if bound:
            if width != rtl_width:
                raise CommandBindingError(f"{catalog.id}: RTL selector width differs from the instruction encoding")
            aliases = doc["spec"].get("aliases", {})
            for label, instruction in spec_info["names"].items():
                if aliases.get(label) != instruction:
                    raise CommandBindingError(f"{label}: RTL selector conflicts with {instruction}")
        if spec_info.get("names_from_encoding"):
            names = {p.name for p in patterns}
        if xlen is not None and xlen != design.isa["xlen"]:
            raise CommandBindingError(f"{description}: machine xlen {xlen} differs from the description's {design.isa['xlen']}")
        xlen = design.isa["xlen"]
    else:
        layouts = _declared_layouts(doc, names, catalog.id)
    if doc["schema"] == "merlin.isa_effects.v1":
        from merlin.contracts.isa.controller import controller_binding

        if design is None or doc["spec"].get("rtl", {}).get("name", design.name) != facts.design:
            raise CommandBindingError("controller effects require a matching ISA and RTL design")
        doc = controller_binding(doc, design, layouts)
        # A decoded word can be outside the compiler subset. Preserve the
        # identity for auditing, but never infer that it leaves memory intact.
        from merlin.contracts.isa.policy import forbidden

        restricted = forbidden(design)
        opaque = [name for name, layout in layouts.items()
                  if layout.spec in restricted and name not in doc.get("hardware_loops", {})
                  and name not in doc["command_effects"]]
        if opaque:
            for role in doc["roles"]:
                doc["roles"][role] = [name for name in doc["roles"][role] if name not in opaque]
            doc["roles"]["unsupported"] = opaque
            for name in opaque:
                doc["memory_writes"][name] = {"unbounded": f"{name} has no declared execution model"}
    try:
        banks = doc.get("config_banks", {})
        common, loops, reads, writes, planes = _equations(design, doc, layouts, names)
        local = local_addresses(doc["local_addresses"], design, facts) if "local_addresses" in doc else None
        missing_storage: dict[str, tuple[str, ...]] = {}
        named_memories = effect_memories(doc.get("effect_memories", {}), design, facts, missing=missing_storage)
        operand_slices = {(fact.value["low"], fact.value["width"]): fact.id for fact in facts.of_kind("operand")
                          if fact.value["source"].rpartition(":")[2] == doc.get("sources", {}).get("word")}
        effects = command_effects(doc.get("command_effects", {}), local, layouts, common, reads, writes,
                                  named_memories, operand_slices=operand_slices, spec_constants=constants(design),
                                  missing_storage=missing_storage)
    except (EffectError, KeyError) as error:
        raise CommandBindingError(f"{description}: {error}") from None
    if spec_info is None and (local is not None or {"register_storage", "image_format", "dataflow"} & doc.keys()):
        raise CommandBindingError("physical storage and dataflow require a design specification")
    if local is not None and spec_info is not None:
        spec_info["local_memories"] = {mem.name: mem.to_json() for mem in local.memories}
    if spec_info is not None and not shared_only:
        for abi in ("word_image", "block_object"):
            if abi in doc:
                spec_info[abi] = doc[abi]
    if "register_storage" in doc and spec_info is not None:
        spec_info["register_storage"] = doc["register_storage"]
    if "image_format" in doc and spec_info is not None:
        spec_info["image_format"] = doc["image_format"]
    if "dataflow" in doc and spec_info is not None:
        from merlin.contracts.hardware.facts import storage_resource_provenance

        profile = doc["dataflow"]
        if (not isinstance(profile, dict) or not isinstance(profile.get("profile"), str)
                or profile.keys() - {"profile", "model_limits", "protocol"} or not effects or design is None):
            raise CommandBindingError(f"{description}: dataflow needs a profile, command effects and a spec")
        try:
            provenance = storage_resource_provenance(design, facts)
        except FactDisagreement as error:
            raise CommandBindingError(str(error)) from error
        spec_info["dataflow"] = {
            **profile, "configuration": design.software["configuration"], "formats": design.numerics["formats"],
            "storage_resources": design.software.get("storage_resources", {}), "storage_sources": provenance,
        }
    csrs = tuple((int(lo, 0), int(hi, 0)) for lo, _, hi in (r.partition("-") if "-" in r else (r, "", r)
                                                             for r in m.get("csr_storage", ())))
    slots = m.get("delay_slots", (spec_info or {}).get("delay_slots", 0))
    if slots not in (0, 1):
        raise CommandBindingError(f"{description}: scalar lifting supports zero or one branch delay slot")
    extensions = HostMachine.extended(m.get("extensions", ""), design.software if design else {})
    machine = HostMachine(xlen, m.get("pc_unit", "byte"), slots, extensions, m.get("reset_zero", False), csrs)
    host_address_bits = doc.get("host_address_bits", xlen)
    if type(host_address_bits) is not int or not xlen <= host_address_bits <= 64:
        raise CommandBindingError(f"{description}: host_address_bits must be between XLEN and 64")
    object_base = m.get("object_base", 0)
    if type(object_base) is not int or not 0 <= object_base < (1 << xlen):
        raise CommandBindingError(f"{description}: machine.object_base must be an unsigned {xlen}-bit byte address")
    slices: dict[str, list[dict]] = {}
    for fact in facts.of_kind("operand"):
        port = fact.value["source"].rpartition(":")[2]
        slices.setdefault(port, []).append({"id": fact.id, "low": fact.value["low"], "width": fact.value["width"],
                                            "names": fact.value["names"]})
    facts_sha256 = facts.digest()
    effect_identity = ({"binding_sha256": sha256_bytes(json.dumps(doc, sort_keys=True).encode()),
                        "facts_sha256": facts_sha256} if effects else {})
    effect_sources = doc.get("effect_sources", ())
    if not isinstance(effect_sources, (list, tuple)) or any(not isinstance(source, str) for source in effect_sources):
        raise CommandBindingError(f"{description}: effect_sources must list source references")
    target = Target(facts.design, machine, patterns, layouts, doc.get("sources", {}), bind_roles(doc.get("roles", {}), names),
                  tuple(doc.get("skip_calls", ())), tuple(doc.get("stop_calls", ())), slices,
                  str(description), "" if isinstance(facts_dir, FactSet) else str(Path(facts_dir)), spec_info,
                  writes, local, constants(design), reads, loops, banks, object_base, effects, effect_identity,
                  host_address_bits, tuple(effect_sources), facts_sha256)
    target.plane_program = planes
    if spec_info and "bank_port" in spec_info["semantics"]:
        target.timing_isa = design.isa
    if spec_info:
        bind_storage(spec_info["semantics"]["instructions"], target)
    return target


def check_equations(design, binding: dict, aliases: dict[str, str]) -> None:
    """Resolve controller and host-transfer equations before RTL is available.

    The physical catalog still independently joins names by mask and match.
    """
    checked_binding(design, binding, aliases)


def checked_binding(design: Design, binding: Record, aliases: dict[str, str]) -> tuple[
    Record, dict[str, Layout], dict[str, HardwareLoop], dict[str, Footprint], dict[str, Footprint]
]:
    """Reuse the same resolved lexical scopes for lint, inspection and command analysis."""
    host = binding["spec"]["host_registers"]
    layouts = {op["id"]: _spec_layout(op, host, design.isa.get("state"))
               for op in design.isa["instructions"]}
    for name, instruction in aliases.items():
        if name in layouts or instruction not in layouts:
            raise CommandBindingError(f"invalid command alias {name} for {instruction}")
        layouts[name] = layouts.pop(instruction)
    if binding["schema"] == "merlin.isa_effects.v1":
        from .controller import controller_binding
        binding = controller_binding(binding, design, layouts)
    from .semantics import check_loop

    _, loops, reads, writes, _ = _equations(design, binding, layouts, set(layouts))
    for command, loop in loops.items():
        check_loop(command, loop, design.isa.get("controllers", {}).get(layouts[command].spec))

    return binding, layouts, loops, reads, writes


def _equations(design, doc: dict, layouts: dict[str, Layout], names: set[str]) -> tuple:
    """Use exactly the same lexical scopes in the editor and the physical binding."""
    banks = doc.get("config_banks", {})
    banked = _bank_names(banks, layouts)
    common = ({f"{n}.{f['name']}" for n, layout in layouts.items() for f in layout.fields}
              | {f"{n}.{register}" for n, layout in layouts.items() for register in layout.registers}
              | set(constants(design)) | banked)
    loops = _hardware_loops(doc.get("hardware_loops", {}), layouts, names, common)
    for name, loop in loops.items():
        rule = design.isa.get("controllers", {}).get(layouts[name].spec, {}) if design is not None else {}
        for use in loop.local_rows:
            memory = design.software["memories"].get(use.store, {}) if design else {}
            if memory.get("address_unit", {}).get("kind") != "local_row":
                raise CommandBindingError(f"{name}: expected row-addressed memory {use.store}")
        if "requires" in rule:
            inputs = {field["name"] for field in layouts[name].fields}
            guard = Expr(rule["requires"], common | set(loop.configured_by) | inputs)
            loops[name] = replace(loop, requires=guard)
        if "progress" in rule:
            guard = Expr(rule["progress"], {field["name"] for field in layouts[name].fields})
            loops[name] = replace(loops[name], progress=guard)
        if "rotation" in rule:
            scope = common | {field["name"] for field in layouts[name].fields}
            rotation = Partitioning.bind(rule["rotation"], loop.slots, scope)
            rotation.check_capacity(design.software["memories"])
            loops[name] = replace(loops[name], rotation=rotation)
    values = {n: {k for k, _ in hl.values} for n, hl in loops.items()}
    writes = footprints(doc.get("memory_writes", {}), layouts, names, design, banked, values)
    reads = footprints(doc.get("memory_reads", {}), layouts, names, design, banked, values)
    for name, loop in loops.items():
        if loop.requires:
            guards = [loop.unrolls_when, *(use.requires for use in loop.local_rows)]
            guards.extend(side[name].requires for side in (reads, writes) if name in side and not side[name].unbounded)
            if any(not check or not check.includes(loop.requires) for check in guards):
                raise CommandBindingError(f"{name}: launch expansion omits a required setting condition")
    return common, loops, reads, writes, PlaneProgram.bind(design, doc, layouts, common, values)
