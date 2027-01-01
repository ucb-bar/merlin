"""Build the :class:`Machine` a schedule is written against from a design description.

The design's software view supplies the memories (rows, row bytes, banks), which store a
mapping accumulates into, the square tile a stationary mapping addresses, the hazard
policy, the wait instructions and any declared parallel hierarchy. RTL facts from
``merlin circt`` are compared with them wherever both speak:

- A memory binds its named RTL storage, or a unique authored geometry for an unnamed port.
  An RTL word is what one write addresses. Memories written together at one address are
  slices of one word, side by side.
  When one RTL word is one declared row, the word width fixes the row's element width, the RTL
  arrays are the banks and their depth the rows per bank: a declared bank count must equal it, and
  an undeclared one is taken from it. When a row spans several RTL words, the facts do not say
  which arrays it spans.
- The square stationary tile joins the two-dimensional square RTL compute arrays.
- Explicit storage resources are checked against their named RTL facts. Resources do not
  enter the allocatable memory list.
- With a target command binding, each instruction of the design
  joins the RTL command of equal mask and match (:func:`merlin.contracts.isa.command_binding.load_command_binding`).
  The machine records which instructions the RTL decodes; one a mapping, a readout or a wait
  names must be decoded.

A design whose mappings, readouts or waits name an instruction its ISA forbids compilers to emit
(``isa.<instruction>.compiler_use``, :mod:`merlin.contracts.isa.policy`) is refused; the machine
carries the forbidden instructions so kernel checks and emission refuse them too. An instruction
marked allowed, or not marked, is not refused.

A disagreement raises with both values and their sources, agreement is recorded in the machine's
provenance, and a quantity neither source determines is an :class:`Unknown` with its reason.
"""

from __future__ import annotations

from pathlib import Path

from merlin.compiler.schedule.machine import (
    GeometryDisagreement,
    Hierarchy,
    Level,
    Machine,
    Memory,
    Sync,
    Unit,
    Unknown,
)
from merlin.contracts.hardware.facts import (
    FactDisagreement,
    check_identity,
    check_storage_ids,
    register_views,
    storage_fact,
    storage_resource_provenance,
)
from merlin.contracts.hardware.traits import derive as derive_traits
from merlin.contracts.hardware.traits import hazard_resolution
from merlin.contracts.isa.command_binding import Target, load_command_binding
from merlin.contracts.isa.policy import ForbiddenInstruction, forbidden, instruction_uses, refuse
from merlin.tools.circt.facts import FactSet

_COMPUTE_KINDS = (
    ("systolic", "systolic"), ("outer_product", "spatial"), ("reduction_tree", "spatial"),
    ("vector", "vector"), ("simt", "simt"), ("scalar", "scalar"),
)


class DecodeDisagreement(GeometryDisagreement):
    """The design relies on an instruction its RTL does not decode, or binds commands of another design."""


def load_facts(source) -> FactSet | None:
    """RTL facts from a :class:`FactSet`, a ``facts.json`` file or a ``merlin circt`` output directory."""
    if source is None or isinstance(source, FactSet):
        return source
    path = Path(source)
    return FactSet.read(path / "facts.json" if path.is_dir() else path)


def _hazard(programming: dict) -> tuple[str | None, tuple[Unknown, ...]]:
    policy = programming.get("hazard_policy") or ""
    resolution = hazard_resolution(policy)
    if resolution:
        return resolution, ()
    return None, (Unknown("hazard_resolution", f"software.programming.hazard_policy is {policy or 'absent'}"),)


def _accumulating(sw: dict) -> set[str]:
    return {m["result_storage"] for m in (sw.get("mappings") or {}).values()
            if m.get("result_storage") and m.get("result_storage") != m.get("operand_storage")}


def _array_edge(design, traits) -> tuple[int | None, tuple[Unknown, ...], str]:
    """The square edge a stationary mapping's tile and its operand store rows share."""
    if "systolic" not in traits.present:
        return None, (), ""
    edges = set()
    for key, mapping in design.software["mappings"].items():
        tile = mapping.get("tile") or []
        operand = design.software["memories"].get(mapping.get("operand_storage"), {})
        if len(tile) == 3 and tile[0] == tile[1] and operand.get("row_elements") in (tile[0], None):
            edges.add(tile[0])
    if len(edges) == 1:
        return edges.pop(), (), "software.mappings[*].tile"
    return None, (Unknown("array_edge", f"stationary mappings declare tiles with edges {sorted(edges)}"),), ""


def _banks(name: str, memory: Memory, record: dict, facts: FactSet | None) -> tuple[int | None, list[Unknown], dict]:
    """Resolve the same physical storage as the public hardware facts."""
    declared, key = memory.banks, f"memory.{name}"
    if facts is None:
        unresolved = [Unknown("memory.banks", "the design leaves the bank partition unresolved", name)]
        return declared, unresolved if declared is None else [], {}
    try:
        fact = storage_fact(record, facts)
    except FactDisagreement as error:
        raise GeometryDisagreement(str(error)) from error
    if fact is None:
        note = (f"rtl: missing storage fact {record['rtl_fact']}" if record.get("rtl_fact")
                else f"rtl: no unique authored storage geometry for {memory.nbytes} bytes")
        unresolved = [Unknown("memory.banks", f"the design leaves the bank partition unresolved; {note}", name)]
        return declared, unresolved if declared is None else [], {key: note}
    value = fact.value
    arrays = value["instances"] * value["banks"]
    if (memory.nbytes is None or value["total_bytes"] != memory.nbytes
            or arrays * value["depth"] * value["width"] != memory.nbytes * 8):
        raise GeometryDisagreement(f"memory {name!r}: expected {memory.nbytes} bytes, inconsistent geometry in {fact.id}")
    shape = f"{value['instances']} instance(s) x {value['banks']} bank(s) x {value['depth']} x {value['width']} bits"
    if value["slices"] > 1:
        shape += f", each word {value['slices']} memories side by side"
    provenance = {key: f"rtl:{fact.id} ({memory.nbytes} bytes)"}
    row_bits = memory.row_bytes * 8 if memory.row_bytes is not None else None
    if value["width"] != row_bits:
        if record.get("rtl_fact"):
            raise GeometryDisagreement(
                f"memory {name!r}: a declared row is {row_bits} bits but {fact.id} has {value['width']} bits")
        note = (f"a declared row is {row_bits} bits and rtl:{fact.id} is {shape}; which of its arrays a row "
                "spans is not in the facts")
        if declared is None:
            return None, [Unknown("memory.banks", f"the design leaves the bank partition unresolved; {note}", name)], provenance
        provenance[f"{key}.banks"] = f"software.memories.{name}.banks; not compared: {note}"
        return declared, [], provenance
    provenance[f"{key}.row_bits"] = (f"{row_bits} = software.memories.{name}.row_elements x "
                                     f"numerics.formats.{record['format']}.bits = rtl:{fact.id} width")
    if declared is None:
        provenance[f"{key}.banks"] = f"rtl:{fact.id} ({shape})"
        return arrays, [], provenance
    if declared != arrays:
        raise GeometryDisagreement(
            f"memory {name!r}: the design declares {declared} banks (software.memories.{name}.banks) but RTL "
            f"storage fact {fact.id} is {shape}, {arrays} arrays of {value['depth']} rows; one of the two is stale")
    provenance[f"{key}.banks"] = f"software.memories.{name}.banks = rtl:{fact.id} ({shape})"
    return declared, [], provenance


def _check_edge(edge: int, facts: FactSet) -> str:
    """The square RTL compute arrays of edge ``edge``; raise when every square array has another edge."""
    arrays = [(f.id, list(f.value.get("shape") or [])) for f in facts.of_kind("compute")]
    square = [(i, s) for i, s in arrays if len(s) == 2 and s[0] == s[1]]
    matching = [i for i, s in square if s[0] == edge]
    if matching:
        return ",".join(matching)
    if square:
        found = "; ".join(f"{i} is {s[0]}x{s[1]}" for i, s in square)
        raise GeometryDisagreement(
            f"the design's stationary tile edge is {edge} (software.mappings[*].tile) but every square RTL "
            f"compute array has another edge: {found}; one of the two is stale")
    others = "; ".join(f"{i} {'x'.join(map(str, s)) or '?'}" for i, s in arrays)
    return f"no square two-dimensional RTL compute array ({others or 'no compute facts'})"


def _named_instructions(design) -> set[str]:
    """Instructions the design's mappings, readouts and waits are written with."""
    return set(instruction_uses(design))


def _decoded(design, facts: FactSet, commands):
    """Each instruction of ``design`` -> the RTL command decoding its encoding, or None."""
    target = commands if isinstance(commands, Target) else load_command_binding(commands, facts)
    if target.design != facts.design:
        raise ValueError(f"the command binding was loaded with RTL facts of {target.design!r}, not {facts.design!r}")
    if isinstance(commands, Target) and target.facts_sha256 != facts.digest():
        raise DecodeDisagreement(f"the command binding {target.description} was loaded with different RTL facts")
    if target.spec is None:
        raise ValueError(f"{target.description}: the command binding names no design description, so its commands "
                         "cannot be joined with instruction ids")
    if target.spec["sha256"] != design.sha256:
        raise DecodeDisagreement(
            f"the command binding {target.description} joins RTL commands with design {target.spec['sha256'][:12]} "
            f"({target.spec['path']}) but the machine is built from design {design.sha256[:12]}")
    catalog = ",".join(sorted({p.fact for p in target.patterns}))
    decoded: dict[str, str | None] = {ins["id"]: None for ins in design.isa["instructions"]}
    for name, layout in target.layouts.items():
        if layout.spec:
            decoded[layout.spec] = name
    missing = sorted(i for i in _named_instructions(design) if decoded.get(i) is None)
    if missing:
        raise DecodeDisagreement(
            f"the design's mappings, readouts or waits use {missing}, but RTL command catalog {catalog} decodes no "
            "command with their mask and match; the description or the RTL is stale")
    provenance = {"instructions": f"{sum(v is not None for v in decoded.values())}/{len(decoded)} decoded by "
                                  f"rtl:{catalog} via {target.description}",
                  "instructions.rtl_facts_sha256": target.facts_sha256}
    if target.spec["decoded_not_described"]:
        provenance["instructions.rtl_only"] = ",".join(target.spec["decoded_not_described"])
    return decoded, provenance, target


def from_design(design, facts=None, commands=None) -> Machine:
    """The machine of ``design`` (a :class:`merlin.contracts.Design`), checked against RTL ``facts``.

    ``facts`` is a :class:`merlin.tools.circt.facts.FactSet` for the same hardware, or a path that
    :func:`load_facts` reads. ``commands`` binds the RTL command catalog to instruction words: a
    target command description or a loaded
    :class:`merlin.contracts.isa.command_binding.Target`; it needs ``facts``.
    """
    facts = load_facts(facts)
    if facts is not None:
        try:
            check_identity(design, facts)
        except FactDisagreement as error:
            raise DecodeDisagreement(str(error)) from error
    if commands is not None and facts is None:
        raise ValueError("a command binding is checked against RTL facts; pass facts as well")
    sw = design.software
    try:
        check_storage_ids(sw, facts)
    except FactDisagreement as error:
        raise GeometryDisagreement(str(error)) from error
    policy = forbidden(design)
    refuse(policy, instruction_uses(design), f"design {design.name}")
    traits = derive_traits(design)
    programming = sw.get("programming") or {}
    hazard, unknowns = _hazard(programming)
    unknowns = list(unknowns)
    provenance = {"design": design.sha256, "traits": ",".join(sorted(traits.present))}

    accumulating = _accumulating(sw)
    memories = []
    views = register_views(sw)
    if views:
        unknowns.append(Unknown("register.capacity", "register ports do not declare allocatable physical capacity"))
    for name in sw.get("memories") or {}:
        if name in views:
            continue
        record = design.memory(name)
        memory = Memory(name=name, rows=record.get("rows"), row_bytes=record.get("row_bytes"),
                        banks=record.get("banks"), accumulates=name in accumulating,
                        source=f"software.memories.{name}")
        banks, bank_unknowns, bank_provenance = _banks(name, memory, record, facts)
        unknowns.extend(bank_unknowns)
        provenance.update(bank_provenance)
        if banks != memory.banks:
            memory = Memory(name=name, rows=memory.rows, row_bytes=memory.row_bytes, banks=banks,
                            accumulates=memory.accumulates, source=f"{memory.source}; banks from rtl")
        memories.append(memory)

    edge, edge_unknowns, edge_source = _array_edge(design, traits)
    unknowns.extend(edge_unknowns)
    if edge is not None:
        provenance["array_edge"] = edge_source
        if facts is not None:
            provenance["array_edge.rtl"] = _check_edge(edge, facts)

    kind = next((k for trait, k in _COMPUTE_KINDS if trait in traits.present), None)
    units = []
    if kind is None:
        units.append(Unit("compute", "unknown", "issue"))
        unknowns.append(Unknown("unit.kind", traits.unknown.get("compute", "no compute trait derived"), "compute"))
    else:
        units.append(Unit("compute", kind, "issue"))
    if "explicit_dma" in traits.present:
        units.append(Unit("transfer", "dma", "issue"))

    waits = tuple(programming.get("wait_instructions") or ())
    syncs = []
    decoded: dict[str, str | None] = {}
    if facts is not None:
        provenance["facts"] = f"{facts.design}:{facts.top}"
        provenance["rtl_sha256"] = facts.digest()
        if commands is None:
            unknowns.append(Unknown("instructions.decoded", "RTL facts came without a command binding, "
                                    "so instruction encodings were not joined with RTL commands"))
        else:
            decoded, decode_provenance, target = _decoded(design, facts, commands)
            provenance.update(decode_provenance)
            instructions = {ins["id"]: ins for ins in design.isa["instructions"]}

            def completion_field(effect, role):
                if (effect is None or effect.scope == "operand_only" or effect.unmodeled_register_files
                        or (role == "completes" and effect.requires is not None)):
                    return None
                expression = getattr(effect, role)
                return expression.text if expression is not None and expression.text.isidentifier() else None

            def scope_domain(instruction, name):
                spec = instructions[instruction]
                if any(reg["field"] == name for reg in spec.get("register_operands", ())):
                    return None
                field = next((operand for operand in spec["operands"] if operand["name"] == name), None)
                if field is None:
                    return None
                return (instruction, field.get("minimum", 0), field.get("maximum", (1 << field["width"]) - 1),
                        field.get("step", 1))

            issued = {name: target.effects[command] for name, command in decoded.items()
                      if command in target.effects and completion_field(target.effects[command], "issues")}
            for instr in waits:
                channel = completion_field(target.effects.get(decoded[instr]), "completes")
                if channel is None:
                    unknowns.append(Unknown("sync.completion", "no qualified completion scope", instr))
                    continue
                domain = scope_domain(instr, channel)
                controller = design.isa.get("controllers", {}).get(instr, {})
                sources = {name: source for name, effect in issued.items()
                           if effect.issues.text == channel and (source := scope_domain(name, channel)) is not None}
                if controller.get("kind") == "wait":
                    members = set(controller["issues"])
                    if controller["channel"] != channel or not members <= sources.keys():
                        raise DecodeDisagreement(f"{instr}: channel effects disagree with the wait controller")
                    sources = {name: sources[name] for name in members}
                if domain is None or not sources:
                    unknowns.append(Unknown("sync.completion", "no ISA domain for a matched constant completion scope", instr))
                    continue
                producers = tuple(sorted(sources))
                requirements = tuple(
                    (name, expr.text, tuple(sorted(expr.names)))
                    for name in producers if (expr := issued[name].requires) is not None
                )
                operands = {operand for _, _, names in requirements for operand in names}
                constants = tuple(sorted((name, value) for name, value in target.constants.items() if name in operands))
                syncs.append(Sync(instr, "completion", scope=channel, source="command effects", producers=producers,
                                  ring_slots=controller.get("ring_slots"),
                                  producer_requirements=requirements, constants=constants,
                                  scope_domains=(domain, *(sources[name] for name in producers))))
    if commands is None:
        unknowns.extend(Unknown("sync.completion", "no RTL command effects binding", instr) for instr in waits)
    try:
        provenance.update(storage_resource_provenance(design, facts))
    except FactDisagreement as error:
        raise GeometryDisagreement(str(error)) from error
    hierarchy = Hierarchy(tuple(Level(level["name"], level.get("extent"))
                                for level in programming.get("hierarchy") or ()))
    return Machine(target=design.name, hazard_resolution=hazard, units=tuple(units), memories=tuple(memories),
                   hierarchy=hierarchy, syncs=tuple(syncs), array_edge=edge, decoded=decoded,
                   forbidden={instruction: rule.why() for instruction, rule in policy.items()},
                   unknowns=tuple(unknowns), provenance=provenance)


__all__ = ["DecodeDisagreement", "ForbiddenInstruction", "from_design", "load_facts"]
