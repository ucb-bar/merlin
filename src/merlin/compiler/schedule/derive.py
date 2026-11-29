"""Build the :class:`Machine` a schedule is written against from a design description.

The design's software view supplies the memories (rows, row bytes, banks), which store a
mapping accumulates into, the square tile a stationary mapping addresses, the hazard
policy and the wait instructions. Optional RTL facts from ``merlin circt`` are compared
with the declared storage and array shape; a disagreement raises, and agreement is
recorded in the machine's provenance. A quantity neither source determines is an
:class:`Unknown` with its reason.
"""

from __future__ import annotations

from merlin.compiler.schedule.kernel_ir.machine import (
    GeometryDisagreement,
    Machine,
    Memory,
    Sync,
    Unit,
    Unknown,
)
from merlin.contracts.traits import derive as derive_traits

_COMPUTE_KINDS = (("systolic", "systolic"), ("vector", "vector"), ("simt", "simt"), ("scalar", "scalar"))


def _hazard(programming: dict) -> tuple[str | None, tuple[Unknown, ...]]:
    policy = programming.get("hazard_policy") or ""
    if "software" in policy:
        return "explicit", ()
    if any(word in policy for word in ("hardware", "reservation", "interlock")):
        return "interlocked", ()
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


def _check_storage(memory: Memory, facts) -> str | None:
    """The fact id whose banks and bytes equal ``memory``, or None when no fact speaks to it."""
    for fact in (facts.of_kind("storage") if facts is not None else ()):
        value = fact.value
        if memory.banks and value["banks"] * value["instances"] == memory.banks and memory.nbytes == value["total_bytes"]:
            return fact.id
    return None


def _check_edge(edge: int, facts) -> str | None:
    for fact in (facts.of_kind("compute") if facts is not None else ()):
        shape = fact.value.get("shape") or []
        if len(shape) == 2 and shape[0] == shape[1]:
            if shape[0] != edge:
                raise GeometryDisagreement(
                    f"the design's stationary tile edge is {edge} but RTL compute fact {fact.id} is a "
                    f"{shape[0]}x{shape[1]} array; one of the two is stale")
            return fact.id
    return None


def from_design(design, facts=None) -> Machine:
    """The machine of ``design`` (a :class:`merlin.contracts.Design`), checked against ``facts``.

    ``facts`` is an optional :class:`merlin.tools.circt.facts.FactSet` for the same hardware.
    """
    sw = design.software
    traits = derive_traits(design)
    programming = sw.get("programming") or {}
    hazard, unknowns = _hazard(programming)
    unknowns = list(unknowns)
    provenance = {"design": design.sha256, "traits": ",".join(sorted(traits.present))}

    accumulating = _accumulating(sw)
    memories = []
    for name in sw.get("memories") or {}:
        record = design.memory(name)
        memory = Memory(name=name, rows=record.get("rows"), row_bytes=record.get("row_bytes"),
                        banks=record.get("banks"), accumulates=name in accumulating,
                        source=f"software.memories.{name}")
        if memory.banks is None:
            unknowns.append(Unknown("memory.banks", "the design leaves the bank partition unresolved", name))
        if facts is not None:
            fact = _check_storage(memory, facts)
            provenance[f"memory.{name}"] = f"rtl:{fact}" if fact else "rtl: no storage fact with equal banks and bytes"
        memories.append(memory)

    edge, edge_unknowns, edge_source = _array_edge(design, traits)
    unknowns.extend(edge_unknowns)
    if edge is not None:
        provenance["array_edge"] = edge_source
        if facts is not None:
            fact = _check_edge(edge, facts)
            provenance["array_edge.rtl"] = fact or "no square RTL compute array"

    kind = next((k for trait, k in _COMPUTE_KINDS if trait in traits.present), None)
    units = []
    if kind is None:
        units.append(Unit("compute", "unknown", "issue"))
        unknowns.append(Unknown("unit.kind", traits.unknown.get("compute", "no compute trait derived"), "compute"))
    else:
        units.append(Unit("compute", kind, "issue"))
    if "explicit_dma" in traits.present:
        units.append(Unit("transfer", "dma", "issue"))

    syncs = tuple(Sync(instr, "completion", source="software.programming.wait_instructions")
                  for instr in programming.get("wait_instructions") or ())
    if facts is not None:
        provenance["facts"] = f"{facts.design}:{facts.top}"
    return Machine(target=design.name, hazard_resolution=hazard, units=tuple(units), memories=tuple(memories),
                   syncs=syncs, array_edge=edge, unknowns=tuple(unknowns), provenance=provenance)


__all__ = ["from_design"]
