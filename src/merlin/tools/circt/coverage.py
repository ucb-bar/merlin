"""Summarize the RTL evidence used by a spec and its compiler."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from merlin.compiler.schedule.machine import Machine
    from merlin.contracts.hardware.facts import HardwareFacts
    from merlin.contracts.model import Design
    from merlin.contracts.isa.command_binding import Target
    from merlin.tools.circt.facts import FactSet


def decoded_instruction(facts, fact_id, mnemonic):
    """Read a decode entry together with the CIRCT operation that supports it."""
    fact = facts.get(fact_id)
    for entry, evidence in zip(fact.value["entries"], fact.evidence, strict=True):
        if entry["name"] == mnemonic:
            return fact.value["mask"], entry, evidence
    raise ValueError(f"{fact_id} does not decode {mnemonic}")


def rtl_coverage(
    design: Design, rtl: FactSet, target: Target, machine: Machine, hardware: HardwareFacts,
) -> dict:
    """Inventory cross-checked values and physical observations that still need bindings."""
    if (target.spec or {}).get("sha256") != design.sha256:
        raise ValueError("the target command catalog must be bound to the selected spec")
    memory_sources = {
        name: hardware.source(("facts", "memories", name, "bytes"))
        for name in design.software["memories"]
    }
    checked_memories = {source.fact: name for name, source in memory_sources.items() if source.fact}
    checked_resources = {resource["rtl_fact"]: name
                         for name, resource in design.software.get("storage_resources", {}).items()}
    used_facts = {source.fact for source in hardware.provenance.values() if source.fact}
    array_join = (machine.provenance.get("array_edge.rtl") or "").split(",")
    used_facts.update(path for path in array_join if path.startswith("compute."))

    candidates = []
    for fact in rtl.of_kind("storage"):
        value = fact.value
        name = checked_memories.get(fact.id)
        resource_name = checked_resources.get(fact.id)
        if not value["authored"] and name is None and resource_name is None:
            continue
        observation = {key: value[key] for key in (
            "total_bytes", "width", "depth", "instances", "banks", "slices",
            "mask_bits", "read_latency", "write_latency", "ports_per_bank",
        )}
        spec = {}
        comparison = "no_storage_binding"
        if name is not None:
            geometry = design.memory(name)
            comparison = "memory_geometry_checked"
            spec = {
                "path": f"sw.memories.{name}",
                "row_bytes": geometry["row_bytes"],
                "banks": geometry["banks"],
                "checked_banks": machine.memory(name).banks,
                "binding": machine.provenance.get(f"memory.{name}.banks"),
            }
        elif resource_name is not None:
            comparison = "physical_storage_checked"
            spec = {
                "path": f"sw.storage_resources.{resource_name}",
                **hardware.facts["storage_resources"][resource_name],
            }
        candidates.append({
            "fact": fact.id,
            "kind": fact.kind,
            "comparison": comparison,
            "source_resolved": value["authored"],
            "value": observation,
            "spec": spec,
            "locations": sorted({str(ref) for evidence in fact.evidence for ref in evidence.rtl}),
            "promotion_checks": (
                ["Define visible access modes, address units, and lifetimes.",
                 "Verify ports, conflicts, and completion under the selected configuration."]
                if name is None else
                ["Bind physical ports and mask semantics to scheduled accesses.",
                 "Verify conflicts and completion before using local memory latency as a scheduling constraint."]
            ),
        })
    for fact in rtl.of_kind("compute"):
        candidates.append({
            "fact": fact.id,
            "kind": fact.kind,
            "comparison": "array_shape_used" if fact.id in used_facts else "no_compiler_compute_binding",
            "value": {key: fact.value[key] for key in ("unit", "shape", "count", "multipliers")},
            "locations": sorted({str(ref) for evidence in fact.evidence for ref in evidence.rtl}),
            "promotion_checks": ["Bind path axes to named hardware resources and logical tile dimensions.",
                                 "Verify operation modes, throughput, and latency separately."],
        })
    for fact in rtl.of_kind("packed_record"):
        candidates.append({
            "fact": fact.id,
            "kind": fact.kind,
            "comparison": "packed_input_layout_observed",
            "value": fact.value,
            "locations": sorted({str(ref) for evidence in fact.evidence for ref in evidence.rtl}),
            "promotion_checks": ["Bind the record layout to the instruction's host packing and select fields.",
                                 "Verify that accepted commands fill and select the intended LUT slot."],
        })

    literal_counts = Counter("checked_with_rtl" if source.fact else "spec_only"
                             for source in hardware.provenance.values())
    return {
        "schema": "merlin.rtl_coverage.v1",
        "target": design.name,
        "spec_sha256": design.sha256,
        "spec_source_hashes": design.source_hashes,
        "rtl_inputs": rtl.inputs,
        "counts_by_kind": dict(Counter(fact.kind for fact in rtl.facts)),
        "schedule_literals": dict(literal_counts),
        "isa": {
            "decoded": {name: command for name, command in machine.decoded.items() if command is not None},
            "spec_only": [
                {"instruction": name, "reason": hardware.not_decoded.get(name)}
                for name in target.spec["described_not_decoded"]
            ],
            "rtl_only": target.spec["decoded_not_described"],
        },
        "observations": candidates,
    }
