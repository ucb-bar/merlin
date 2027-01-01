"""Instance-level witnesses. Never infer machine code or routing from a common equation."""

from collections.abc import Sequence

from merlin.contracts.hardware.components import Component, System
from merlin.contracts.hardware.tiles import TileIssue
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .lanes import component_probes
from .tiles import qualify_issue, qualify_tiles
from .vectors import selected_slice


def _matches(unit: Component, source: Design) -> bool:
    return unit.implements(source) and Component.bind(
        unit.role, source, parameters=unit.parameters, requires=unit.requires,
        modes=dict(unit.modes), callback=unit.callback,
    ) == unit


def qualify_component(unit: Component, sources: Sequence[Design]) -> Record:
    """A probe is valid only for a matching implementation and the exact instance geometry."""
    row: Record = {"lanes": component_probes(unit), "indexed": {}, "unresolved": list(unit.unresolved)}
    if unit.tile:
        row["outer_accumulator"] = qualify_tiles(unit.tile)
    if unit.bound or unit.slices:
        design = next((d for d in sources if _matches(unit, d)), None)
        if design is None:
            raise ValueError(f"{unit.role}: no matching component implementation")
        if "packet_pipeline" in design.software.get("programming", {}):
            from ..support.writeback import probe_updates

            row["packets"] = {probe["mapping"]: probe for probe, _ in probe_updates(design)}
        if any(f["family"] == "simt" for f in design.software.get("dataflow", {}).get("families", {}).values()):
            from .masks import qualify_masks
            from .registers import qualify_registers
            from .warp_fences import qualify_fences
            from .warp_memory import qualify_accesses
            from .warp_visibility import qualify_visibility

            row["warp_control"] = qualify_masks(design)
            row["lane_registers"] = qualify_registers(design)
            row["warp_memory"] = qualify_accesses(design)
            if fences := qualify_fences(design):
                row["warp_fences"] = fences
                if visibility := qualify_visibility(design, fences):
                    row["warp_visibility"] = visibility
        from .register_chains import qualify_chains

        modes = dict(unit.modes)
        if chains := qualify_chains(design, modes):
            row["register_chains"] = chains
        for view in unit.slices:
            key = f"{view.engine}/{view.mapping}"
            if reason := view.requirement(modes):
                row["indexed"][key] = {"status": "blocked", "reason": reason}
            else:
                row["indexed"][key] = selected_slice(design, modes[view.engine], view.mapping)
    return row


def qualify_system(system: System, sources: Sequence[Design]) -> Record:
    locations = {core.name: core.components for core in system.cores}
    if system.shared:
        locations["shared"] = system.shared
    components: dict[str, Record] = {}
    for name, units in locations.items():
        for unit in units:
            row = qualify_component(unit, sources)
            if unit.tile and unit.tile.unit.issue == TileIssue.NONEMPTY_VECTOR:
                vector = next(c for c in units if c.role == unit.tile.role)
                design = next((d for d in sources if _matches(vector, d)), None)
                if design is None:
                    raise ValueError(f"{unit.role}: no matching vector implementation")
                row["outer_accumulator"]["issue"] = qualify_issue(unit.tile, design)
            components[f"{name}/{unit.role}"] = row
    result: Record = {"scope": "component_cpu", "device_executed": False, "compiler_executed": False,
                      "components": components}
    if system.unresolved:
        result["unresolved"] = list(system.unresolved)
    if system.fabric and system.fabric.collective:
        from .masks import qualify_cluster

        owner = system.component(system.fabric.issuer)
        issuer = next(d for d in sources if _matches(owner, d))
        result["collective"] = qualify_cluster(system, issuer)
    if system.fabric and (box := system.fabric.mailbox):
        from .mailbox import qualify_mailbox

        owner = system.component(system.fabric.issuer)
        issuer = next(d for d in sources if _matches(owner, d))
        receiver = next((d for d in sources if box.port.matches(d)), None)
        if receiver is None:
            raise ValueError("no matching gateway receiver ISA")
        result["mailbox"] = qualify_mailbox(system, issuer, receiver)
        result["mailbox"]["receiver_storage"] = system.fabric.receiver_storage()
    return result
