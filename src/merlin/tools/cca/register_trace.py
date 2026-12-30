"""Reconcile a serial register witness with a contiguous decoded instruction trace."""

from collections.abc import Sequence

from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneUpdate
from merlin.verification.vector_registers import VectorUpdate


def reconcile_registers(placement: Record, trace: Sequence[LaneUpdate | VectorUpdate]) -> Record:
    """Require the exact assigned groups and active lanes, including every external read.

    The caller supplies updates from a single engine in program order. This
    checks a particular assignment, not equivalence under arbitrary renaming.
    """
    if placement.get("status") != "checked" or placement.get("scope") != "serial_registers":
        raise ValueError("expected a checked serial register assignment")
    issues = placement["bindings"]
    if not trace or len(trace) != len(issues) or len({row["file"] for row in issues}) != 1:
        raise ValueError("expected a complete contiguous register trace from one file")
    positions = {v["site"]: v for v in placement["placements"]}

    def group(name: str) -> range:
        v = positions[name]
        if v["storage"] != issues[0]["file"]:
            raise ValueError(f"{name}: unexpected register file")
        return range(v["offset"], v["offset"] + v["extent"])

    outputs = {s["site"] for s in issues}
    live = {r: x for x in positions.keys() - outputs for r in group(x)}
    links = []
    for expected, update in zip(issues, trace, strict=True):
        site = expected["site"]
        bank = expected["file"].split(":", 1)[1]
        width = expected["lanes"]
        if not isinstance(update, (LaneUpdate, VectorUpdate)) or update.instruction != expected["instruction"]:
            raise ValueError(f"{site}: unexpected instruction at register handoff")
        if update.activity.active != (1 << width) - 1 or update.activity.agnostic:
            raise ValueError(f"{site}: incomplete or agnostic activity")
        if isinstance(update, LaneUpdate):
            if ("vector" in placement or update.activity.width != width or not update.destination
                    or any(name != bank for name, _ in (*update.reads, update.destination))):
                raise ValueError(f"{site}: lane file or geometry mismatch")
            sources = tuple(range(i, i + 1) for _, i in update.reads)
            destination = range(update.destination[1], update.destination[1] + 1)
        else:
            mode = update.mode
            if (update.register_file != bank or update.mask_register is not None
                    or placement.get("vector") != {"register_bits": mode.register_bits,
                                                   "element_bits": mode.element_bits, "active": width,
                                                   "group": str(mode.group)}):
                raise ValueError(f"{site}: vector file, predicate or geometry mismatch")
            sources, destination = update.sources, update.destination
        if destination != group(site) or len(sources) != len(expected["sources"]):
            raise ValueError(f"{site}: destination or input arity mismatch")
        for port, (name, source) in enumerate(zip(expected["sources"], sources, strict=True)):
            if source != group(name) or any(live.get(r) != name for r in source):
                raise ValueError(f"{site}: input {port} must read {name} from {group(name)}, got {source}")
            if name in outputs:
                links.append({"producer": name, "consumer": site, "port": port,
                              "storage": expected["file"], "offset": source.start, "extent": len(source)})
        live.update(dict.fromkeys(destination, site))
    return {"scope": "serial_registers", "status": "matched", "handoffs": links}
