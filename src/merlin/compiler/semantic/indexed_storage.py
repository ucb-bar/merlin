"""Deterministic, checkable allocation witnesses for indexed candidate regions."""

from math import prod

from .allocation_types import CandidateGraph, StorageBank, Value
from .register_storage import register_assignment
from .search.allocation import check_assignment
from .search.allocation_schedule import interference_edges


def _fit(graph, order, banks):
    """First fit on the allocator's interference graph. Failure is not an UNSAT proof."""
    conflicts = interference_edges(graph, order, banks)
    capacity = {bank.name: bank.capacity for bank in banks}
    offsets = {}
    for value in graph.values:
        base = 0
        for start, stop in sorted((offset, offset + graph.value(i).extent)
                                  for i, offset in offsets.items() if (i, value.id) in conflicts):
            if base + value.extent <= start:
                break
            base = max(base, stop)
        if base + value.extent > capacity[value.storage]:
            return {"status": "no_first_fit", "storage": value.storage, "site": value.source_node}
        offsets[value.id] = base
    ok, reason = check_assignment(graph, order, offsets, banks)
    if not ok:
        return {"status": "unverified", "reason": reason}
    return {"status": "checked", "placements": [
        {"site": v.source_node, "storage": v.storage, "offset": offsets[v.id], "extent": v.extent}
        for v in graph.values
    ]}


def allocation(design, stages, engines, bindings, outputs, vector_mode):
    """One serial order, dense whole-address units, immutable inputs, no alias or in-place reuse."""
    register_stages = [s for s in stages if bindings[s["mapping"]].registers]
    if register_stages:
        if len(register_stages) != len(stages):
            return {"status": "unverified_bridge", "reason": "requires an explicit register-to-storage transfer"}
        try:
            return register_assignment(design, stages, engines, bindings, outputs, vector_mode)
        except ValueError as error:
            return {"scope": "serial_registers", "status": "unverified_registers", "reason": str(error)}
    facts = {"scope": "serial_dense_resident", "unit_bytes": {}}
    banks, ports, results = {}, {}, {}
    values, order = [], []

    def reserve(name, storage, shape, children=None):
        if (name, storage) in ports:
            return ports[name, storage]
        memory = design.software.get("memories", {}).get(storage, {})
        unit = memory.get("address_unit", {}).get("bytes")
        bits = design.numerics["formats"].get(memory.get("format"), {}).get("bits")
        if not unit or not bits or memory["bytes"] < unit:
            return None
        facts["unit_bytes"][storage] = unit
        banks[storage] = StorageBank(storage, storage, memory["bytes"] // unit, "address_unit")
        index = ports[name, storage] = len(values)
        extent = -(-(prod(shape) * bits) // (8 * unit))
        values.append(Value(index, name, storage, extent, children or (), name,
                            "input" if children is None else "instruction"))
        return index

    for stage in stages:
        kernel = bindings[stage["mapping"]]
        children = tuple(reserve(name, storage, tensor.shape) for name, storage, tensor in
                         zip(stage["inputs"], kernel.inputs, kernel.equation.inputs, strict=True))
        site = stage["site"]
        result = reserve(site, kernel.output, kernel.equation.output.tensor.shape, children)
        if result is None or None in children:
            return {**facts, "status": "unknown_geometry"}
        results[site] = result
        order.append(result)
    # The boundary checker preserves input bytes even after their last read.
    immutable = tuple(v.id for v in values if v.kind == "input")
    graph = CandidateGraph(tuple(values), (*immutable, *(results[x] for x in outputs)))
    return {**facts, **_fit(graph, tuple(order), tuple(banks.values()))}
