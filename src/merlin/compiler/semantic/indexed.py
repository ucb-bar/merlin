"""Common indexed candidates for graph exports and independently parsed MLIR."""

from collections import Counter, defaultdict, deque
from math import prod
from operator import add, mul, sub
from time import monotonic

from merlin.contracts.dataflow import handoffs
from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.indexed import (
    Access,
    Axis,
    Equation,
    Tensor,
    max_over,
    maximum,
    min_over,
    minimum,
    sum_over,
)
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import kernels

from .extraction import extract
from .indexed_storage import allocation
from .saturation import saturate


def pointwise(op: str, left: Tensor, right: Tensor, result: Tensor) -> Equation:
    """Right-align tensor dimensions. Only singleton dimensions may broadcast."""
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
    if max(len(left.shape), len(right.shape)) != len(axes):
        raise ValueError("incompatible broadcast rank")

    def read(tensor: Tensor) -> Access:
        dims = axes[len(axes) - len(tensor.shape):]
        if any(d not in (1, a.extent) for d, a in zip(tensor.shape, dims, strict=True)):
            raise ValueError("incompatible broadcast shape")
        return tensor[tuple(0 if d == 1 and a.extent != 1 else a
                            for d, a in zip(tensor.shape, dims, strict=True))]

    if op in ("minimum", "maximum") and (left.dtype != right.dtype or left.dtype != result.dtype
                                          or result.dtype not in ("int8", "int16", "int32", "int64")):
        raise ValueError("expected matching signed integer extrema operands")
    combine = {"add": add, "sub": sub, "mul": mul, "minimum": minimum, "maximum": maximum}[op]
    policy = "exact"
    if left.dtype == right.dtype == result.dtype:
        if result.dtype in ("int8", "int16", "int32", "int64"):
            policy = "wrap"
        elif result.dtype == "float32":
            policy = "fp32_rne"
    return Equation(result[axes], combine(read(left), read(right)), policy)


def permutation(source: Tensor, result: Tensor, order: tuple[int, ...]) -> Equation:
    """Reindex a tensor without changing its elements."""
    if (sorted(order) != list(range(len(source.shape)))
            or result.shape != tuple(source.shape[i] for i in order)):
        raise ValueError("incompatible axis permutation")
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
    return Equation(result[axes], source[tuple(axes[order.index(i)] for i in range(len(axes)))], "exact")


def reduction(source: Tensor, result: Tensor, dims: tuple[int, ...], *, operation: str) -> Equation:
    """Reduce full input axes, preserving the order of all remaining dimensions."""
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(source.shape))
    if (not dims or len(set(dims)) != len(dims)
            or any(type(i) is not int or not 0 <= i < len(axes) for i in dims)):
        raise ValueError("invalid reduction dimensions")
    free = tuple(a for i, a in enumerate(axes) if i not in dims)
    reduced = tuple(axes[i] for i in dims)
    fold = {"min": min_over, "max": max_over, "sum": sum_over}.get(operation)
    if fold is None:
        raise ValueError(f"unsupported reduction {operation}")
    return Equation(result[free], fold(reduced, source[axes]), "exact")


def contraction(left: Tensor, right: Tensor, result: Tensor, *, stride: tuple[int, int] | None = None,
                dilation: tuple[int, int] = (1, 1)) -> Equation:
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
    if stride is None:
        if (len(axes) < 2 or len(left.shape) != len(axes) or len(right.shape) != len(axes)
                or left.shape[:-2] != right.shape[:-2] or left.shape[-1] != right.shape[-2]):
            raise ValueError("requires explicit equal batch maps and matching contraction dimensions")
        *batch, i, j = axes
        k = Axis("k", left.shape[-1])
        value = sum_over(k, left[*batch, i, k] * right[*batch, k, j])
    else:
        n, f, y, x = axes
        c, r, s = tuple(Axis(f"k{i}", n) for i, n in enumerate(right.shape[1:]))
        sy, sx = stride
        dy, dx = dilation
        value = sum_over((c, r, s), left[n, c, y * sy + r * dy, x * sx + s * dx] * right[f, c, r, s])
    return Equation(result[axes], value, "exact")


def _residency(design, stages, bindings, outputs, placement):
    """Logical cuts after each result, assuming distinct densely packed resident outputs.

    Inputs can retire before the result arrives. This optimistic bound excludes
    external inputs, banking, alignment, latency and in-flight reservations.
    """
    locations = {}
    if placement.get("scope") == "serial_registers" and placement["status"] == "checked":
        locations = {row["site"]: row for row in placement["placements"]}
    last = {name: i for i, step in enumerate(stages) for name in step["inputs"]}
    lifetimes, peaks, retire = [], {}, defaultdict(Counter)
    live = Counter()
    for i, step in enumerate(stages):
        site = step["site"]
        end = len(stages) if site in outputs else last[site]
        kernel = bindings[step["mapping"]]
        storage = kernel.output
        if site in locations:
            # A logical port is one operand view. Charge the full physical
            # group, including unused tail space, against its register file.
            storage = locations[site]["storage"]
            bits = 8 * placement["unit_bytes"][storage]
            size = locations[site]["extent"] * bits
            capacity = placement["register_limits"][storage] * bits
        elif kernel.registers:
            size = None
        else:
            memory = design.software.get("memories", {}).get(storage, {})
            bits = design.numerics["formats"].get(memory.get("format"), {}).get("bits")
            size = prod(kernel.equation.output.tensor.shape) * bits if bits else None
            capacity = 8 * memory.get("bytes", 0)
        lifetimes.append({"site": site, "storage": storage, "bits": size, "start": i, "end_exclusive": end})
        live.subtract(retire[i])
        if size is None:
            peaks[storage] = {"status": "unknown"}
            continue
        live[storage] += size
        retire[end][storage] += size
        if live[storage] > peaks.get(storage, {}).get("peak_bits", 0):
            peaks[storage] = {"peak_bits": live[storage], "capacity_bits": capacity,
                              "status": "exceeds_capacity" if live[storage] > capacity else "lower_bound_fits"}
    return {"lifetimes": lifetimes, "resident_result_bounds": peaks}


def _linked(producer, consumer, port):
    # A pair of register views still needs one joint assignment over the whole region.
    return bool(producer.registers and consumer.registers) or producer.output == consumer.inputs[port]


def _candidate(design, stages, engines, bindings, preserve, users, ancestors, bits, vector_mode):
    """Validate the entire induced graph. A pair of locally valid routes may be incompatible."""
    flow = design.software["dataflow"]
    names = [m["site"] for m in stages]
    members = set(names)
    selected = {s["site"]: (engine, bindings[s["mapping"]]) for s, engine in zip(stages, engines, strict=True)}
    external, links, edges = {}, [], []
    for stage in stages:
        site = stage["site"]
        engine, kernel = selected[site]
        for port, value in enumerate(stage["inputs"]):
            if value not in selected:
                external[value] = None
                continue
            unit, producer = selected[value]
            if [unit, engine] not in flow["edges"] or not _linked(producer, kernel, port):
                return None
            edges.append([unit, engine])
            links.append({"producer": value, "consumer": site, "port": port, "storage": producer.output})

    # A side input produced through a skipped member cannot be available at entry.
    mask = sum(bits[name] for name in names)
    if any(ancestors.get(name, 0) & mask for name in external):
        return None
    producers = {link["producer"] for link in links}
    outputs = [name for name in names if name not in producers or name in preserve or users[name] - members]
    active = set(engines)
    prerequisites = [edge for edge in flow.get("prerequisites", ()) if edge[1] in active]
    pending = [[a, b] for a, b in prerequisites if a not in active or engines.index(a) >= engines.index(b)]
    placement = allocation(design, stages, engines, bindings, outputs, vector_mode)
    if placement["status"] == "checked" and placement["scope"] == "serial_registers":
        locations = {p["site"]: p for p in placement["placements"]}
        for link in links:
            entry = locations[link["producer"]]
            link.update(storage=entry["storage"], offset=entry["offset"], extent=entry["extent"])
    result = {
        "sites": names, "terms": [s["term"] for s in stages], "mappings": [s["mapping"] for s in stages],
        "engines": engines, "edges": edges, "ports": [link["port"] for link in links], "handoffs": links,
        "inputs": list(external), "outputs": outputs, "preserve_intermediate": bool(producers.intersection(outputs)),
        "exclusive": [g for g in flow.get("exclusive", ()) if len(active.intersection(g)) > 1],
        "prerequisites": prerequisites, "requires_prior_completion": pending,
        **_residency(design, stages, bindings, outputs, placement),
        "allocation": placement,
        "requires": ["lifetime", "issue_order", "compiler_admission"],
    }
    if len(stages) == 2:
        result.update(links[0])
    return result


def _dispatches(report, equations, preserve, design, bindings, budget, deadline, vector_mode):
    """Breadth-first growth of connected term/engine sets, with no permutations of a fixed set."""
    flow = design.software.get("dataflow")
    if not flow or not report["matches"]:
        return [], None
    matches = report["matches"]
    sites, neighbors, users = defaultdict(list), defaultdict(list), defaultdict(set)
    # Bitsets are indexed by the original equation order, not e-graph term IDs.
    # Reference only saturated source graphs, whose size is bounded by budget.nodes.
    bits, ancestors = {}, {}
    for eq in equations:
        site = eq.output.tensor.name
        bits[site] = 1 << len(bits)
        ancestors[site] = 0
        for value in eq.inputs:
            users[value.name].add(site)
            ancestors[site] |= ancestors.get(value.name, 0) | bits.get(value.name, 0)
    for i, match in enumerate(matches):
        sites[match["site"]].append(i)
    paths, frontier, seen = [], deque(), set()
    report["dispatch_checks"] = 0

    def limit(cost):
        if monotonic() >= deadline:
            return "milliseconds"
        if report["checks"] + report["dispatch_checks"] + cost > budget.checks:
            return "checks"
        report["dispatch_checks"] += cost
        return None

    def visit(state):
        if state in seen:
            return
        seen.add(state)
        # An incomplete diamond may be non-convex until both arms are selected.
        frontier.append(state)
        stages = [matches[i] for i, _ in state]
        engines = [e for _, e in state]
        if row := _candidate(design, stages, engines, bindings, preserve, users, ancestors, bits, vector_mode):
            if row["allocation"]["status"] == "unverified_registers":
                counts = report.setdefault("handoff_refusals", {})
                counts["unverified_registers"] = counts.get("unverified_registers", 0) + 1
                key = " -> ".join(row["mappings"])
                report.setdefault("register_diagnostics", {}).setdefault(key, row["allocation"]["reason"])
            else:
                paths.append(row)

    for j, consumer in enumerate(matches):
        target = bindings[consumer["mapping"]]
        for port, value in enumerate(consumer["inputs"]):
            for i in sites[value]:
                source = bindings[matches[i]["mapping"]]
                if reason := limit(1):
                    return paths, reason
                if not _linked(source, target, port):
                    continue
                for k, (a, b) in enumerate(handoffs(flow, {source.name}, {target.name})):
                    if k and (reason := limit(1)):
                        return paths, reason
                    left, right = (i, a), (j, b)
                    neighbors[left].append(right)
                    neighbors[right].append(left)
                    visit((left, right))

    while frontier:
        state = frontier.popleft()
        occupied = {matches[i]["site"] for i, _ in state}
        for member in state:
            for neighbor in neighbors[member]:
                # Charge failed and duplicate extensions too, including dense alternatives
                # for a site already in the region.
                taken = matches[neighbor[0]]["site"] in occupied
                if reason := limit(1 if taken else len(state)):
                    return paths, reason
                if taken:
                    continue
                # Rewrite terms are appended after source nodes, so term index is not SSA order.
                extended = tuple(sorted((*state, neighbor), key=lambda x: bits[matches[x[0]]["site"]]))
                visit(extended)
    return paths, "milliseconds" if monotonic() >= deadline else None


def discover_indexed(design, equations, preserve, budget, *, include_graph=False, vector_mode: VectorMode | None = None):
    """Match pure arithmetic and enumerate connected handoff candidates."""
    excluded = set(forbidden(design))
    bindings = {k.name: k for k in kernels(design) if not k.writeback and k.instruction.partition(".")[0] not in excluded}
    deadline = monotonic() + budget.milliseconds / 1000
    report = saturate(equations, tuple(bindings.values()), budget, include_graph=include_graph)
    preserve = set(preserve)
    paths, limit = _dispatches(report, equations, preserve, design, bindings, budget, deadline, vector_mode)
    if limit and report["complete"]:
        report.update(complete=False, limit=limit)
    report.update(design_sha256=design.sha256, source_equations=[e.record() for e in equations],
                  fusion_candidates=paths, device_execution="unverified")
    report["extraction"] = extract(report, design, equations, preserve, bindings, budget, deadline, vector_mode)
    return report
