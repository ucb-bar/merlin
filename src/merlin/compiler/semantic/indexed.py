"""Common indexed candidates for graph exports and independently parsed MLIR."""

from collections import Counter, defaultdict, deque
from math import prod
from time import monotonic

from merlin.contracts.dataflow import handoffs
from merlin.contracts.indexed import Axis, Equation, Tensor, sum_over
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import kernels

from .saturation import saturate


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


def _residency(design, stages, bindings, outputs):
    """Logical cuts after each result, assuming distinct densely packed resident outputs.

    Inputs can retire before the result arrives. This optimistic bound excludes
    external inputs, banking, alignment, latency and in-flight reservations.
    """
    last = {name: i for i, step in enumerate(stages) for name in step["inputs"]}
    lifetimes, peaks, retire = [], {}, defaultdict(Counter)
    live = Counter()
    for i, step in enumerate(stages):
        site = step["site"]
        end = len(stages) if site in outputs else last[site]
        kernel = bindings[step["mapping"]]
        storage = kernel.output
        memory = design.software.get("memories", {}).get(storage, {})
        bits = design.numerics["formats"].get(memory.get("format"), {}).get("bits")
        size = prod(kernel.equation.output.tensor.shape) * bits if bits else None
        lifetimes.append({"site": site, "storage": storage, "bits": size, "start": i, "end_exclusive": end})
        live.subtract(retire[i])
        if size is None:
            peaks[storage] = {"status": "unknown"}
            continue
        live[storage] += size
        retire[end][storage] += size
        capacity = 8 * memory["bytes"]
        if live[storage] > peaks.get(storage, {}).get("peak_bits", 0):
            peaks[storage] = {"peak_bits": live[storage], "capacity_bits": capacity,
                              "status": "exceeds_capacity" if live[storage] > capacity else "lower_bound_fits"}
    return {"lifetimes": lifetimes, "resident_result_bounds": peaks}


def _dispatches(report, preserve, design, bindings, budget, deadline):
    """Join exact matched terms, ports and engine routes, retaining all shorter paths."""
    flow = design.software.get("dataflow")
    if not flow:
        return [], None
    matches = report["matches"]
    sites, outgoing = defaultdict(list), defaultdict(list)
    for i, match in enumerate(matches):
        sites[match["site"]].append(i)
    paths, frontier = [], deque()
    report["dispatch_checks"] = 0

    def limit(cost=1):
        if monotonic() >= deadline:
            return "milliseconds"
        if report["checks"] + report["dispatch_checks"] + cost > budget.checks:
            return "checks"
        report["dispatch_checks"] += cost
        return None

    def candidate(indices, ports, edges):
        stages = [matches[i] for i in indices]
        names = [s["site"] for s in stages]
        outputs = [name for name in names[:-1] if name in preserve] + names[-1:]
        return {"producer": names[0], "consumer": names[-1], "sites": names,
                "terms": [s["term"] for s in stages], "ports": list(ports),
                "mappings": [s["mapping"] for s in stages], "edges": edges,
                "outputs": outputs, "preserve_intermediate": len(outputs) > 1,
                **_residency(design, stages, bindings, outputs),
                "requires": ["lifetime", "issue_order", "compiler_admission"]}

    for j, consumer in enumerate(matches):
        target = bindings[consumer["mapping"]]
        for port, value in enumerate(consumer["inputs"]):
            for i in sites[value]:
                if reason := limit():
                    return paths, reason
                source = bindings[matches[i]["mapping"]]
                if source.output != target.inputs[port]:
                    continue
                edges = handoffs(flow, {source.name}, {target.name})
                if not edges:
                    continue
                pair = candidate((i, j), (port,), edges)
                pair.update(port=port, storage=source.output)
                paths.append(pair)
                outgoing[i].append((j, port, edges))
                frontier.append(((i, j), (port,), edges))

    # Each expansion selects one compatible route through the shared middle
    # term. A pair of unrelated incoming and outgoing engine choices cannot join.
    while frontier:
        indices, ports, edges = frontier.popleft()
        for j, port, suffix in outgoing[indices[-1]]:
            for left in edges if len(indices) == 2 else edges[-1:]:
                for right in suffix:
                    if reason := limit(len(indices)):
                        return paths, reason
                    if left[1] != right[0]:
                        continue
                    route = ([left] if len(indices) == 2 else edges) + [right]
                    extended = (*indices, j)
                    stages = [matches[i] for i in extended]
                    engines = [route[0][0], *(edge[1] for edge in route)]
                    # A shortcut input from an earlier stage also needs a legal direct edge.
                    previous = {step["site"]: (engine, bindings[step["mapping"]].output)
                                for step, engine in zip(stages[:-1], engines[:-1], strict=True)}
                    target = bindings[matches[j]["mapping"]]
                    if any(previous[value][1] != target.inputs[p]
                           or [previous[value][0], engines[-1]] not in flow["edges"]
                           for p, value in enumerate(matches[j]["inputs"]) if value in previous):
                        continue
                    path = candidate(extended, (*ports, port), route)
                    active = set(engines)
                    path.update(engines=engines,
                                exclusive=[g for g in flow.get("exclusive", ()) if len(active.intersection(g)) > 1],
                                prerequisites=[edge for edge in flow.get("prerequisites", ()) if edge[1] in active])
                    paths.append(path)
                    frontier.append((extended, (*ports, port), route))
    return paths, None


def discover_indexed(design, equations, preserve, budget, *, include_graph=False):
    """Match pure arithmetic and enumerate connected handoff candidates."""
    excluded = set(forbidden(design))
    bindings = {k.name: k for k in kernels(design) if k.instruction.partition(".")[0] not in excluded}
    deadline = monotonic() + budget.milliseconds / 1000
    report = saturate(equations, tuple(bindings.values()), budget, include_graph=include_graph)
    consumers = defaultdict(set)
    for eq in equations:
        for tensor in eq.inputs:
            consumers[tensor.name].add(eq.output.tensor.name)
    # Frontends may additionally retain outputs and values used by opaque operations.
    retained = set(preserve) | {site for site, users in consumers.items() if len(users) > 1}
    paths, limit = _dispatches(report, retained, design, bindings, budget, deadline)
    if limit and report["complete"]:
        report.update(complete=False, limit=limit)
    report.update(design_sha256=design.sha256, source_equations=[e.record() for e in equations],
                  fusion_candidates=paths, device_execution="unverified")
    return report
