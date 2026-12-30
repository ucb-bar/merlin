"""Bounded Pareto extraction over whole, serial covers of indexed equations."""

from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from time import monotonic

from merlin.common.digest import canonical_sha256
from merlin.contracts.dataflow import check_issue

from .indexed_storage import allocation


def _order(groups, flow):
    """Reject cyclic quotient graphs. Require a concrete completion order for prerequisites."""
    owners = {site: i for i, group in enumerate(groups) for site in group["sites"]}
    deps = {i: {owners[x] for x in group["inputs"] if x in owners} for i, group in enumerate(groups)}
    sorter = TopologicalSorter(deps)
    try:
        sorter.prepare()
    except CycleError:
        return "cyclic_partition"
    result, completed, blocked = [], set(), []
    while sorter.is_active():
        ready, blocked = [*blocked, *sorter.get_ready()], []
        for i in ready:
            # A group's internal completions are private until all its issues pass.
            after = completed.copy()
            try:
                for engine in groups[i]["engines"]:
                    check_issue(flow, {engine}, after)
                    after.add(engine)
            except ValueError:
                blocked.append(i)
                continue
            sorter.done(i)
            completed = after
            result.append(groups[i])
        if len(blocked) == len(ready):
            return "unwitnessed_issue_order"
    return result


def _cost(groups):
    """Each boundary value moves once per distinct storage, in whole address units."""
    traffic, reserved = 0, Counter()
    for group in groups:
        boundary = set(group["inputs"] + group["outputs"])
        allocation = group["allocation"]
        for p in allocation["placements"]:
            bank = p["storage"]
            unit = allocation["unit_bytes"][bank]
            reserved[bank] = max(reserved[bank], unit * (p["offset"] + p["extent"]))
            if p["site"] in boundary:
                traffic += p.get("active_bytes", unit * p["extent"])
    return {"dispatches": len(groups), "boundary_bytes": traffic, "reserved_bytes": dict(reserved)}


def _dominates(left, right):
    return (left != right and left["dispatches"] <= right["dispatches"]
            and left["boundary_bytes"] <= right["boundary_bytes"]
            and all(size <= right["reserved_bytes"].get(bank, 0) for bank, size in left["reserved_bytes"].items()))


def _options(report, design, bindings, vector_mode):
    yield from reversed(report["fusion_candidates"])
    flow = design.software.get("dataflow") or {}
    for match in report["matches"]:
        for engine, names in flow.get("engines", {}).items():
            if match["mapping"] in names:
                site = match["site"]
                yield {"sites": [site], "terms": [match["term"]], "engines": [engine],
                       "mappings": [match["mapping"]], "inputs": match["inputs"], "outputs": [site],
                       "allocation": allocation(design, [match], [engine], bindings, [site], vector_mode)}


def extract(report, design, equations, preserve, bindings, budget, deadline, vector_mode):
    """Work backwards from live outputs so rewrites may bypass unused source nodes."""
    flow = design.software.get("dataflow")
    sites = {eq.output.tensor.name: i for i, eq in enumerate(equations)}
    used = {tensor.name for eq in equations for tensor in eq.inputs}
    roots = (sites.keys() - used) | preserve.intersection(sites)
    rejected = Counter(report.get("handoff_refusals", {}))
    choices = defaultdict(list)
    frontier = []
    checks = covers = 0
    limit = None
    if not flow and report["matches"]:
        rejected["missing_dataflow"] = len(report["matches"])
    remaining = budget.checks - report["checks"] - report.get("dispatch_checks", 0)
    for group in _options(report, design, bindings, vector_mode):
        if monotonic() >= deadline or checks >= remaining:
            limit = "milliseconds" if monotonic() >= deadline else "checks"
            break
        checks += 1
        status = group["allocation"]["status"]
        if status != "checked":
            rejected[status] += 1
            if status == "unverified_registers":
                report.setdefault("register_diagnostics", {}).setdefault(group["mappings"][0], group["allocation"]["reason"])
        else:
            for output in group["outputs"]:
                choices[output].append(group)

    def options(pending):
        return iter(choices[max(pending, key=sites.__getitem__)])

    # Explicit iterators avoid recursion on deep graphs and an exponential stack of siblings.
    stack = [(options(roots), roots, frozenset(), ())] if roots else []
    while stack:
        if monotonic() >= deadline:
            limit = "milliseconds"
            break
        it, pending, taken, groups = stack[-1]
        group = next(it, None)
        if group is None:
            stack.pop()
            continue
        if checks >= remaining:
            limit = "checks"
            break
        checks += 1
        if not taken.isdisjoint(group["sites"]):
            continue
        covered = taken.union(group["sites"])
        partition = (*groups, group)
        needed = (pending | (sites.keys() & group["inputs"])) - covered
        if needed:
            stack.append((options(needed), needed, covered, partition))
            continue
        exposed = {x for g in partition for x in g["outputs"]}
        boundary = roots.union(*(g["inputs"] for g in partition))
        if not boundary.intersection(covered) <= exposed:
            rejected["missing_live_out"] += 1
            continue
        ordered = _order(partition, flow)
        if isinstance(ordered, str):
            rejected[ordered] += 1
            continue
        covers += 1
        cost = _cost(ordered)
        if any(_dominates(p["cost"], cost) for p in frontier):
            continue
        frontier = [p for p in frontier if not _dominates(cost, p["cost"])]
        plan = [{k: g[k] for k in ("sites", "terms", "engines", "mappings", "inputs", "outputs", "allocation")}
                for g in ordered]
        identity = canonical_sha256([design.sha256, report["source_equations"], plan])
        frontier.append({"id": identity, "cost": cost, "groups": plan})
        if len(frontier) >= budget.nodes:
            limit = "nodes"
            break
    mapped = {m["site"] for m in report["matches"]}
    return {"scope": "indexed_equations", "outputs": sorted(roots, key=sites.__getitem__), "model": "serial_dense_boundary_v1",
            "complete": report["complete"] and limit is None, "limit": limit or report.get("limit"),
            "checks": checks, "covers": covers, "refusals": dict(rejected), "frontier": frontier,
            "unmapped": [x for x in sites if x not in mapped],
            "requires": ["compiler_admission", "emitted_equivalence", "paired_timing"]}
