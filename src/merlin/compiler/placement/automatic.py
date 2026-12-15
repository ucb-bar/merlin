"""Compare alternative placements and replay a compatible selection on its exact program."""


def select(text, ops, sites, menus, groups, plan, result, benchmark, identity, refusals):
    from merlin.common.digest import canonical_sha256, sha256_text

    from . import HOST, Placement, PlacementError
    from .experiment import compare_choices
    from .families import build_alternatives
    from .selection import comparisons

    units = result.units
    regions = result.regions
    names = [s.site for s in result.sites]
    auto = plan["automatic"]
    rows = build_alternatives(ops, sites, menus, groups, units)
    fixed = {name: choice for name, choice in plan["sites"].items() if choice is not None}

    def allowed(row):
        pinned = [fixed[s] for s in row["sites"] if s in fixed]
        if not pinned:
            return row["unit"] == HOST or row["unit"] in plan["units"]
        if len(row["sites"]) != 1:
            return False
        return pinned[0] == (
            HOST if row["unit"] == HOST else {"unit": row["unit"], "variant": row["variant"]}
        )

    rows = [r for r in rows if allowed(r)]
    by_id = {r["id"]: r for r in rows}
    selected_regions = {id(region) for _, region, _ in regions}
    on_host = {s.site for s in result.sites if s.unit == HOST}
    bound = {s.site for s in result.sites if s.kind == "bound_tile"}
    baseline = [
        r["id"]
        for r in rows
        if (id(r["region"]) in selected_regions or (len(r["sites"]) == 1 and r["sites"][0] in bound)
            or (r["unit"] == HOST and r["sites"][0] in on_host))
    ]
    components = comparisons(names, rows, baseline, auto.get("limit", 64))
    key = canonical_sha256([sha256_text(text), identity, units, baseline, list(by_id)])

    def materialize(ids):
        from dataclasses import replace

        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in by_id for i in ids):
            raise PlacementError("automatic selection references an unknown alternative")
        selected = sorted((by_id[i] for i in ids), key=lambda r: r["ops"][0])
        used_ops, covered_sites = set(), {}
        new_regions, new_shared = [], []
        for r in selected:
            if not used_ops.isdisjoint(r["ops"]):
                raise PlacementError("automatic selection has overlapping regions")
            used_ops.update(r["ops"])
            for name in r["sites"]:
                covered_sites[name] = r
            if r["unit"] != HOST and (r["sites"][0] not in bound or len(r["sites"]) > 1):
                new_regions.append((r["unit"], r["region"], r["sites"]))
                if len(r["sites"]) > 1:
                    new_shared.append({"unit": r["unit"], "sites": r["sites"], **r["region"]["parameters"]})
        if set(covered_sites) != set(names):
            raise PlacementError("automatic selection must cover every site")
        updated = [
            replace(
                s,
                unit=covered_sites[s.site]["unit"],
                variant=covered_sites[s.site]["variant"],
                why=s.why if s.site in bound else "automatic dispatch selection",
            )
            for s in result.sites
        ]
        return Placement(updated, new_regions, new_shared, units)

    selections = auto.get("selections")
    if (covers := auto.get("covers")) is not None:
        selections = {key: _replace_covers(components, covers[key])} if key in covers else {}
    if selections is not None and (benchmark is not None
                                   or key not in selections and auto.get("unmatched", "refuse") == "refuse"):
        raise PlacementError("dispatch replay requires a matching pinned program and no benchmark runner")
    measure, budget, repeats = None, 0, 3
    if benchmark is not None:
        evaluate, budget, repeats = benchmark

        def measure(ids):
            return evaluate(materialize(ids))

    model_proposal = None
    cost_report = None
    if key in auto.get("cost_models", {}):
        from .bounds import bounded_plan

        cost_report = bounded_plan(components, auto["cost_models"][key])
        if cost_report["upper_cycles"] is not None:
            model_proposal = [
                rid
                for c, o in zip(components, cost_report["options"], strict=True)
                for rid in c["options"][o]
            ]
    selected, study = compare_choices(
        components, baseline, measure, budget, repeats, model_proposal=model_proposal,
        alternatives=by_id, priority=auto.get("priority", "round_robin"),
    )
    study["cost_search"] = cost_report
    if selections is not None and key in selections:
        selected = selections[key]
        study["status"] = "replayed"
    elif benchmark is None and auto.get("fusion", {}).get("prefer"):
        from .policy import choose

        selected = choose(rows, baseline, auto["fusion"])
        study["status"] = "fusion_policy"
    output = materialize(selected) if selected != baseline else result
    singles = {r["sites"][0]: r["id"] for r in rows if len(r["sites"]) == 1 and r["sites"][0] in bound}
    for row in rows:
        if "chain" in row["signature"].get("parameters", {}):
            row["members"] = [singles[site] for site in row["sites"]]
    rows_selected = [by_id[member] for id_ in selected for member in by_id[id_].get("members", [id_])]
    producers = {value: row["id"] for row in rows_selected for value in row["outputs"]}
    edges = [
        {**port, "producer": producers[port["value"]], "consumer": row["id"]}
        for row in rows_selected for port in row["input_edges"]
        if port["value"] in producers
    ]
    output.search = {
        "schema": "merlin.dispatch_search.v1",
        "program_key": key,
        "baseline": baseline,
        "selected": selected,
        "selected_edges": edges,
        "components": components,
        "refusals": refusals,
        **({"fusion_policy": auto["fusion"]} if auto.get("fusion") else {}),
        "alternatives": [{k: v for k, v in r.items() if k != "region"} for r in rows],
        **study,
    }
    return output


def _replace_covers(components, requested):
    """Change only the named components in the program's checked incumbent."""
    from . import PlacementError

    if not isinstance(requested, dict) or not requested:
        raise PlacementError("dispatch covers require a mapping from first site to option ID")
    by_site = {component["sites"][0]: component for component in components}
    for site, option in requested.items():
        if site not in by_site or not isinstance(option, str) or option not in by_site[site]["options"]:
            raise PlacementError(f"unknown dispatch cover for {site!r}")
    return [item for site, component in by_site.items()
            for item in component["options"][requested.get(site, component["baseline"])]]


def apply_patterns(block, design, regions, fusion):
    """Place proved single-exit alternatives and retain the original indices at their exits."""
    from merlin.compiler.frontend import ir

    from . import Placement, PlacementError, Site, _validate

    ops = list(block.ops)
    groups = []
    indices = set()
    for region in regions:
        members = region["ops"]
        if ("derivation" in region or len(members) < 2 or any(type(i) is not int for i in members)
                or members != sorted(set(members))
                or members[0] < 0 or members[-1] >= len(ops) - 1):
            raise PlacementError("a pattern requires ordered non-terminator operations")
        inside = {child for i in members for child in ops[i].walk()}
        if any(use.operation not in inside for i in members[:-1] for v in ops[i].results for use in v.uses):
            raise PlacementError("pattern intermediates must be private")
        indices.update(members)
        groups.append((design.name, region))

    sites = {i: Site(f"op{i}", i, "pattern", []) for i in sorted(indices)}
    baseline = Placement(list(sites.values()), [], [], {design.name: design.sha256})
    plan = _validate({"automatic": {"fusion": fusion}}, [design.name])
    placement = select(ir.print_generic(block.parent_op()), ops, sites, {i: {} for i in sites},
                       groups, plan, baseline, None, None, [])
    internal = {i for _, region, _ in placement.regions for i in region["ops"][:-1]}
    return [(i, op) for i, op in enumerate(ops) if i not in internal], placement
