"""Compare alternative placements and replay a compatible selection on its exact program."""


def select(text, ops, sites, menus, groups, plan, result, benchmark, identity, refusals, designs):
    from merlin.common.digest import canonical_sha256, sha256_text

    from . import HOST, Placement, PlacementError
    from .experiment import compare_choices
    from .families import build_alternatives
    from .geometry import annotate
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
    annotate(rows, ops, sites, designs)
    by_id = {r["id"]: r for r in rows}
    selected_regions = {id(region) for _, region, _ in regions}
    on_host = {s.site for s in result.sites if s.unit == HOST}
    bound = {s.site for s in result.sites if s.kind == "bound_tile"}
    placed = bound - on_host
    baseline = [
        r["id"]
        for r in rows
        if (id(r["region"]) in selected_regions
            or (r["unit"] != HOST and r["sites"][0] in placed)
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
            if r["unit"] != HOST and r["sites"][0] not in bound:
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
                why=("bound numerical recipe: host" if covered_sites[s.site]["unit"] == HOST
                     else "bound numerical recipe") if s.site in bound else "automatic dispatch selection",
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
    if "platform" in auto and selections is None:
        from .timeline import propose

        cost_report = propose(ops, by_id, components, auto["platform"])
        model_proposal = cost_report.get("proposal")
    selected, study = compare_choices(
        components, baseline, measure, budget, repeats, model_proposal=model_proposal,
        alternatives=by_id, priority=auto.get("priority", "round_robin"),
    )
    study["cost_search"] = cost_report
    if selections is not None and key in selections:
        selected = selections[key]
        study["status"] = "replayed"
    elif benchmark is None and model_proposal and "platform" in auto and not auto["platform"]["parallel"]:
        selected = model_proposal
        study["status"] = "analytical_serial"
    elif benchmark is None and auto.get("fusion", {}).get("prefer"):
        from .policy import choose

        selected = choose(rows, baseline, auto["fusion"])
        study["status"] = "fusion_policy"
    output = materialize(selected) if selected != baseline else result
    rows_selected = [by_id[id_] for id_ in selected]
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
