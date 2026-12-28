"""Expose independent hardware limits to test authors without choosing a schedule."""


def describe(design):
    sw = design.software
    timing = sw.get("timing", {})
    products = {}
    for name, mapping in sw.get("mappings", {}).items():
        rule = timing.get("mappings", {}).get(name)
        products[name] = dict(reduction=mapping["reduction"], weight_slots=mapping.get("weight_slots"),
                              timing=rule, timing_status="declared" if rule else "unknown")
    transfers = {name: dict(channels=t.get("channels"), unordered=t.get("unordered", []))
                 for name, t in sw.get("transfers", {}).items()}
    slots = {name: rule["slots"] for name, rule in design.isa.get("controllers", {}).items()
             if rule["kind"] == "launch"}
    return dict(issue_order=sw.get("programming", {}).get("issue_order"),
                register_holds=timing.get("register_holds", {}),
                issue_period=timing.get("issue_period"), products=products, transfers=transfers,
                launch_slots=slots, scope="declared limits only", observed_overlap="unmeasured")
