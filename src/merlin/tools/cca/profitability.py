"""Conservative pre-emission screening. Issue adjacency is a proxy, never a cycle estimate."""


def screen(before, after):
    """Triage a bank redistribution using measured-in-IR costs, without shape or target IDs."""
    a, b = (view["weight_staging"] for view in (before, after))
    relief = a["same_band_preloads"] - b["same_band_preloads"]
    growth = b["static_commands"] - a["static_commands"]
    if relief <= 0:
        reason = "no reduction in same-band preload issues"
        decision = "reject"
    elif b["partial_transfers"]:
        reason = "partial weight tiles make the overlap estimate unreliable"
        decision = "abstain"
    else:
        reason = "issue separation alone did not predict speedups in held-out measurements"
        decision = "abstain"
    return {"decision": decision, "reason": reason, "static_command_growth": growth,
            "same_band_preloads_removed": relief, "partial_transfers": b["partial_transfers"],
            "basis": "issue_order_proxy", "timing": "unmeasured"}


def measured(change, modeled_delta, rtl_delta=None):
    """Only called after matched input, output, execution and timing checks in followup."""
    if (not change.get("same_command_ir_as_proposal") or change.get("status") != "checked"
            or change.get("emitted_effect") not in ("observed", "prefix_traffic_tradeoff")
            or change["emitted_effect"] != change.get("proposal_effect")):
        return "unestablished"
    return timing_verdict(modeled_delta, rtl_delta)


def timing_verdict(modeled_delta, rtl_delta=None):
    """Require strict improvement in every supplied domain on a previously matched pair."""
    if type(modeled_delta) is not int or (rtl_delta is not None and type(rtl_delta) is not int):
        raise ValueError("expected integer cycle deltas")
    if modeled_delta > 0 or (rtl_delta is not None and rtl_delta > 0):
        return "reject_regression"
    if modeled_delta == 0 or rtl_delta == 0:
        return "no_strict_gain"
    return "matched_rtl_gain" if rtl_delta is not None else "modeled_gain_only"


def issue_costs(schedule, design, binding):
    """Count selected settings and waits from counted extents without enumerating executions."""
    from collections import Counter

    from merlin.compiler.lower.device_commands import WAIT, select
    from merlin.compiler.schedule.commands.ir import Loop

    roles = {layout.spec: binding.roles.get(name) for name, layout in binding.layouts.items() if layout.spec}
    counts = Counter()

    def visit(body, repeats):
        for statement in body:
            if isinstance(statement, Loop):
                visit(statement.body, repeats * statement.extent)
            else:
                counts["static_issue_sites"] += 1
                counts["dynamic_issues"] += repeats
                role = "sync" if statement.instr == WAIT else roles.get(statement.instr.split(".", 1)[0])
                if not role or role == "unsupported":
                    raise ValueError("issue costs require classified commands")
                counts["configuration_issues"] += repeats * (role == "config")
                counts["waits"] += repeats * (role == "sync")

    visit(select(schedule, design).body, 1)
    return dict(counts)


def trial_order(plan, proposals):
    """Pareto layers of checked mechanisms for measurement. No fitted weights or predicted cycles."""
    def costs(view):
        return {**view["costs"], "read_bytes": view["bytes"], "reads": view["loads"],
                "prefix_bytes": view["first_compute"]["known_bytes"], "prefix_loads": view["first_compute"]["loads"]}

    original = costs(plan)
    pending = {}
    for row in proposals:
        if row["status"] != "checked":
            continue
        after = costs(row["after"])
        row["cost_delta"] = {key: after[key] - value for key, value in original.items()}
        if (row["eligible"] and row["effect"] in ("observed", "prefix_traffic_tradeoff")
                and row.get("profitability", {}).get("decision") != "reject"):
            pending[row["id"]] = row["cost_delta"]

    def dominates(a, b):
        return all(a[k] <= b[k] for k in b) and any(a[k] < b[k] for k in b)

    layers = []
    while pending:
        layer = sorted(key for key, cost in pending.items() if not any(dominates(c, cost) for c in pending.values()))
        layers.append(layer)
        for key in layer:
            del pending[key]
    return layers
