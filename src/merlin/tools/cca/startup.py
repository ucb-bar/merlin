"""Conservative measurement priority for reorders with a smaller startup prefix."""


def screen(before, proposal):
    """Keep throughput proxies fixed and account for extra static issue sites."""
    result = {"policy": "startup_prefix.v1", "timing": "unmeasured", "decision": "abstain"}
    if (proposal.get("status") != "checked" or not proposal.get("eligible")
            or proposal.get("effect") != "observed"
            or proposal.get("profitability", {}).get("decision") == "reject"):
        return result | {"reason": "no eligible checked mechanism"}
    after = proposal["after"]
    fixed = ("product_order", "ranges", "loads", "bytes", "fresh", "resident")
    if (not before["ranges"] or not before["product_order"]
            or any(before[k] != after[k] for k in fixed)):
        return result | {"reason": "changed work or traffic"}
    costs = ("dynamic_issues", "configuration_issues", "waits", "operand_rows", "accumulator_rows")
    if any(before["costs"][k] != after["costs"][k] for k in costs):
        return result | {"reason": "changed issue counts or storage"}
    first, second = before.get("first_compute"), after.get("first_compute")
    if not first or not second:
        return result | {"reason": "missing first compute"}
    growth = after["costs"]["static_issue_sites"] - before["costs"]["static_issue_sites"]
    saved = first["loads"] - second["loads"]
    removed = first["known_bytes"] - second["known_bytes"]
    result.update(static_sites_added=growth, prefix_loads_removed=saved, prefix_bytes_removed=removed)
    if second["ordinal"] >= first["ordinal"] or removed <= 0 or saved <= max(0, growth):
        return result | {"reason": "insufficient reduction before first compute"}
    return result | {"decision": "trial", "reason": "shorter prefix with preserved work and traffic"}
