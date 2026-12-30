"""Select legal fusion using reusable rules on the current program."""

FEATURES = ("direct_convolution", "retain", "row_stack", "column_stack", "batch_products", "row_batches")


def fusion_activity(search):
    """Count overlapping region proposals and the subset in the compiled cover."""
    selected = set(search["selected"])
    requested = search.get("fusion_policy", {}).get("prefer", ())
    groups = {}
    for row in search["alternatives"]:
        if row["unit"] == "host":
            continue
        parameters = row["signature"].get("parameters", {})
        for mode in FEATURES:
            if mode not in parameters:
                continue
            group = groups.setdefault((row["unit"], mode), {
                "unit": row["unit"], "mode": mode, "offered": 0, "selected": 0,
                "preferred": mode in requested, "example": row["sites"][0],
            })
            group["offered"] += 1
            group["selected"] += int(row["id"] in selected)
    return list(groups.values())


def validate(policy):
    from . import PlacementError

    keys = {"prefer", "min_products", "max_products", "min_reused_weight_bytes", "max_concat_bytes"}
    if not isinstance(policy, dict) or policy.keys() - keys:
        raise PlacementError(f"fusion policy accepts {', '.join(sorted(keys))}")
    order = policy.get("prefer", [])
    if not isinstance(order, list) or any(type(mode) is not str or mode not in FEATURES for mode in order):
        raise PlacementError(f"fusion prefer lists modes from {FEATURES}")
    if len(set(order)) != len(order):
        raise PlacementError("fusion preferences must be unique")
    minimum = policy.get("min_products", 2)
    if type(minimum) is not int or minimum < 2:
        raise PlacementError("fusion min_products is an integer of at least two")
    maximum = policy.get("max_products", minimum)
    if type(maximum) is not int or maximum < minimum:
        raise PlacementError("fusion max_products is an integer at least as large as min_products")
    threshold = policy.get("min_reused_weight_bytes", 0)
    if type(threshold) is not int or threshold < 0:
        raise PlacementError("fusion min_reused_weight_bytes is a nonnegative integer")
    limit = policy.get("max_concat_bytes", 0)
    if type(limit) is not int or limit < 0:
        raise PlacementError("fusion max_concat_bytes is a nonnegative integer")


def choose(rows, baseline, policy):
    """Replace complete baseline regions with preferred, non-overlapping alternatives."""
    rank = {mode: i for i, mode in enumerate(policy.get("prefer", []))}
    minimum = policy.get("min_products", 2)
    maximum = policy.get("max_products", float("inf"))
    by_id = {row["id"]: row for row in rows}
    selected = [by_id[key] for key in baseline]
    site_order = dict.fromkeys(site for row in selected for site in row["sites"])
    position = {site: index for index, site in enumerate(site_order)}
    proposals = []
    for row in rows:
        parameters = row["signature"].get("parameters", {})
        modes = rank.keys() & parameters.keys()
        if not modes:
            continue
        mode = min(modes, key=rank.__getitem__)
        if "max_concat_bytes" in policy and mode in {"row_stack", "column_stack", "row_batches", "batch_products"}:
            volume = row["signature"].get("concat_bytes")
            if volume is None or sum(volume.values()) > policy["max_concat_bytes"]:
                continue
        if mode == "retain" and row["signature"].get("reused_weight_bytes", 0) < policy.get("min_reused_weight_bytes", 0):
            continue
        if mode == "direct_convolution" or minimum <= len(row["sites"]) <= maximum:
            # Anchor equal-sized regions at their first program site. A hash
            # tie-break can choose a middle window and strand both edge tiles.
            first = min(position[site] for site in row["sites"])
            proposals.append((rank[mode], -len(row["sites"]), -len(row["ops"]), first, row["id"], row))
    covered = set()
    for _, _, _, _, _, row in sorted(proposals):
        sites = set(row["sites"])
        if not covered.isdisjoint(sites):
            continue
        replaced = [old for old in selected if not sites.isdisjoint(old["sites"])]
        outside = [old for old in selected if old not in replaced]
        if {site for old in replaced for site in old["sites"]} != sites:
            continue
        if any(not set(row["ops"]).isdisjoint(old["ops"]) for old in outside):
            continue
        # Grouping must preserve every already selected device epilogue.
        device_ops = {i for old in replaced if old["unit"] != "host" for i in old["ops"]}
        if not device_ops <= set(row["ops"]) or any(
            old["unit"] != row["unit"] for old in replaced if old["unit"] != "host"
        ):
            continue
        selected = [*outside, row]
        covered.update(sites)
    chosen = [row["id"] for row in sorted(selected, key=lambda row: row["ops"][0])]
    return baseline if set(chosen) == set(baseline) else chosen



def validate_residency(policy):
    from merlin.compiler.interface.tiles import REUSE_KINDS

    from . import PlacementError

    if (not isinstance(policy, list) or any(kind not in REUSE_KINDS for kind in policy)
            or len(set(policy)) != len(policy)):
        raise PlacementError(f"residency preferences must be a list of distinct kinds from {REUSE_KINDS}")


def choose_residency(options, preferred):
    """Choose a portable residency request from the legal set for each call pair."""
    priority = {kind: rank for rank, kind in enumerate(preferred)}
    selected = {}
    for row in options:
        kind = row["kind"]
        if kind in priority:
            key = row["producer"], row["consumer"]
            if key not in selected or priority[kind] < priority[selected[key]["kind"]]:
                selected[key] = row
    return [row["id"] for row in selected.values()]
