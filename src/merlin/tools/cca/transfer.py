"""Compare data-movement relations across independently lifted targets."""

from merlin.common.digest import is_sha256, sha256_text

_TILE_EFFECTS = {
    "resident_operand": ("repeated_copy", "retained_copy"),
    "grouped_transfer": ("adjacent_transfers", "multi_block_transfer"),
    "rolling_window": ("sliding_window_reload", "spatial_staging"),
}
_OBLIGATIONS = (
    "Bind this observation to actual destination tensor indexing and consumers",
    "Check destination numerics, aliasing, storage capacity and completion",
    "Revalidate the emitted command stream and all externally visible results",
)


def _valid_target(report):
    target = report["target"]
    return all(is_sha256(target.get(key)) for key in ("spec_sha256", "binding_sha256", "facts_sha256"))


def _witness(report, kind, *, positive=False):
    for row in report["observations"]:
        if row["kind"] != kind:
            continue
        ranges, consumers = row.get("logical_ranges"), row.get("consumers")
        if kind == "spatial_staging":
            ranges = row.get("shared_logical_ranges")
        if kind != "spatial_staging" and positive and not ranges:
            # An expert can demonstrate a repeated relationship independent of
            # any known tensor name. Do not transfer its physical addresses.
            ranges = row.get("host_ranges")
            if ranges:
                origin = ranges[0][0]
                ranges = [("expert_buffer", lo - origin, hi - origin) for lo, hi in ranges]
        if not ranges or len(set(consumers or ())) < 2 or not row.get("evidence"):
            continue
        # Require a corresponding event identity for every load cited by this witness.
        if not set(row["loads"]) <= {event["event"] for event in row["evidence"]}:
            continue
        # A wide load must have attributed consumers for every region.
        if positive and kind == "multi_block_transfer":
            from .analysis import _verified_block_consumption
            if not _verified_block_consumption(row):
                continue
        return {
            "kind": kind, "loads": row["loads"], "consumers": consumers,
            "ranges": ranges, "command_evidence": row["evidence"],
            "completion_events": row.get("completion_events", []),
            "dataflow": _dataflow(row, ranges),
        }
    return None


def _dataflow(row, ranges):
    """Encode directional edges and erasure of target addresses in the witness."""
    loads = row["loads"]
    consumers = row.get("consumers_by_load", [row["consumers"]] if len(loads) == 1 else [])
    depends = [{"producer": load, "consumer": use}
               for load, uses in zip(loads, consumers) for use in sorted(set(uses))]
    completion = [{"producer": load, "completion": wait}
                  for load, wait in zip(loads, row.get("completion_events", ())) if wait is not None]
    return {"source_intervals": ranges, "copies": loads, "visibility": completion, "reads": depends}


def hypotheses(candidate, expert):
    """Find analogous command-effect motifs, without treating them as equivalent programs."""
    if not (_valid_target(candidate) and _valid_target(expert)):
        raise ValueError("transfer requires spec, RTL and binding digests for both lifts")
    if candidate["target"]["spec_sha256"] == expert["target"]["spec_sha256"]:
        raise ValueError("transfer requires two different target specs")
    if not (candidate["path"]["complete"] and expert["path"]["complete"]):
        raise ValueError("transfer requires two complete effect paths")

    result = []
    for family, (issue, optimization) in _TILE_EFFECTS.items():
        left = _witness(candidate, issue)
        right = _witness(expert, optimization, positive=True)
        if left and right:
            result.append({
                "family": family, "status": "cross_target_hypothesis",
                "candidate_kind": left["kind"], "candidate_loads": left["loads"],
                "expert_kind": right["kind"], "expert_loads": right["loads"],
                "candidate_witness": left, "expert_witness": right,
                "requires": list(_OBLIGATIONS),
                "path_assumptions": {
                    "candidate": candidate["path"].get("assumptions", []),
                    "expert": expert["path"].get("assumptions", []),
                },
            })
    return result


def bind_to_program(hints, design, source):
    """Bind an effect hypothesis to the destination's independently discovered candidates."""
    from merlin.compiler.discovery import discover

    discovered = discover(design, source)
    retained = [
        row for row in (*discovered["regions"], *discovered.get("grouped_products", ()))
        if (params := row["parameters"]).get("retain") is not None
        or params.get("row_stack") == "rhs" or params.get("column_stack") == "lhs"
    ]
    menus = {"resident_operand": retained, "rolling_window": discovered.get("direct_convolutions", ())}
    identity = {"source_sha256": sha256_text(source), "design_sha256": design.sha256}
    bindings = []
    for hint in hints:
        family = hint["family"]
        candidates = menus.get(family, ())
        status = "destination_candidates" if candidates else (
            "no_admitted_destination_candidate" if family in menus else "destination_check_unavailable"
        )
        bindings.append({**hint, "destination": {
            **identity, "status": status,
            "candidates": [{"ops": row["ops"], "mapping": row["mapping"],
                            "parameters": row["parameters"]} for row in candidates],
        }})
    return bindings
