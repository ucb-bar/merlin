"""Compact index from a broker citation to evidence, admission checks and remaining work."""

from merlin.common.digest import canonical_sha256


def _scope(side):
    path = side.get("path", {})
    coverage = side.get("schedule", {}).get("coverage", {})
    return {
        "complete": path.get("complete") is True,
        "basis": path.get("basis"),
        "assumptions": bool(path.get("assumptions")),
        **{k: coverage.get(k) for k in ("unknown_operands", "effect_barriers", "commands_issued", "commands_kept")},
    }


def _witness(hint):
    """Only small fields. Keep the full intervals, PCs and dependency history in analysis.json."""
    result = {}
    for side in ("candidate", "expert"):
        item = hint.get(side)
        if isinstance(item, dict):
            result[side] = {k: item[k] for k in (
                "event", "pc", "loads", "known_bytes", "producer", "consumer", "reload", "scale_half",
                "rows_per_band", "requests_touching_band", "first_use_gap_commands", "band_sequence",
                "scale_bytes", "fence", "scratchpad_rows", "repeated_interval", "footprint_bytes",
            ) if k in item}
        result[side + "_loads"] = (hint.get(side + "_loads") or [])[:8]
    for k in ("buffer", "memory", "changes", "extra_footprint_bytes", "unique_bytes", "candidate_delay_cycles", "expert_delay_cycles"):
        if k in hint:
            result[k] = hint[k]
    return result


def index(report, receipts, digest):
    """Project already-issued observations. Never upgrade a comparison to verified admission."""
    from .contracts import catalog

    from .ranking import Candidate, rank

    library = catalog()
    refs = {record["hint_sha256"]: key for key, record in receipts["citations"].items()}
    sides = {k: _scope(report[k]) for k in ("candidate", "expert") if k in report}
    gaps = list(report.get("target_identity_gaps", []))
    matched = (report.get("same_target") is True and not gaps and report.get("contract_comparison") in (
        "matching_declared_workloads", "matching_checked_schedules"))
    complete = len(sides) == 2 and all(
        r["complete"] and not r["assumptions"] and r["unknown_operands"] == 0
        and r["basis"] == "scalar_interpretation" and r["commands_issued"] is not None
        and r["commands_kept"] == r["commands_issued"] for r in sides.values())
    rows = []
    for collection in ("extra_operand_reads", "compiler_hints"):
        for i, hint in enumerate(report.get(collection, ())):
            scope = "paired_observation" if matched and complete and hint.get("status") not in (
                "hypothesis", "cross_target_hypothesis") else "hypothesis"
            offers = hint.get("library_routes", [])
            if "library_route" in hint:
                offers = [hint["library_route"]]
            routes = []
            for route in offers:
                passes = route.get("candidate_pass_evidence", [])
                routes.append({
                    **{k: route.get(k) for k in ("id", "checker", "test", "probe", "when")},
                    "admission": "unchecked", "candidate_pass_evidence": passes,
                    "review": library.get(route["id"]),
                    "selected_commands_changed": any(p["changed_selected_commands"] for p in passes) if passes else None,
                })
            evidence = _witness(hint)
            if hint["family"] == "rolling_window" and "rolling_delta" in report:
                delta = report["rolling_delta"]
                evidence.update({k: delta[k] for k in ("fences_removed", "extra_cache_bytes")})
            if hint["family"] == "resident_requantization":
                evidence["capacity"] = {k: report[k].get("block_scaled", {}).get("capacity") for k in sides}
            paired = hint.get("paired_timing") or {}
            rows.append({
                "citation": refs[canonical_sha256(hint)], "pointer": f"/{collection}/{i}",
                "family": hint["family"], "relation": hint.get("relation"), "scope": scope,
                "witness": evidence, "routes": routes, "target_checker": hint.get("checker"),
                "requires": hint.get("requires", []),
                "reference_timing": paired if scope == "paired_observation" and paired.get("matched") else None,
                "candidate_rewrite": {"emission": "unchecked", "numerics": "unchecked", "timing": "unmeasured"},
            })
    review = rank(Candidate(row["citation"], None, bool(row["routes"] or row["target_checker"]),
                            row["scope"] == "paired_observation",
                            row["witness"].get("extra_cache_bytes", 0) > 0)
                  for row in rows)
    return {
        "review_order": [item.key for item in review],
        "schema": "merlin.cca_opportunities.v1", "analysis_sha256": digest, "paths": sides,
        "contract_comparison": report.get("contract_comparison"), "target_identity_gaps": gaps,
        "contract_differences": report.get("contract_differences", []), "observations": rows,
    }
