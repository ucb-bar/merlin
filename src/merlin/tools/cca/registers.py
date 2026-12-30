"""Architectural register lifetimes and DMA permutations on checked physical streams."""
from collections import Counter, defaultdict

from merlin.common.digest import is_sha256


def register_dependencies(lifted):
    """Track architectural reaching writes and exposed reader hazards on one path.

    A push and a multiply can name the same slot even if the former is
    still in flight. Report this as an issue-order dependence, separately
    from whether the native timing provider admitted the schedule.
    """
    compiler = lifted.get("compiler", {})
    checked = compiler.get("verified_register_stream", False)
    spec = lifted.get("target", {}).get("spec") or {}
    storage = spec.get("register_storage", {})
    excluded = set(storage.get("excluded", ()))
    ranges = storage.get("scalar_writable", {})
    # A scalar CSR write can change a scale without issuing a command. Only
    # include scales when the full physical stream rules out such a write.
    hidden = {memory for memory, (lo, hi) in ranges.items()
              if not checked or any(lo <= row.get("csr", -1) <= hi for row in compiler["words"])}
    excluded.update(hidden)
    writers, readers = {}, {}
    evidence = defaultdict(list)
    counts = Counter()
    gaps = Counter()
    bypasses = []

    def keys(region):
        memory = region["memory"]
        if memory in excluded:
            return ()
        return [(memory, i) for i in range(*region["rows"])]

    for event in lifted["events"]:
        seq = event["seq"]
        effect = event.get("effects", {})
        if not effect or effect.get("unknown"):
            writers.clear()
            readers.clear()
            gaps["opaque_commands"] += 1
            continue
        gaps.update(effect.get("unmodeled_register_files", []))
        for region in effect["local_reads"]:
            rows = keys(region)
            if not rows:
                continue
            sources = {writers.get(key) for key in rows}
            if None in sources:
                gaps["unresolved_register_reads"] += 1
            else:
                memory = region["memory"]
                counts[memory] += 1
                if len(evidence[memory]) < 6:
                    evidence[memory].append({"producers": sorted(sources), "consumer": seq, "rows": region["rows"]})
            for key in rows:
                readers[key] = seq
        for region in effect["local_writes"]:
            rows = keys(region)
            if region.get("wait_for_readers") is False:
                prior = sorted({readers[key] for key in rows if key in readers})
                if prior:
                    gaps["bypassed_reader_checks"] += 1
                    if len(bypasses) < 8:
                        bypasses.append({"readers": prior, "writer": seq, "memory": region["memory"],
                                         "rows": region["rows"], "operand_fact": region["operand_fact"]})
            for key in rows:
                writers[key] = seq
                readers.pop(key, None)
    return {"scope": "architectural_issue_order", "timing": compiler["timing"]["provider"] if checked else "unverified",
            "excluded_register_files": sorted(hidden), "resolved_reads": dict(counts), "examples": dict(evidence),
            "limitations": dict(gaps), "reader_bypasses": bypasses,
            **completion_requirements(spec, lifted["events"])}


def completion_requirements(spec, events):
    """Name required prior releases. Architectural issue order cannot observe their cycles."""
    sem = spec.get("semantics", {})
    claims = sem.get("completion", {})
    if not claims:
        return {}
    counts, pairs = Counter(), Counter()
    first, previous, examples = {}, {}, []
    for event in events:
        name = spec.get("names", {}).get(event["name"], event["name"])
        claim = claims.get(name)
        if not claim:
            continue
        seq, pool = event["seq"], claim["pool"]
        counts[name] += 1
        first.setdefault(name, seq)
        if pool in previous:
            origin, old = previous[pool]
            reason = None
            if old["logic"] == claim["logic"]:
                reason = "shared_logic"
            elif old["slots"] + claim["slots"] > claim["capacity"]:
                reason = "insufficient_slots"
            if reason:
                pairs[reason] += 1
                if len(examples) < 16:
                    examples.append({"pool": pool, "prior": origin, "issue": seq, "reason": reason})
        previous[pool] = seq, claim
    return {"completion": {
        "scope": "required_by_declaration", "observed_writebacks": None,
        "instructions": {name: {"issued": n, "first": first[name], **claims[name]} for name, n in counts.items()},
        "required_releases_between_adjacent_pool_issues": dict(pairs), "examples": examples,
        "row_ports": sem.get("row_ports"),
    }}


def compare_schedules(a, b):
    """Separate an observed permutation of host requests from a transfer reduction."""
    left, right = (side.get("compiler", {}) for side in (a, b))
    if (a["target"] != b["target"] or left.get("contract", {}).get("operation") != "native_graph"
            or left.get("contract") != right.get("contract")
            or any(not row.get("verified_register_stream") or "dma" not in row for row in (left, right))):
        return None
    x, y = left["dma"], right["dma"]
    same = x["multiset_sha256"] == y["multiset_sha256"]
    reordered = same and x["order_sha256"] != y["order_sha256"]
    if left["binary_sha256"] == right["binary_sha256"]:
        return None

    def loads(row):
        return [r for r in row["prefix"] if r["direction"] == "read"][:2]

    timing = {}
    if (p := left.get("timeline")) and (q := right.get("timeline")):
        paired = (is_sha256(p.get("dram_sha256", "")) and p["dram_sha256"] == q.get("dram_sha256")
                  and all(p[k] == q[k] for k in ("simulator_sha256", "input_sha256", "results_sha256"))
                  and p["case"]["sample"] == q["case"]["sample"]
                  and all(t["case"]["numerically_exact"] and not any(t["case"]["mismatching_bytes"].values())
                          for t in (p,q)))
        timing = {"paired_timing": {"scope": "retained device simulations", "matched": paired}}
        if paired:
            timing["paired_timing"].update(expert_minus_candidate_cycles=q["cycles"]-p["cycles"],
                                           candidate_intersections=p["dma_channel_intersections"],
                                           expert_intersections=q["dma_channel_intersections"])
    return {**timing,"family": "dma_schedule", "relation": "reordered_dma_requests" if reordered else "physical_schedule",
            "same_logical_dma_multiset": same, "candidate_loads": [r["event"] for r in loads(x)],
            "expert_loads": [r["event"] for r in loads(y)], "candidate_prefix": loads(x), "expert_prefix": loads(y),
            "candidate_delay_cycles": left["timing"]["executed_explicit_delay_cycles"],
            "expert_delay_cycles": right["timing"]["executed_explicit_delay_cycles"],
            "checker": "re-emission and word mapping", "scope": "command issue and explicit delays",
            "requires": ["verify generated DMA channels, waits, storage lifetimes and engine issue spacing",
                         "compare every output and time both complete invocations with matched inputs"]}
