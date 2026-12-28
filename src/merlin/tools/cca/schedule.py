"""Path-local schedule evidence. All event numbers refer to the input lift."""

import itertools
from bisect import bisect_left
from collections import Counter, defaultdict
from statistics import median

from merlin.common.digest import canonical_sha256

from . import equations


def _replication(lifted, sites):
    """Find periodic *distinct issue sites* in repeated leaf loop bodies.

    A rolled loop visiting a single PC many times is not replication. Require the
    same whole sequence of PCs on every observed trip and a stable command form.
    The original factor before compilation is generally unrecoverable.
    """
    loops = lifted.get("loops", [])
    parents = {loop["parent"] for loop in loops}
    leaf = {r["id"]: r for r in loops if r["id"] not in parents and r["iterations"] >= 2}
    streams = defaultdict(list)
    for event in lifted["events"]:
        scope = sites[event["pc"]].get("loops")
        if scope and scope[0] in leaf:
            streams[scope[0]].append(event)
    for index, events in streams.items():
        loop = leaf[index]
        trips = loop["iterations"]
        width, tail = divmod(len(events), trips)
        if tail or width < 2 or len(events) != loop["commands"]:
            continue
        body = events[:width]
        if len({e["pc"] for e in body}) != width:
            continue
        sequence = [(e["pc"], e["name"], e.get("form")) for e in events]
        if sequence != sequence[:width] * trips:
            continue
        kinds = [row[1:] for row in sequence[:width]]
        unit = next(
            (i for i in range(1, width // 2 + 1) if width % i == 0 and kinds == kinds[:i] * (width // i)), None
        )
        if unit is None:
            continue
        # Verify affine progression at corresponding positions in every copy and trip.
        strides = []
        for position in range(min(unit, 16)):
            stream = events[position::unit]
            for field in sorted(stream[0].get("fields", {})):
                values = [e.get("fields", {}).get(field) for e in stream]
                if not all(type(v) is int for v in values):
                    continue
                copies = width // unit
                copy_step = values[1] - values[0]
                trip_step = values[copies] - values[0]
                if copy_step and all(
                    v == values[0] + copy_step * (i % copies) + trip_step * (i // copies)
                    for i, v in enumerate(values)
                ):
                    strides.append(
                        {
                            "position": position,
                            "field": field,
                            "initial": values[0],
                            "copy_step": copy_step,
                            "trip_step": trip_step,
                            "instances": len(values),
                        }
                    )
        yield {
            "affine_fields": strides[:16],
            "loop": index,
            "header": loop["header"],
            "iterations": trips,
            "copies_per_body": width // unit,
            "commands_per_copy": unit,
            "body_pcs": [e["pc"] for e in body[:32]],
            "first_event": body[0]["seq"],
            "interpretation": "replicated command sites consistent with unrolling",
        }


def _alternation(copies, buffers, barriers):
    """Return one A/B/A/B witness per stream with overlapping logical lifetimes."""
    from .analysis import _consumed_blocks, _named_ranges, _overlaps

    windows, seen = defaultdict(list), set()
    blocked = sorted(row["event"] for row in barriers)
    for copy in copies:
        named = _named_ranges(copy.host_ranges, buffers)
        if not named or len({name for name, _, _ in named}) != 1:
            continue
        name = named[0][0]
        key = name, copy.regions[0]["memory"]
        window = windows[key]
        if key in seen:
            continue
        if not copy.consumers or len(_consumed_blocks(copy)) != len(copy.regions):
            window.clear()
            continue
        window.append(copy)
        if len(window) < 4:
            continue
        a, b, c, d = window
        window.pop(0)
        at = bisect_left(blocked, a.event)
        if at < len(blocked) and blocked[at] <= d.consumers[-1]:
            continue
        if (
            a.regions != c.regions
            or b.regions != d.regions
            or any(
                r["memory"] == s["memory"] and _overlaps(r["rows"], s["rows"])
                for r in a.regions
                for s in b.regions
            )
            or any(x.configuration != a.configuration for x in (b, c, d))
            or len({x.host_ranges for x in (a, b, c, d)}) < 2
            or not (b.event < a.consumers[-1] < c.event < b.consumers[-1] < d.event < c.consumers[-1])
        ):
            continue
        seen.add(key)
        yield {
            "buffer": name,
            "slots": [a.regions, b.regions],
            "loads": [a.event, b.event, c.event, d.event],
            "last_reads": [x.consumers[-1] for x in (a, b, c, d)],
            "first_reads": [x.consumers[0] for x in (a, b, c, d)],
            "channels": [x.channel for x in (a, b, c, d)],
            "completions": [x.completion for x in (a, b, c, d)],
            "interpretation": "two alternating storage slots with interleaved issue and use",
        }


def _pipeline(witness):
    loads = witness["loads"]
    gaps = [b - a for a, b in itertools.pairwise(loads)]
    edges = []
    for load, channel, completion, read in zip(loads, witness["channels"], witness["completions"],
                                               witness["first_reads"], strict=True):
        if channel is not None and completion is not None and load < completion < read:
            edges.append({"load": load, "channel": channel, "wait": completion, "first_read": read})
    return {
        "buffer": witness["buffer"],
        "loads": loads,
        "last_reads": witness["last_reads"],
        "completion_edges": edges,
        "all_loads_waited_before_first_read": True if len(edges) == len(loads) else None,
        "consumer_retirement": "unestablished",
        "initiation_interval_cycles": None,
        "issue_gaps_commands": gaps,
        "steady_issue_gap_commands": gaps[0] if len(set(gaps)) == 1 else None,
        "prefetch_lead_commands": [x - y for x, y in zip(witness["last_reads"], loads[1:])],
        "reuse_slack_commands": [x - y for x, y in zip(loads[2:], witness["last_reads"])],
        "scope": "alternating copy window in command order",
    }


def band_sequence(bands):
    """Summarize consecutive requests touching the same set of row bands."""
    runs = [sum(1 for _ in group) for _, group in itertools.groupby(bands)]
    return {"changes": max(0, len(runs) - 1), "longest_run": max(runs, default=0)}


def _load_windows(copies, buffers, memories):
    """Summarize every named copy with full-width consumer coverage in issue order."""
    from .analysis import _consumed_blocks, _named_ranges

    rows = defaultdict(list)
    for copy in copies:
        logical = _named_ranges(copy.host_ranges, buffers)
        if not logical or len({r[0] for r in logical}) != 1 or not copy.regions or not copy.consumers:
            continue
        if len(_consumed_blocks(copy)) != len(copy.regions):
            continue
        memory = copy.regions[0]["memory"]
        spec = memories.get(memory, {})
        depth = spec.get("bank_rows")
        if type(depth) is not int or depth <= 0 or type(spec.get("rows")) is not int:
            continue
        if any(r["memory"] != memory or not 0 <= r["rows"][0] < r["rows"][1] <= spec["rows"]
               for r in copy.regions):
            continue
        # A band is a row coordinate, without a claim about concurrent bank service.
        bands = sorted({i for r in copy.regions for i in range(r["rows"][0] // depth,
                                                               (r["rows"][1] - 1) // depth + 1)})
        logical_key = canonical_sha256([logical, copy.configuration])
        mapping = [(r["rows"], r.get("columns")) for r in copy.regions]
        rows[logical[0][0], memory, depth].append((logical_key, canonical_sha256(mapping), copy, bands))
    result = {}
    for (name, memory, depth), entries in sorted(rows.items()):
        gaps = [c.consumers[0] - c.event for _, _, c, _ in entries]
        band_counts = Counter(str(i) for _, _, _, bands in entries for i in bands)
        # Count changes in the set of touched bands, never a guessed bank for a crossing copy.
        result.setdefault(name, {})[memory] = {
            "band_sequence": band_sequence(bands for _, _, _, bands in entries),
            "requests": len(entries), "rows_per_band": depth, "requests_touching_band": dict(band_counts),
            "request_multiset": canonical_sha256(sorted(k for k, _, _, _ in entries)),
            "placement_multiset": canonical_sha256(sorted((k, m) for k, m, _, _ in entries)),
            "first_use_gap_commands": {"min": min(gaps), "median": median(gaps), "max": max(gaps)},
            "loads": [c.event for _, _, c, _ in entries[:8]],
            "examples": [{"load": c.event, "first_read": c.consumers[0], "last_read": c.consumers[-1],
                          "bands": bands, "first_rows": c.regions[0]["rows"]}
                         for _, _, c, bands in entries[:8]],
        }
    return result


def _window_changes(left, right, name, x, y):
    if not x.get("requests") or x["requests"] != y.get("requests"):
        return
    for memory, a in left.get("load_windows", {}).get(name, {}).items():
        b = right.get("load_windows", {}).get(name, {}).get(memory)
        if (not b or a["requests"] != x["requests"] or b["requests"] != y["requests"]
                or a["request_multiset"] != b["request_multiset"] or a["rows_per_band"] != b["rows_per_band"]):
            continue
        changed = [k for k in ("placement_multiset", "first_use_gap_commands", "band_sequence") if a[k] != b[k]]
        if changed:
            yield {"family": "operand_staging", "relation": "same_requests_different_staging",
                   "buffer": name, "memory": memory, "changes": changed, "candidate": a, "expert": b,
                   "candidate_loads": a["loads"], "expert_loads": b["loads"],
                   "requires": ["verify destination capacity, address mapping, dependencies and completion",
                                "measure matched binaries to test a latency or bank-contention hypothesis"]}


def storage_history(events, *, spec=None):
    """Resolve storage lifetimes on an issue stream, with or without host PCs."""
    from merlin.contracts.dataflow import handoffs

    from .semantic import Lifetimes

    spec = spec or {}
    sem = spec.get("semantics", {})
    flow = sem.get("dataflow")
    mappings, samples, counts = {}, [], Counter()
    if flow:
        by_form = {name: {row["mapping"] for row in form["numerical_candidates"]}
                   for name, form in sem["instructions"].items() if form.get("numerical_candidates")}
    edges, examples, traffic = Counter(), [], Counter()
    owners, pending = {}, defaultdict(set)
    unresolved_reads = 0
    communication = Counter()
    live = Lifetimes()
    outstanding = defaultdict(list)
    completion_edges, interrupted, completed, empty_waits = [], 0, 0, 0
    for seq, event in enumerate(events):
        seq = event.get("seq", seq)
        effects = event.get("effects", {})
        if flow:
            name = spec.get("names", {}).get(event["name"], event["name"])
            key = f"{name}.{event['form']}" if event.get("form") else name
            consumer = by_form.get(key)
            if consumer and effects.get("local_writes"):
                mappings[seq] = consumer
        if (
            not effects
            or effects.get("unknown")
            or effects.get("copy_unknown")
            or effects.get("scope") == "operand_only"
        ):
            interrupted += sum(map(len, outstanding.values()))
            outstanding.clear()
            live.clear()
            owners.clear()
            pending.clear()
            continue
        for direction in ("issues", "completes"):
            if effects.get(direction) is not None:
                communication[direction, effects[direction]] += 1
        if (channel := effects.get("completes")) is not None:
            requests = outstanding.pop(channel, [])
            empty_waits += int(not requests)
            completed += len(requests)
            for issue in requests[: 16 - len(completion_edges)]:
                completion_edges.append({"channel": channel, "issue": issue, "completion": seq})
            for key, producer in pending.pop(channel, ()):
                if key in owners and owners[key][0] == producer:
                    owners[key] = (*owners[key][:2], seq)
        if (channel := effects.get("issues")) is not None:
            outstanding[channel].append(seq)
        for side in ("local_reads", "local_writes"):
            for region in effects.get(side, ()):
                memory, (lo, hi) = region["memory"], region["rows"]
                traffic[memory, side] += hi - lo
                width = region.get("columns")
                if side == "local_writes":
                    for i in range(lo, hi):
                        key = memory, i
                        live.finish(key, seq)
                        # Conflicting unfinished writes cannot prove a reaching definition.
                        if key in owners and owners[key][2] is None:
                            owners[key] = (seq, None, None)
                            continue
                        live.last[key] = (seq, seq)
                        owners[key] = (seq, width, None if effects.get("issues") is not None else seq)
                        if (channel := effects.get("issues")) is not None:
                            pending[channel].add((key, seq))
                    continue
                sources = {owners.get((memory, i)) for i in range(lo, hi)}
                if (
                    not width
                    or not sources
                    or None in sources
                    or any(not cols or cols < width or end is None for _, cols, end in sources)
                ):
                    unresolved_reads += 1
                    continue
                for i in range(lo, hi):
                    live.last[memory, i] = (owners[memory, i][0], seq)
                for producer, _, end in sorted(sources):
                    edges[memory] += 1
                    if flow and consumer and producer in mappings:
                        for a, b in handoffs(flow, mappings[producer], consumer):
                            counts[a, b] += 1
                            if counts[a, b] <= 4:
                                samples.append({"producer": producer, "consumer": seq,
                                                "engines": [a, b], "memory": memory})
                    if len(examples) < 16:
                        examples.append(
                            {
                                "producer": producer,
                                "completion": end if producer != end else None,
                                "consumer": seq,
                                "read": region,
                                "producers_for_read": len(sources),
                            }
                        )
    return {
        **({"dataflow": {"declared": flow, "candidate_handoffs": samples,
                         "counts": [{"engines": [a, b], "reads": n} for (a, b), n in counts.items()]}}
           if flow else {}),
        "lifetimes": live.report(),
        "protocol": {
            "completed_issues": completed,
            "unmatched_waits": empty_waits,
            "unresolved_before_barrier": interrupted,
            "outstanding": sum(map(len, outstanding.values())),
            "examples": completion_edges,
        },
        "communication": [
            {"action": action, "channel": channel, "count": count}
            for (action, channel), count in communication.items()
        ],
        "storage": [{"memory": m, "effect": side, "rows": count} for (m, side), count in traffic.items()],
        "local_dependencies": {
            "producer_read_pairs": dict(edges),
            "unresolved_reads": unresolved_reads,
            "examples": examples,
        },
    }


def project(lifted, sites, result, copies):
    """Bound the examples shown to agents while accounting for the entire retained path."""
    forms, geometry, unknown = Counter(), Counter(), 0
    first = None
    before = Counter()
    compiler = lifted.get("compiler", {})
    from .semantic import selections, vectors

    spec = lifted["target"].get("spec") or {}
    semantics = (lifted["target"].get("spec") or {}).get("semantics", {})
    for event in lifted["events"]:
        seq, pc = event["seq"], event["pc"]
        role = sites[pc].get("role") or "unbound"
        forms[role, event["name"], event.get("form")] += 1
        unknown += sum(v.get("value") is None for v in event["operands"].values())
        if role == "compute" and first is None:
            first = {"event": seq, "pc": pc, **before}
        for region in event.get("reads", {}).get("regions", []):
            geometry[region.get("rows"), region.get("row_stride"), region.get("row_bytes")] += 1
        if first is None and role == "load":
            before["loads"] += 1
            before["known_bytes"] += sum(b - a for a, b in event.get("reads", {}).get("ranges", []))
    complete = result["path"]["complete"]
    # Each kind records the total and a bounded sample. The lift retains the exact instruction bits.
    encodings = [
        {
            "role": role,
            "command": name,
            "form": form,
            "count": count,
            "pattern": lifted.get("commands", {}).get(name, {}).get("pattern"),
        }
        for (role, name, form), count in forms.most_common()
    ]
    layouts = [
        {"rows": rows, "stride": step, "row_bytes": width, "count": count}
        for (rows, step, width), count in geometry.most_common(16)
    ]
    history = storage_history(lifted["events"], spec=spec)
    unresolved_reads = history["local_dependencies"]["unresolved_reads"]
    alternating = (
        list(_alternation(copies, lifted["program"].get("buffers", {}), result["barriers"]))[:16]
        if complete
        else []
    )
    timeline = compiler.get("timeline", {})
    indexed = equations.project(
        spec, lifted["events"], declared=compiler.get("math_matches", ()),
        complete=complete and not unknown and len(lifted["events"]) == lifted["status"]["commands"],
    )
    return {
        **({"indexed": indexed} if indexed is not None else {}),
        "scope": "command_issue_order",
        **history,
        "dispatch": compiler.get("dispatch"),
        "compute": list(selections(spec, result, lifted["events"], sites)),
        "vectors": list(vectors(spec, lifted["events"])),
        "timeline": timeline,
        "loops": lifted.get("loops", [])[:64],
        "source_hashes": semantics.get("source_hashes", {}),
        "numerics": {
            "spec_policy_sha256": semantics.get("numerics_sha256"),
            "available_reductions": semantics.get("reductions", {}),
            "observed_numerical_outputs": "requires_independent_execution",
        },
        "encoding": encodings,
        "host_loops": len(lifted.get("loops", [])),
        "replicated_bodies": list(_replication(lifted, sites))[:16] if complete else [],
        "load_windows": _load_windows(copies, lifted["program"].get("buffers", {}), spec.get("local_memories", {}))
        if complete and result["path"].get("basis") == "scalar_interpretation"
        and not result["barriers"] and not unresolved_reads and not unknown else {},
        "alternating_buffers": alternating,
        "pipelines": [_pipeline(w) for w in alternating],
        "first_compute": first,
        "transfer_shapes": layouts,
        "distinct_transfer_shapes": len(geometry),
        "coverage": {
            "unknown_operands": unknown,
            "effect_barriers": len(result["barriers"]),
            "commands_kept": len(lifted["events"]),
            "commands_issued": lifted["status"]["commands"],
            "hardware_launches": len(result["hardware_loop_launches"]),
            "unsupported_commands": sum(s["count"] for s in sites.values() if s.get("role") == "unsupported"),
            "physical_overlap": "simulator_stage_intersections"
            if timeline.get("dma_channel_intersections")
            else "unestablished",
            "source_pass_history": "unestablished"
            if not compiler.get("passes")
            else "declared_with_checked_command_deltas",
        },
    }


def compare(a, b):
    """Compare evidence scoped to the reported lifts, with absence distinct from a zero."""
    left, right = a.get("schedule"), b.get("schedule")
    if not left or not right:
        return {"status": "missing_schedule_evidence"}
    keys = (
        "dispatch",
        "encoding",
        "compute",
        "numerics",
        "communication",
        "storage",
        "transfer_shapes",
        "first_compute",
        "alternating_buffers",
        "load_windows",
        "replicated_bodies",
        "local_dependencies",
        "coverage",
        "vectors",
        "lifetimes",
        "protocol",
        "spatial",
        "layouts",
        "pipelines",
        "timeline",
    )

    def signature(row, key):
        value = row.get(key)
        if key == "first_compute" and value:
            value = {k: v for k, v in value.items() if k != "pc"}
        if key == "compute" and value:
            value = [{k: v for k, v in item.items() if k != "pc"} for item in value]
        return canonical_sha256(value)

    return {
        "status": "observed_paths",
        **({"indexed": equations.compare(left.get("indexed"), right.get("indexed"))}
           if "indexed" in left or "indexed" in right else {}),
        "different": [k for k in keys if signature(left, k) != signature(right, k)],
        "first_compute": {"candidate": left["first_compute"], "expert": right["first_compute"]},
    }


def mechanisms(a, b, contract):
    """Compare like-for-like dense paths. An observed difference has no inherent speed ranking."""
    left, right = a.get("schedule", {}), b.get("schedule", {})
    if not left or not right:
        return
    views = [r["effect_profile"]["host_footprints"]["read"] for r in (a, b)]
    if any(v.get("unattributed_bytes") or v.get("unresolved_requests") for v in views):
        return
    for t in contract["tensors"][:2]:
        name = t["name"]
        x, y = (v.get("by_buffer", {}).get(name, {}) for v in views)
        if all(not r["path"].get("assumptions") and not r.get("barriers") for r in (a, b)):
            yield from _window_changes(left, right, name, x, y)
        if (
            x.get("unique_ranges_sha256")
            and x["unique_ranges_sha256"] == y.get("unique_ranges_sha256")
            and x["footprint_bytes"] == y["footprint_bytes"]
            and x["requests"] > y["requests"]
        ):
            yield {
                "family": "transfer_width",
                "relation": "more_requests_same_bytes",
                "buffer": name,
                "candidate": x,
                "expert": y,
                "candidate_loads": [],
                "expert_loads": [],
                "requires": [
                    "prove compatible row grouping, destination layout and DMA limits",
                    "verify unchanged byte coverage and independent outputs",
                ],
            }
    x, y = (v.get("spatial", {}) for v in (left, right))
    if (
        x.get("status") != "complete_tile_coordinates"
        or y.get("status") != x["status"]
        or x["tile_mkn"] != y["tile_mkn"]
        or x["mapping"] != y["mapping"]
    ):
        return
    if x.get("resident_weight_products", 0) < y.get("resident_weight_products", 0):
        yield {
            "family": "array_residency",
            "relation": "more_resident_products",
            "status": "hypothesis",
            "candidate": x.get("resident_weight_products", 0),
            "expert": y["resident_weight_products"],
            "candidate_loads": [],
            "expert_loads": [],
            "requires": ["keep the same weight tile in the array across products and preserve reduction order"],
        }
    if x["order"]["order_sha256"] != y["order"]["order_sha256"]:
        yield {
            "family": "tile_traversal",
            "relation": "different_product_order",
            "status": "hypothesis",
            "candidate": x["order"],
            "expert": y["order"],
            "candidate_loads": [],
            "expert_loads": [],
            "requires": [
                "check tile traversal, lifetime pressure and output reduction order",
                "measure the matched schedules before ranking them",
            ],
        }
    for key, family, relation in (
        ("alternating_buffers", "alternating_storage", "expert_interleaves_slots"),
        ("replicated_bodies", "replicated_sites", "expert_repeats_command_sites"),
    ):
        if right.get(key) and not left.get(key):
            yield {
                "family": family,
                "relation": relation,
                "status": "hypothesis",
                "expert": right[key][0],
                "candidate_loads": [],
                "expert_loads": right[key][0].get("loads", []),
                "requires": ["verify the loop bounds, memory aliasing and dependencies before rewriting"],
            }
    first, second = (s["effect_profile"]["roles"].get("sync", 0) for s in (a, b))
    if first > second:
        yield {
            "family": "fence_spacing",
            "relation": "more_sync_commands",
            "status": "hypothesis",
            "candidate": first,
            "expert": second,
            "candidate_loads": [],
            "expert_loads": [],
            "requires": ["prove all completion obligations, including the caller and other engines"],
        }
