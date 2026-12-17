"""Recover candidate compiler optimizations from declared effects on lifted paths."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

from merlin.tools.cca.comparison import _complete
from merlin.tools.cca.effects import _merge


@dataclass
class Copy:
    event: int
    regions: tuple[dict, ...]
    host_ranges: tuple
    configuration: dict
    host_views: tuple = ()
    consumers: list = field(default_factory=list)
    channel: int | None = None
    completion: int | None = None
    # First evidence for each full-width interval during this copy's lifetime.
    block_reads: dict[int, dict[tuple[int, int], int]] = field(default_factory=dict)

    def overlaps_host(self, ranges):
        return any(_overlaps(a, b) for a in self.host_ranges for b in ranges)

    def note_reads(self, event, reads):
        supplied = False
        for index, write in enumerate(self.regions):
            start, end = write["rows"]
            for read in reads:
                lo, hi = read["rows"]
                if (read["memory"] != write["memory"] or not start <= lo < hi <= end
                        or not 0 < read["columns"] <= write["columns"]):
                    continue
                supplied = True
                if read["columns"] == write["columns"]:
                    self.block_reads.setdefault(index, {}).setdefault((lo, hi), event)
        if supplied:
            self.consumers.append(event)

    def same_copy(self, other):
        def layout(views):
            return tuple((v["address"], v["rows"], v["row_stride"], v["row_bytes"],
                          tuple(map(tuple, v.get("repeat", ())))) for v in views)

        return (self.regions == other.regions and self.host_ranges == other.host_ranges
                and self.configuration == other.configuration and layout(self.host_views) == layout(other.host_views))


def _sum_lengths(ranges):
    return sum(hi - lo for lo, hi in ranges)


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _adjacent(left, right):
    if (any(len(c.regions) != 1 or len(c.host_views) != 1 for c in (left, right))
            or left.configuration != right.configuration):
        return False
    a, b = left.host_views[0], right.host_views[0]
    ra, rb = left.regions[0], right.regions[0]
    return (_same_host_footprint(left, a) and _same_host_footprint(right, b)
            and a["rows"] == ra["rows"][1] - ra["rows"][0] and b["rows"] == rb["rows"][1] - rb["rows"][0]
            and ra["memory"] == rb["memory"] and ra["rows"][1] <= rb["rows"][0]
            and a["rows"] == b["rows"] and a["row_stride"] == b["row_stride"]
            and a["row_stride"] >= a["row_bytes"] + b["row_bytes"]
            and a["address"] + a["row_bytes"] == b["address"])


def _sliding_rows(older, current):
    if (older.configuration != current.configuration or len(older.host_views) != 1
            or len(current.host_views) != 1 or older.host_ranges == current.host_ranges):
        return None
    return _sliding_overlap(older.host_views[0], current.host_views[0])


def _sliding_overlap(a, b):
    alignment = _aligned_overlap(a, b)
    if alignment is None:
        return None
    stride, rows = alignment
    return [[b["address"] + i * stride, b["address"] + i * stride + b["row_bytes"]] for i in range(rows)]


def _aligned_overlap(a, b):
    shift, stride = b["address"] - a["address"], a["row_stride"]
    if (a.get("repeat") or b.get("repeat") or stride <= 0 or stride < a["row_bytes"]
            or b["row_stride"] != stride or b["row_bytes"] != a["row_bytes"]
            or shift <= 0 or shift % stride or shift // stride >= a["rows"]):
        return None
    return stride, min(a["rows"] - shift // stride, b["rows"])


def _host_rows(view, address, width):
    return _merge((address + row * view["row_stride"], address + row * view["row_stride"] + width)
                  for row in range(view["rows"]))


def _same_host_footprint(copy, view):
    return (not view.get("repeat") and view["rows"] > 0 and view["row_bytes"] > 0
            and _host_rows(view, view["address"], view["row_bytes"]) == _merge(copy.host_ranges))


def _relative_blocks(regions):
    origin = regions[0]["rows"][0]
    return [(r["rows"][0] - origin, r["rows"][1] - origin, r["columns"]) for r in regions]


def _group_matches(pair, wide):
    a, b = pair["host_views"]
    view, = wide["host_views"]
    return (_verified_block_consumption(pair) and _verified_block_consumption(wide) and not view.get("repeat")
            and view["rows"] == a["rows"] and view["row_stride"] == a["row_stride"]
            and view["row_bytes"] == a["row_bytes"] + b["row_bytes"]
            and pair["local"][0]["memory"] == wide["local"][0]["memory"]
            and _relative_blocks(pair["local"]) == _relative_blocks(wide["local"]))


def _verified_block_consumption(observation):
    """Only current, coverage-bearing cached observations can support a proposal."""
    covered = observation.get("block_consumption", ())
    regions = observation["local"]
    if len(covered) != len(regions) or not covered:
        return False
    consumers = set(observation["consumers"])
    return all(
        all(row["event"] in consumers for row in block)
        and _merge(tuple(row["rows"]) for row in block) == [tuple(region["rows"])]
        for region, block in zip(regions, covered, strict=True)
    )


def _named_ranges(ranges, buffers):
    named = []
    for lo, hi in ranges:
        bases = [(name, view["address"]) for name, view in buffers.items()
                 if view["address"] <= lo < hi <= view["address"] + view["bytes"]]
        if len(bases) != 1:
            return None
        name, base = bases[0]
        named.append((name, lo - base, hi - base))
    return tuple(named)


def _observation(kind, copies, buffers):
    first = copies[0]
    return {"kind": kind, "loads": [copy.event for copy in copies],
            "consumer_count": len({event for copy in copies for event in copy.consumers}),
            "consumers": [event for copy in copies for event in copy.consumers],
            "consumers_by_load": [copy.consumers for copy in copies],
            "completion_events": [copy.completion for copy in copies],
            "local": first.regions, "host_ranges": first.host_ranges,
            "logical_ranges": _named_ranges(first.host_ranges, buffers), "configuration": first.configuration,
            "host_layout": [[v["rows"], v["row_stride"], v["row_bytes"], list(v.get("repeat", ()))]
                            for v in first.host_views]}


def _consumed_blocks(copy):
    """Keep only full-width reads whose row union covers the transferred block."""
    return {
        index: [{"rows": span, "event": event} for span, event in sorted(rows.items())]
        for index, rows in copy.block_reads.items()
        if _merge(rows) == [tuple(copy.regions[index]["rows"])]
    }


def _grouped_copy_sections(copy, buffers):
    if len(copy.regions) <= 1 or len(copy.host_views) != 1 or not copy.block_reads:
        return
    view, = copy.host_views
    columns = [region["columns"] for region in copy.regions]
    width, row_bytes = sum(columns), view["row_bytes"]
    if (not all(c > 0 for c in columns) or row_bytes % width or not _same_host_footprint(copy, view)
            or view["row_stride"] < row_bytes
            or any(region["rows"][1] - region["rows"][0] != view["rows"] for region in copy.regions)
            or any(a["memory"] != b["memory"] or a["rows"][1] > b["rows"][0]
                   for a, b in zip(copy.regions, copy.regions[1:]))):
        return

    covered = _consumed_blocks(copy)
    size = row_bytes // width

    def section(kind, indexes, address):
        consumption = [covered[i] for i in indexes]
        events = sorted({read["event"] for block in consumption for read in block})
        regions = [copy.regions[i] for i in indexes]
        length = size * sum(r["columns"] for r in regions)
        ranges = _host_rows(view, address, length)
        return _observation(kind, [copy], buffers) | {
            "local": regions, "host_ranges": ranges, "logical_ranges": _named_ranges(ranges, buffers),
            "host_views": (view | {"address": address, "row_bytes": length, "bytes": length * view["rows"]},),
            "requested_bytes": _sum_lengths(ranges), "consumer_count": len(events), "consumers": events,
            "consumers_by_load": [events],
            "block_consumption": consumption,
        }

    if len(covered) == len(copy.regions):
        yield section("multi_block_transfer", range(len(copy.regions)), view["address"])
    if len(copy.regions) > 2:
        first = view["address"]
        for index, column in enumerate(columns[:-1]):
            if index in covered and index + 1 in covered:
                yield section("multi_block_subsection", range(index, index + 2), first)
            first += size * column


def _sliding_frontiers(copies, buffers, loops):
    """Identify a stable sequence of spatial input staging within recovered loops."""
    streams = defaultdict(dict)
    for copy in copies:
        if len(copy.host_views) != 1 or not copy.consumers:
            continue
        view, = copy.host_views
        named = _named_ranges(copy.host_ranges, buffers)
        if not named or not all(row[0] == named[0][0] for row in named):
            continue
        scope = loops[copy.event]
        if not scope:
            continue
        key = (named[0][0], scope[0], copy.regions[0]["memory"], view["row_stride"], view["row_bytes"],
               tuple(sorted(copy.configuration.items())))
        streams[key].setdefault(named[0][1], copy)
    for (name, loop, _, _, _, _), stream in streams.items():
        ordered = [stream[start] for start in sorted(stream)]
        if len(ordered) < 3:
            continue
        by_distance = defaultdict(list)
        for a, b in zip(ordered, ordered[1:]):
            if a.event < b.event:
                by_distance[b.host_views[0]["address"] - a.host_views[0]["address"]].append((a, b))
        for distance, examples in sorted(by_distance.items()):
            if len(examples) < 2:
                continue
            a, b = examples[0]
            overlap = _sliding_rows(a, b)
            yield _observation("spatial_staging", [a, b], buffers) | {
                "host_views": a.host_views + b.host_views, "buffer": name, "scope_loop": loop,
                "window_step_bytes": distance,
                "shared_host_ranges": overlap or [], "shared_logical_ranges": _named_ranges(overlap or [], buffers),
                "supporting_pairs": len(examples), "status": "pattern",
                "requires": ["match source tensor indexing and recover which distinct consumers use the staged data",
                             "prove ring capacity, transfer completion and each consumer lifetime before choosing reuse"],
            }


def analyze(lifted):
    """Find retained tiles and repeated copies on this path, with unresolved effects visible."""
    events = lifted["events"]
    buffers = lifted["program"].get("buffers", {})
    complete = _complete(lifted) and not lifted["status"].get("truncated") and len(events) == lifted["status"]["commands"]
    assumptions = lifted["status"].get("assumptions", [])
    status = {"complete": complete, "stop": lifted["status"]["reason"], "assumptions": assumptions}
    if derived := lifted["status"].get("derived_branches"):
        status["derived_branches"] = derived
    target = lifted["target"]
    result = {"program_sha256": lifted["program"]["sha256"], "target": {
        "spec_sha256": (target.get("spec") or {}).get("sha256"), **target.get("effect_identity", {}),
    }, "path": status, "observations": [], "barriers": [],
        "hardware_loop_launches": [{key: loop[key] for key in (
            "event", "pc", "command", "slot", "configured_by", "shape", "flags", "unknown", "unrolls_to", "derived_from",
        )} | {"internal_effect_scope": "derived from the binding; not observed as hardware command retirement"}
                                   for loop in lifted.get("hardware_loops", ())]}
    if sources := target.get("effect_sources"):
        result["effect_sources"] = sources
    if not any("effects" in event for event in events):
        result["reason"] = "lift has no declared command effects"
        return result
    live, observed, repeats, barriers = {}, [], [], result["barriers"]
    adjacent, sliding = [], []
    # A transfer can keep writing after its copy ceases to be usable as evidence.
    pending_transfers = defaultdict(list)
    sites = {site["pc"]: site for site in lifted["sites"]}
    loops = {event["seq"]: tuple(sites[event["pc"]].get("loops", ())) for event in events}
    row_owners = defaultdict(set)

    def row_keys(regions):
        return ((r["memory"], i) for r in regions for i in range(*r["rows"]))

    def invalidate(seqs):
        for seq in seqs:
            old = live.pop(seq)
            for key in set(row_keys(old.regions)):
                owners = row_owners[key]
                owners.remove(seq)
                if not owners:
                    del row_owners[key]

    def owners(regions):
        return {seq for key in row_keys(regions) for seq in row_owners.get(key, ())}

    for event in events:
        seq = event["seq"]
        for write in event.get("host_writes_since_previous", ()):
            if (reason := write.get("unknown")) is not None:
                live.clear()
                row_owners.clear()
                barriers.append({"event": seq, "pc": write["pc"], "reason": reason})
            else:
                invalidate([copy.event for copy in live.values() if copy.overlaps_host([write["range"]])])
        effects = event.get("effects", {"unknown": "missing declared effects"})
        host_writes = effects.get("host_writes", {})
        if (reason := effects.get("unknown") or host_writes.get("unbounded")) is not None:
            live.clear()
            row_owners.clear()
            barriers.append({"event": seq, "pc": event["pc"], "reason": reason})
            continue
        if (reason := effects.get("copy_unknown")) is not None:
            barriers.append({"event": seq, "pc": event["pc"], "reason": reason})
        if effects.get("scope") == "operand_only":
            live.clear()
            row_owners.clear()
            barrier = {"event": seq, "pc": event["pc"], "reason": "operand-only effect lacks a complete effect model"}
            if missing := effects.get("unmodeled_register_files"):
                barrier["unmodeled_register_files"] = missing
            barriers.append(barrier)
            continue
        if (channel := effects.get("completes")) is not None:
            for copy in pending_transfers.pop(channel, ()):
                copy.completion = seq
        for producer in sorted(owners(effects["local_reads"])):
            copy = live[producer]
            if copy.channel is None or copy.completion is not None:
                copy.note_reads(seq, effects["local_reads"])
            else:
                barriers.append({"event": seq, "pc": event["pc"], "producer": producer,
                                 "channel": copy.channel, "reason": "local read before transfer completion"})
                invalidate([producer])
        if ranges := host_writes.get("ranges"):
            # A relative host write cannot establish disjointness from an absolute saved source.
            invalidate(list(live) if host_writes.get("relative_to")
                       else [copy.event for copy in live.values() if copy.overlaps_host(ranges)])
        overwritten = [live[i] for i in sorted(owners(effects["local_writes"]))]
        written_rows = set(row_keys(effects["local_writes"])) if pending_transfers else set()
        conflicts = [old for group in pending_transfers.values() for old in group
                     if not written_rows.isdisjoint(row_keys(old.regions))]
        for old in conflicts:
            barriers.append({"event": seq, "pc": event["pc"], "producer": old.event,
                             "channel": old.channel, "reason": "local overwrite before transfer completion"})
        invalidate([copy.event for copy in overwritten])
        if transfer := effects.get("copy"):
            copy = Copy(seq, tuple(effects["local_writes"]), tuple(tuple(r) for r in transfer["host_ranges"]),
                        transfer["configuration"], tuple(event.get("reads", {}).get("regions", ())),
                        channel=effects.get("issues"))
            if copy.channel is not None:
                pending_transfers[copy.channel].append(copy)
            if conflicts:
                continue
            if (observed and observed[-1].event == seq - 1 and not event.get("host_writes_since_previous")
                    and _adjacent(observed[-1], copy)):
                adjacent.append((observed[-1], copy))
            repeats.extend((old, copy) for old in overwritten if old.same_copy(copy))
            for old in overwritten:
                if overlap := _sliding_rows(old, copy):
                    sliding.append((old, copy, overlap))
            live[seq] = copy
            for key in row_keys(copy.regions):
                row_owners[key].add(seq)
            observed.append(copy)
    observations = result["observations"]
    observations.extend(_observation("retained_copy", [copy], buffers) for copy in observed if len(copy.consumers) > 1)
    observations.extend(_observation("completed_transfer", [copy], buffers) for copy in observed
                        if copy.completion is not None and copy.consumers)
    observations.extend(_observation("repeated_copy", pair, buffers) for pair in repeats
                        if all(copy.consumers for copy in pair))
    observations.extend(section for copy in observed for section in _grouped_copy_sections(copy, buffers))
    observations.extend(_sliding_frontiers(observed, buffers, loops))
    for a, b in adjacent:
        left = _consumed_blocks(a).get(0)
        right = _consumed_blocks(b).get(0)
        if left and right:
            ranges = _merge(a.host_ranges + b.host_ranges)
            observations.append(_observation("adjacent_transfers", [a, b], buffers) | {
                "host_ranges": ranges, "logical_ranges": _named_ranges(ranges, buffers),
                "local": a.regions + b.regions, "host_views": a.host_views + b.host_views,
                "consumers_by_load": [[entry["event"] for entry in block] for block in (left, right)],
                "block_consumption": [left, right], "status": "opportunity",
                "requires": ["one supported grouped request covers the same local destinations and host byte ranges",
                             "compatible alignment and transfer limits", "legal issue and completion order"],
            })
    for a, b, overlap in sliding:
        if a.consumers and b.consumers:
            observations.append(_observation("sliding_window_reload", [a, b], buffers) | {
                "shared_host_ranges": overlap, "shared_logical_ranges": _named_ranges(overlap, buffers),
                "host_views": a.host_views + b.host_views,
                "status": "opportunity",
                "requires": ["prove mapping from copy windows back to the source tensor indexing",
                             "prove immutability, non-overlapping private storage and all consumer lifetimes",
                             "preserve padding, copy completion and observable arithmetic"],
            })
    # Keep source references independently of layout and toolchain addresses.
    event_map = {event["seq"]: event for event in events}
    for observation in observations:
        observation["evidence"] = []
        consumers = observation["consumers"]
        observation["evidence_is_excerpt"] = len(consumers) > 4
        sample = consumers if len(consumers) <= 4 else consumers[:2] + consumers[-2:]
        completions = [e for e in observation["completion_events"] if e is not None]
        for seq in sorted(set(observation["loads"] + sample + completions)):
            event = event_map[seq]
            site = sites[event["pc"]]
            observation["evidence"].append({"event": seq, "pc": event["pc"], "command": event["name"],
                                            "source": site.get("source"), "loops": site.get("loops", []),
                                            "operand_writes": {name: operand["write"]
                                                               for name, operand in event["operands"].items()}})
    return result


def _spatial_matches(reload, staging):
    left, right = reload["host_views"]
    expert, _ = staging["host_views"]
    if not staging.get("shared_logical_ranges"):
        return False
    addresses = reload["shared_logical_ranges"]
    groups = {span[0] for span in addresses} if addresses else set()
    return (groups == {staging["buffer"]} and reload["configuration"] == staging["configuration"]
            and left["row_bytes"] == expert["row_bytes"] and right["row_bytes"] == expert["row_bytes"]
            and left["row_stride"] == expert["row_stride"] and right["row_stride"] == expert["row_stride"]
            and left["rows"] == expert["rows"] and right["rows"] == expert["rows"])


def _rolling_evidence(pattern):
    """A bounded example of overlapping source rows, tied to observed consumers."""
    if len(pattern.get("host_views", ())) != 2:
        return None
    left, right = pattern["host_views"]
    stride, width = left["row_stride"], left["row_bytes"]
    shared = pattern.get("shared_logical_ranges") or ()
    if (not shared or stride <= 0 or any(name != pattern["buffer"] or hi - lo != width for name, lo, hi in shared)
            or any(b[1] - a[1] != stride for a, b in zip(shared, shared[1:]))
            or (expected := _aligned_overlap(left, right)) is None or len(shared) != expected[1]
            or pattern["window_step_bytes"] != right["address"] - left["address"]):
        return None
    consumer_events = set(pattern["consumers"])
    consumers = [row["event"] for row in pattern.get("evidence", ()) if row["event"] in consumer_events]
    if not consumers:
        return None
    return {
        "buffer": pattern["buffer"], "rows": [left["rows"], right["rows"]],
        "row_bytes": width, "stride_bytes": stride, "step_bytes": pattern["window_step_bytes"],
        "overlap_rows": len(shared), "overlap_bytes": width * len(shared),
        "first_overlapping_row": shared[0][1:], "last_overlapping_row": shared[-1][1:],
        "supporting_pairs": pattern["supporting_pairs"], "loads": pattern["loads"], "consumers": consumers[:2],
    }


def _rolling_examples(patterns):
    examples = {}
    for pattern in patterns:
        if row := _rolling_evidence(pattern):
            key = row["buffer"], tuple(row["rows"])
            rank = row["overlap_bytes"], row["supporting_pairs"]
            if key not in examples or rank > examples[key][0]:
                examples[key] = rank, row
    return [row for _, row in sorted(examples.values(), key=lambda item: item[0], reverse=True)[:2]]


def compare(candidate, expert):
    """Align optimization evidence by named logical buffer ranges and transfer configuration."""
    return compare_observations(analyze(candidate), analyze(expert))


def compare_observations(a, b):
    """Compare computed observations, including those prepared for a pinned expert."""
    opportunities = []
    hints = []
    expert_copies = defaultdict(list)
    for observed in b["observations"]:
        if observed["kind"] in ("retained_copy", "multi_block_transfer", "multi_block_subsection") and observed["logical_ranges"]:
            relation = "multi_block_transfer" if observed["kind"] == "multi_block_subsection" else observed["kind"]
            key = tuple(tuple(span) for span in observed["logical_ranges"])
            expert_copies[relation, key].append(observed)
    same_target = bool(a["target"]["spec_sha256"] and a["target"].get("facts_sha256")
                       and a["target"].get("binding_sha256") and a["target"] == b["target"])
    spatial_patterns = [row for row in b["observations"] if row["kind"] == "spatial_staging"]
    for proposed in a["observations"]:
        relation = {"repeated_copy": "retained_copy", "adjacent_transfers": "multi_block_transfer"}.get(proposed["kind"])
        if not same_target or relation is None or not proposed["logical_ranges"]:
            continue
        for observed in expert_copies[relation, tuple(tuple(span) for span in proposed["logical_ranges"])]:
            if proposed["configuration"] != observed["configuration"]:
                continue
            group = relation == "multi_block_transfer"
            matches = _group_matches(proposed, observed) if group else (
                proposed.get("host_layout") == observed.get("host_layout")
                and [r["columns"] for r in proposed["local"]] == [r["columns"] for r in observed["local"]]
                and observed["consumer_count"] >= proposed["consumer_count"])
            if matches:
                obligations = (proposed["requires"] if group else [
                    "legal residency and completion", "omitted transfers have no required effects",
                ])
                opportunities.append({
                    "kind": "group_transfers" if group else "reuse_operand",
                    "candidate_loads": proposed["loads"], "expert_loads": observed["loads"],
                    "logical_ranges": proposed["logical_ranges"],
                    "requested_bytes": _sum_lengths(proposed["host_ranges"]),
                    "status": "proposal" if a["path"]["complete"] and b["path"]["complete"] else "partial_observation",
                    "requires": ["same computation and numerical policy", *obligations, "tests and paired timing"],
                })
                break
    for proposed in a["observations"]:
        if not same_target or proposed["kind"] != "sliding_window_reload":
            continue
        for observed in spatial_patterns:
            if _spatial_matches(proposed, observed):
                opportunities.append({
                    "kind": "inspect_rolling_window", "candidate_loads": proposed["loads"],
                    "expert_loads": observed["loads"], "logical_ranges": proposed["shared_logical_ranges"],
                    "status": "hypothesis",
                    "requires": ["same logical computation and numerical contract", *proposed["requires"],
                                 "confirm the expert and candidate windows have matching consumers",
                                 "tests and paired timing"],
                })
                break
    if same_target:
        rolling = _rolling_examples(spatial_patterns)
        for observed_kind, family, candidate_kinds in (
            ("retained_copy", "resident_operand", {"repeated_copy", "retained_copy"}),
            ("multi_block_transfer", "grouped_transfer", {"adjacent_transfers", "multi_block_transfer"}),
            ("spatial_staging", "rolling_window", {"sliding_window_reload", "spatial_staging"}),
        ):
            expert = next((row for row in b["observations"] if row["kind"] == observed_kind), None)
            if expert is None or (family == "rolling_window" and not rolling):
                continue
            candidate = next((row for row in a["observations"] if row["kind"] in candidate_kinds), None)
            hints.append({"family": family, "expert_kind": observed_kind, "expert_loads": expert["loads"],
                          "candidate_kind": candidate["kind"] if candidate else None,
                          "candidate_loads": candidate["loads"] if candidate else [],
                          "requires": ["identify the candidate's producer and consumers in placed MLIR",
                                       "recheck types, access geometry, storage, and completion on the candidate",
                                       "verify a legal implementation with independent outputs and paired timing"]})
            if family == "rolling_window":
                hints[-1].update(expert_loads=rolling[0]["loads"], examples=rolling)
    return {"schema": "merlin.cca_analysis", "candidate": a, "expert": b,
            "same_target": same_target, "opportunities": opportunities, "compiler_hints": hints}
