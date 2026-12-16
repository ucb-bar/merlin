"""Recover candidate compiler optimizations from declared effects on lifted paths."""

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

    def overlaps_host(self, ranges):
        return any(_overlaps(a, b) for a in self.host_ranges for b in ranges)

    def supplies(self, read):
        return any(write["memory"] == read["memory"] and write["rows"][0] <= read["rows"][0]
                   and read["rows"][1] <= write["rows"][1] and read["columns"] <= write["columns"]
                   for write in self.regions)

    def same_copy(self, other):
        return (self.regions == other.regions and self.host_ranges == other.host_ranges
                and self.configuration == other.configuration)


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
    return (a["rows"] == ra["rows"][1] - ra["rows"][0] and b["rows"] == rb["rows"][1] - rb["rows"][0]
            and not a.get("repeat") and not b.get("repeat")
            and ra["memory"] == rb["memory"] and ra["rows"][1] <= rb["rows"][0]
            and a["rows"] == b["rows"] and a["row_stride"] == b["row_stride"]
            and a["row_stride"] >= a["row_bytes"] + b["row_bytes"]
            and a["address"] + a["row_bytes"] == b["address"])


def _relative_blocks(regions):
    origin = regions[0]["rows"][0]
    return [(r["rows"][0] - origin, r["rows"][1] - origin, r["columns"]) for r in regions]


def _group_matches(pair, wide):
    a, b = pair["host_views"]
    view, = wide["host_views"]
    return (not view.get("repeat") and view["rows"] == a["rows"] and view["row_stride"] == a["row_stride"]
            and view["row_bytes"] == a["row_bytes"] + b["row_bytes"]
            and pair["local"][0]["memory"] == wide["local"][0]["memory"]
            and _relative_blocks(pair["local"]) == _relative_blocks(wide["local"]))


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
            "local": first.regions, "host_ranges": first.host_ranges,
            "logical_ranges": _named_ranges(first.host_ranges, buffers), "configuration": first.configuration}


def _grouped_copy_sections(copy, buffers):
    if len(copy.regions) <= 1 or len(copy.host_views) != 1 or not copy.consumers:
        return
    view, = copy.host_views
    columns = [region["columns"] for region in copy.regions]
    width, row_bytes = sum(columns), view["row_bytes"]
    if not (width > 0 and row_bytes % width == 0 and not view.get("repeat") and view["row_stride"] >= row_bytes):
        return
    base = _observation("multi_block_transfer", [copy], buffers)
    yield base | {"host_views": copy.host_views, "requested_bytes": _sum_lengths(copy.host_ranges)}
    if len(columns) == 2:
        return
    size = row_bytes // width
    first = view["address"]
    for index, column in enumerate(columns[:-1]):
        regions = copy.regions[index:index + 2]
        length = size * (column + columns[index + 1])
        ranges = _merge((first + row * view["row_stride"], first + row * view["row_stride"] + length)
                        for row in range(view["rows"]))
        yield base | {
            "kind": "multi_block_subsection", "local": regions, "host_ranges": ranges,
            "logical_ranges": _named_ranges(ranges, buffers),
            "host_views": (view | {"address": first, "row_bytes": length},),
        }
        first += size * column


def analyze(lifted):
    """Find retained tiles and repeated copies on this path, with unresolved effects visible."""
    events = lifted["events"]
    buffers = lifted["program"].get("buffers", {})
    complete = _complete(lifted) and not lifted["status"].get("truncated") and len(events) == lifted["status"]["commands"]
    assumptions = lifted["status"].get("assumptions", [])
    status = {"complete": complete, "stop": lifted["status"]["reason"], "assumptions": assumptions}
    target = lifted["target"]
    result = {"program_sha256": lifted["program"]["sha256"], "target": {
        "spec_sha256": (target.get("spec") or {}).get("sha256"), **target.get("effect_identity", {}),
    }, "path": status, "observations": [], "barriers": []}
    if not any("effects" in event for event in events):
        result["reason"] = "lift has no declared command effects"
        return result
    live, observed, repeats, barriers = {}, [], [], result["barriers"]
    adjacent = []
    row_owners = defaultdict(set)

    def row_keys(regions):
        return ((r["memory"], i) for r in regions for i in range(*r["rows"]))

    def invalidate(seqs):
        for seq in seqs:
            for key in set(row_keys(live.pop(seq).regions)):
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
        for producer in sorted(owners(effects["local_reads"])):
            copy = live[producer]
            if any(copy.supplies(read) for read in effects["local_reads"]):
                copy.consumers.append(seq)
        if ranges := host_writes.get("ranges"):
            invalidate([copy.event for copy in live.values() if copy.overlaps_host(ranges)])
        overwritten = [live[i] for i in sorted(owners(effects["local_writes"]))]
        invalidate([copy.event for copy in overwritten])
        if transfer := effects.get("copy"):
            copy = Copy(seq, tuple(effects["local_writes"]), tuple(tuple(r) for r in transfer["host_ranges"]),
                        transfer["configuration"], tuple(event.get("reads", {}).get("regions", ())))
            if (observed and observed[-1].event == seq - 1 and not event.get("host_writes_since_previous")
                    and _adjacent(observed[-1], copy)):
                adjacent.append((observed[-1], copy))
            repeats.extend((old, copy) for old in overwritten if old.same_copy(copy))
            live[seq] = copy
            for key in row_keys(copy.regions):
                row_owners[key].add(seq)
            observed.append(copy)
    observations = result["observations"]
    observations.extend(_observation("retained_copy", [copy], buffers) for copy in observed if len(copy.consumers) > 1)
    observations.extend(_observation("repeated_copy", pair, buffers) for pair in repeats
                        if all(copy.consumers for copy in pair))
    observations.extend(section for copy in observed for section in _grouped_copy_sections(copy, buffers))
    for a, b in adjacent:
        if a.consumers and b.consumers:
            ranges = _merge(a.host_ranges + b.host_ranges)
            observations.append(_observation("adjacent_transfers", [a, b], buffers) | {
                "host_ranges": ranges, "logical_ranges": _named_ranges(ranges, buffers),
                "local": a.regions + b.regions, "host_views": a.host_views + b.host_views,
                "status": "opportunity",
                "requires": ["one supported grouped request covers the same local destinations and host byte ranges",
                             "compatible alignment and transfer limits", "legal issue and completion order"],
            })
    # Keep source references independently of layout and toolchain addresses.
    sites = {site["pc"]: site for site in lifted["sites"]}
    event_map = {event["seq"]: event for event in events}
    for observation in observations:
        observation["evidence"] = []
        consumers = observation["consumers"]
        observation["evidence_is_excerpt"] = len(consumers) > 4
        sample = consumers if len(consumers) <= 4 else consumers[:2] + consumers[-2:]
        for seq in sorted(set(observation["loads"] + sample)):
            event = event_map[seq]
            site = sites[event["pc"]]
            observation["evidence"].append({"event": seq, "pc": event["pc"], "command": event["name"],
                                            "source": site.get("source"), "loops": site.get("loops", []),
                                            "operand_writes": {name: operand["write"]
                                                               for name, operand in event["operands"].items()}})
    return result


def compare(candidate, expert):
    """Align optimization evidence by named logical buffer ranges and transfer configuration."""
    return compare_observations(analyze(candidate), analyze(expert))


def compare_observations(a, b):
    """Compare computed observations, including those prepared for a pinned expert."""
    opportunities = []
    expert_copies = defaultdict(list)
    for observed in b["observations"]:
        if observed["kind"] in ("retained_copy", "multi_block_transfer", "multi_block_subsection") and observed["logical_ranges"]:
            relation = "multi_block_transfer" if observed["kind"] == "multi_block_subsection" else observed["kind"]
            key = tuple(tuple(span) for span in observed["logical_ranges"])
            expert_copies[relation, key].append(observed)
    same_target = bool(a["target"]["spec_sha256"] and a["target"].get("facts_sha256")
                       and a["target"].get("binding_sha256") and a["target"] == b["target"])
    for proposed in a["observations"]:
        relation = {"repeated_copy": "retained_copy", "adjacent_transfers": "multi_block_transfer"}.get(proposed["kind"])
        if not same_target or relation is None or not proposed["logical_ranges"]:
            continue
        for observed in expert_copies[relation, tuple(tuple(span) for span in proposed["logical_ranges"])]:
            if proposed["configuration"] != observed["configuration"]:
                continue
            group = relation == "multi_block_transfer"
            matches = _group_matches(proposed, observed) if group else (
                [r["columns"] for r in proposed["local"]] == [r["columns"] for r in observed["local"]]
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
    return {"schema": "merlin.cca_analysis", "candidate": a, "expert": b,
            "same_target": same_target, "opportunities": opportunities}
