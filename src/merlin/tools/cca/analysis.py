"""Recover candidate compiler optimizations from declared effects on lifted paths."""

from collections import defaultdict
from dataclasses import dataclass, field

from merlin.tools.cca.comparison import _complete


@dataclass
class Copy:
    event: int
    regions: tuple[dict, ...]
    host_ranges: tuple
    configuration: dict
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
            "consumers": [event for copy in copies for event in copy.consumers],
            "local": first.regions, "host_ranges": first.host_ranges,
            "logical_ranges": _named_ranges(first.host_ranges, buffers), "configuration": first.configuration}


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
                        transfer["configuration"])
            repeats.extend((old, copy) for old in overwritten if old.same_copy(copy))
            live[seq] = copy
            for key in row_keys(copy.regions):
                row_owners[key].add(seq)
            observed.append(copy)
    observations = result["observations"]
    observations.extend(_observation("retained_copy", [copy], buffers) for copy in observed if len(copy.consumers) > 1)
    observations.extend(_observation("repeated_copy", pair, buffers) for pair in repeats
                        if all(copy.consumers for copy in pair))
    # Keep source references independently of layout and toolchain addresses.
    sites = {site["pc"]: site for site in lifted["sites"]}
    event_map = {event["seq"]: event for event in events}
    for observation in observations:
        observation["evidence"] = []
        for seq in sorted(set(observation["loads"] + observation["consumers"])):
            event = event_map[seq]
            site = sites[event["pc"]]
            observation["evidence"].append({"event": seq, "pc": event["pc"], "command": event["name"],
                                            "source": site.get("source"), "loops": site.get("loops", []),
                                            "operand_writes": {name: operand["write"]
                                                               for name, operand in event["operands"].items()}})
    return result


def compare(candidate, expert):
    """Align optimization evidence by named logical buffer ranges and transfer configuration."""
    a, b = analyze(candidate), analyze(expert)
    opportunities = []
    expert_copies = defaultdict(list)
    for observed in b["observations"]:
        if observed["kind"] == "retained_copy" and observed["logical_ranges"]:
            expert_copies[observed["logical_ranges"]].append(observed)
    same_target = bool(a["target"]["spec_sha256"] and a["target"].get("facts_sha256")
                       and a["target"].get("binding_sha256") and a["target"] == b["target"])
    for proposed in a["observations"]:
        if not same_target or proposed["kind"] != "repeated_copy" or not proposed["logical_ranges"]:
            continue
        for observed in expert_copies[proposed["logical_ranges"]]:
            if (proposed["configuration"] == observed["configuration"]
                    and [r["columns"] for r in proposed["local"]] == [r["columns"] for r in observed["local"]]
                    and len(observed["consumers"]) >= len(proposed["consumers"])):
                opportunities.append({
                    "kind": "reuse_operand",
                    "candidate_loads": proposed["loads"], "expert_loads": observed["loads"],
                    "logical_ranges": proposed["logical_ranges"],
                    "requested_bytes_per_copy": _sum_lengths(proposed["host_ranges"]),
                    "status": "proposal" if a["path"]["complete"] and b["path"]["complete"] else "partial_observation",
                    "requires": ["same computation and numerical policy", "legal residency and completion",
                                 "omitted transfers have no required effects", "tests and paired timing"],
                })
                break
    return {"schema": "merlin.cca_analysis", "candidate": a, "expert": b,
            "same_target": same_target, "opportunities": opportunities}
