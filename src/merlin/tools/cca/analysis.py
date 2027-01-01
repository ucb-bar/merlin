"""Recover candidate compiler optimizations from declared effects on lifted paths."""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from merlin.common.digest import canonical_sha256
from merlin.tools.cca import schedule
from merlin.tools.cca.comparison import _complete
from merlin.tools.cca.effects import _merge
from merlin.tools.cca.workloads import block_scaled as block_declaration
from merlin.tools.cca.workloads import check_contract as check_contract  # noqa: PLC0414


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
        for a, b in itertools.pairwise(ordered):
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


def _effect_profile(events, sites, buffers):
    """Report command requests and known footprints in logical buffer coordinates."""
    movement = {side: {"modeled_requests": 0, "unresolved_requests": 0, "unattributed_bytes": 0,
                       "by_buffer": {}} for side in ("read", "write")}
    layout = defaultdict(set)
    first_interval = defaultdict(dict)
    roles = Counter()
    for event in events:
        role = sites[event["pc"]].get("role") or "unbound"
        roles[role] += 1
        for side, footprint in (("read", event.get("reads")),
                                ("write", event.get("effects", {}).get("host_writes"))):
            summary = movement[side]
            if footprint is None:
                summary["unresolved_requests"] += int(role == ("load" if side == "read" else "store"))
                continue
            if "ranges" not in footprint or footprint.get("relative_to"):
                summary["unresolved_requests"] += 1
                continue
            ranges = footprint["ranges"]
            if not ranges:
                continue
            summary["modeled_requests"] += 1
            names = set()
            for lo, hi in ranges:
                logical = _named_ranges([(lo, hi)], buffers)
                if not logical:
                    summary["unattributed_bytes"] += hi - lo
                    continue
                (name, start, end), = logical
                names.add(name)
                row = summary["by_buffer"].setdefault(name, {"requests": 0, "footprint_bytes": 0})
                row["footprint_bytes"] += end - start
                interval = start, end
                if side == "read" and "repeated_interval" not in row:
                    first = first_interval[name].setdefault(interval, event["seq"])
                    if first != event["seq"]:
                        row["repeated_interval"] = {"range": list(interval), "requests": [first, event["seq"]]}
                        del first_interval[name]
                layout[side, name].add(interval)
            for name in names:
                summary["by_buffer"][name]["requests"] += 1
    for (side, name), ranges in layout.items():
        row = movement[side]["by_buffer"][name]
        union = _merge(ranges)
        row["unique_bytes"] = _sum_lengths(union)
        row["unique_ranges_sha256"] = canonical_sha256(union)
        row["repeated_footprint_bytes"] = row["footprint_bytes"] - row["unique_bytes"]
    return {"events": len(events), "roles": dict(roles), "host_footprints": movement}


def project_contract(lifted, result, contract, *, widths=None):
    from .inverse import layouts, products

    report = result["schedule"]
    report["layouts"] = list(layouts(lifted, contract, widths=widths))
    if spatial := products(lifted, contract, result["path"]):
        report["spatial"] = spatial


def _controller_evidence(lifted, result):
    """Preserve conditional stage links once per controller, outside the dynamic issue stream."""
    launches = result["hardware_loop_launches"]
    spec = lifted["target"].get("spec") or {}
    forms = spec.get("semantics", {}).get("instructions", {})
    owners = defaultdict(list)
    for key, form in forms.items():
        if "expansion" in form:
            owners[form["storage"]["command"]].append(key)
    equations = {}
    for loop in lifted.get("hardware_loops", ()):
        launch = {key: loop[key] for key in (
            "event", "pc", "command", "slot", "configured_by", "shape", "flags", "unknown", "unrolls_to", "derived_from",
        )}
        launch["internal_effect_scope"] = "derived from the binding; not observed as hardware command retirement"
        launches.append(launch)
        for key in ("reduction", "product_sequence", "rotation"):
            if key in loop:
                launch[key] = loop[key]
        candidates = owners[loop["command"]]
        if len(candidates) != 1:
            continue
        key, = candidates
        launch["controller_form"] = key
        if key in equations:
            continue
        expansion = forms[key]["expansion"]
        children = {child for stage in expansion["stages"].values() for child in stage["forms"]}
        equations[key] = {**expansion, "children": {
            child: {k: forms[child][k] for k in ("equations", "numerical_candidates", "persistent_reads", "issue_effect", "reduction_modes")
                    if k in forms[child]}
            for child in sorted(children)
        }}
    if equations:
        result["controller_equations"] = equations


def analyze(lifted, *, schedule_only=False):
    """Find retained tiles and repeated copies on this path, with unresolved effects visible."""
    events = lifted["events"]
    buffers = lifted["program"].get("buffers", {})
    complete = _complete(lifted) and not lifted["status"].get("truncated") and len(events) == lifted["status"]["commands"]
    assumptions = lifted["status"].get("assumptions", [])
    status = {"complete": complete, "stop": lifted["status"]["reason"], "assumptions": assumptions}
    if cursors := lifted["program"].get("write_cursors_at_origin"):
        status["write_cursors_at_origin"] = cursors
    if assumptions:
        status["basis"] = "conditional_path"
    elif lifted["status"].get("skipped_calls") or lifted["status"].get("external_calls"):
        status["basis"] = "path_with_summarized_calls"
    else:
        status["basis"] = "scalar_interpretation"
    if derived := lifted["status"].get("derived_branches"):
        status["derived_branches"] = derived
    target = lifted["target"]
    result = {"program_sha256": lifted["program"]["sha256"], "target": {
        "spec_sha256": (target.get("spec") or {}).get("sha256"), **target.get("effect_identity", {}),
    }, "path": status, "observations": [], "barriers": [],
        "hardware_loop_launches": []}
    _controller_evidence(lifted, result)
    if "bank_timing" in lifted:
        result["bank_timing"] = lifted["bank_timing"]
    if sources := target.get("effect_sources"):
        result["effect_sources"] = sources
    sites = {site["pc"]: site for site in lifted["sites"]}
    result["effect_profile"] = _effect_profile(events, sites, buffers)
    compiler = lifted.get("compiler")
    compiler_sites = {}
    if compiler:
        if block_declaration(compiler.get("contract")):
            raise ValueError("block-scaled declarations cannot establish a checked compiler schedule")
        result["compiler"] = {key: value for key, value in compiler.items() if key != "events"}
        compiler_sites = {row["event"]: {"isa_op": row["isa_op"], "compiler_tensors": row["tensors"],
                                         **({"physical_op": row["physical_op"]} if "physical_op" in row else {})}
                          for row in compiler["events"]}
    from . import block_scaled, registers

    spec = target.get("spec") or {}
    if "register_storage" in spec:
        result["register_dependencies"] = registers.register_dependencies(lifted)
    if graph := block_scaled.analyze(lifted):
        result["block_scaled"] = graph
    if not any("effects" in event for event in events):
        result["schedule"] = schedule.project(lifted, sites, result, [])
        result["reason"] = "lift has no declared command effects"
        return result
    live, observed, repeats, barriers = {}, [], [], result["barriers"]
    adjacent, sliding = [], []
    # A transfer can keep writing after its copy ceases to be usable as evidence.
    pending_transfers = defaultdict(list)
    # A tagged store can still be reading its source after its command issued.
    drains = defaultdict(list)
    stores = {}
    replaced = {}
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
        invalidate(owners(event.get("local_writes_since_previous", ())))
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
            for key in ("unmodeled_register_files", "missing_storage_facts"):
                if missing := effects.get(key):
                    barrier[key] = missing
            barriers.append(barrier)
            continue
        if (channel := effects.get("completes")) is not None:
            for issued, _ in drains.pop(channel, ()):
                stores[issued]["completion"] = seq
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
        written_rows = set(row_keys(effects["local_writes"])) if pending_transfers or drains else set()
        for channel, outstanding in drains.items():
            for issued, sources in outstanding:
                if not written_rows.isdisjoint(row_keys(sources)):
                    barriers.append({"event": seq, "pc": event["pc"], "reader": issued, "channel": channel,
                                     "reason": "local overwrite before outgoing transfer completion"})
        if (channel := effects.get("issues")) is not None and effects["local_reads"]:
            stores[seq] = {"event": seq, "channel": channel, "completion": None}
            drains[channel].append((seq, effects["local_reads"]))
        for old in overwritten:
            if old.completion is not None and not old.consumers:
                replaced[old.event] = seq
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
                    and not event.get("local_writes_since_previous")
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
    if pending_transfers or stores or any(copy.channel is not None for copy in observed):
        result["transfer_history"] = {
            "scope": "local row ownership in observed issue order",
            "loads": [
                {"event": copy.event, "channel": copy.channel, "completion": copy.completion,
                 "host_ranges": copy.host_ranges, "logical_ranges": _named_ranges(copy.host_ranges, buffers),
                 "consumers": copy.consumers,
                 **({"overwritten_before_bound_read": replaced[copy.event]} if copy.event in replaced else {})}
                for copy in observed if copy.channel is not None
            ],
            "stores": list(stores.values()),
            "pending_loads": sorted(copy.event for group in pending_transfers.values() for copy in group),
            "pending_stores": sorted(issued for group in drains.values() for issued, _ in group),
        }
    result["schedule"] = schedule.project(lifted, sites, result, observed)
    if schedule_only:
        return result
    project_contract(lifted, result, (compiler or {}).get("contract"))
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
                                                               for name, operand in event["operands"].items()},
                                            **compiler_sites.get(seq, {})})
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
            or any(b[1] - a[1] != stride for a, b in itertools.pairwise(shared))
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


def _extra_operand_reads(candidate, expert, contract):
    """Compare exact logical input coverage without requiring equal transfer shapes or local addresses."""
    if contract["operation"] != "matmul":
        return []
    records = (candidate, expert)
    if any(not row["path"]["complete"] or row["path"].get("assumptions")
           or row["path"].get("basis") == "path_with_summarized_calls" for row in records):
        return []
    a, b = (row.get("effect_profile", {}).get("host_footprints", {}).get("read", {}) for row in records)
    if not a or not b or any(view["unresolved_requests"] or view["unattributed_bytes"] for view in (a, b)):
        return []
    result = []
    for operand, tensor in zip(("lhs", "rhs"), contract["tensors"][:2], strict=True):
        name = tensor["name"]
        left, right = (view["by_buffer"].get(name, {}) for view in (a, b))
        if (tensor["access"] != "read" or not left.get("unique_ranges_sha256")
                or left["unique_ranges_sha256"] != right.get("unique_ranges_sha256")
                or left["footprint_bytes"] <= right["footprint_bytes"]):
            continue
        result.append({"family": "operand_residency", "buffer": name, "operand": operand, "unique_bytes": left["unique_bytes"],
                       "extra_footprint_bytes": left["footprint_bytes"] - right["footprint_bytes"],
                       "scope": "declared_host_read_footprints",
                       "unresolved_effects": {"candidate": len(candidate["barriers"]), "expert": len(expert["barriers"])},
                       "candidate": left, "expert": right,
                       "requires": ["check whether the candidate can keep the operand live across consumers",
                                    "prove capacity, indexing and completion before altering the schedule",
                                    "compare exact outputs and matched complete-call timing"]})
    return result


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
        for observed_kind, family, opportunity_kind, candidate_kinds in (
            ("retained_copy", "resident_operand", "reuse_operand", {"repeated_copy", "retained_copy"}),
            ("multi_block_transfer", "grouped_transfer", "group_transfers", {"adjacent_transfers", "multi_block_transfer"}),
            ("spatial_staging", "rolling_window", "inspect_rolling_window", {"sliding_window_reload", "spatial_staging"}),
        ):
            expert = next((row for row in b["observations"] if row["kind"] == observed_kind), None)
            if expert is None or (family == "rolling_window" and not rolling):
                continue
            candidate = next((row for row in a["observations"] if row["kind"] in candidate_kinds), None)
            if candidate and candidate["kind"] == observed_kind and a.get("compiler") and b.get("compiler") and not any(
                    row["kind"] == opportunity_kind for row in opportunities):
                continue
            hints.append({"family": family, "expert_kind": observed_kind, "expert_loads": expert["loads"],
                          "candidate_kind": candidate["kind"] if candidate else None,
                          "candidate_loads": candidate["loads"] if candidate else [],
                          "relation": "expert_observation",
                          "requires": ["identify the candidate's producer and consumers in placed MLIR",
                                       "recheck types, access geometry, storage, and completion on the candidate",
                                       "verify a legal implementation with independent outputs and paired timing"]})
            if family == "rolling_window":
                hints[-1].update(expert_loads=rolling[0]["loads"], examples=rolling)
            if match := next((row for row in opportunities if row["kind"] == opportunity_kind), None):
                hints[-1].update(candidate_loads=match["candidate_loads"], expert_loads=match["expert_loads"],
                                 candidate_kind=next(row["kind"] for row in a["observations"]
                                                     if row["kind"] in candidate_kinds
                                                     and row["loads"] == match["candidate_loads"]),
                                 relation="matching_effect_witness", logical_ranges=match["logical_ranges"])
    contracts = [report.get("compiler", {}).get("contract") or report.get("catalog_contract")
                 or report.get("declared_contract") for report in (a, b)]
    differences = [] if None in contracts else sorted(
        key for key in contracts[0].keys() | contracts[1].keys() if contracts[0].get(key) != contracts[1].get(key)
    )
    if differences or None in contracts:
        comparison = "different_workload_contracts" if differences else "unestablished"
        for row in opportunities:
            if row["status"] == "proposal":
                row["status"] = "hypothesis"
    else:
        checked = all(side.get("compiler", {}).get("contract") for side in (a, b))
        comparison = "matching_checked_schedules" if checked else "matching_declared_workloads"
    specific = {}
    if same_target:
        from . import block_scaled, registers

        if comparison == "matching_checked_schedules" and contracts[0]["operation"] == "conv2d":
            from .mixed import compare_windows

            compare_windows(a, b, specific, hints)
        if comparison == "matching_checked_schedules" and contracts[0]["operation"] == "native_graph":
            if delta := registers.compare_schedules(a, b):
                specific["dma_schedule"] = delta
                hints.append(delta)
        block_scaled.compare(a, b, hints)
    if same_target and comparison.startswith("matching") and contracts[0]["operation"] == "matmul" and all(
            side["path"]["complete"] and side["path"].get("basis") == "scalar_interpretation"
            and not side.get("effect_profile", {}).get("host_footprints", {}).get("read", {}).get(
                "unresolved_requests", 1) for side in (a, b)):
        phases = [side.get("schedule", {}).get("first_compute") for side in (a, b)]
        if all(phase and phase.get("known_bytes") for phase in phases) and phases[0]["known_bytes"] > phases[1]["known_bytes"]:
            hints.append({"family": "load_issue_order", "relation": "prefix_before_first_compute",
                          "candidate": phases[0], "expert": phases[1], "candidate_loads": [], "expert_loads": [],
                          "requires": ["check the source and destination of each moved load",
                                       "replay all dependencies and compare whole-call timing"]})
        hints.extend(schedule.mechanisms(a,b,contracts[0]))
    identity_gaps = [name for name in ("spec_sha256", "facts_sha256", "binding_sha256")
                     if not a["target"].get(name) or a["target"].get(name) != b["target"].get(name)]
    return {"schema": "merlin.cca_analysis", "candidate": a, "expert": b, "contract_comparison": comparison,
            **specific, "contract_differences": differences, "schedule_comparison": schedule.compare(a, b),
            "target_identity_gaps": identity_gaps,
            "extra_operand_reads": _extra_operand_reads(a, b, contracts[0]) if (
                same_target and comparison.startswith("matching")
            ) else [],
            "same_target": same_target, "opportunities": opportunities, "compiler_hints": hints}


def attach_library_routes(result):
    """Point from observed mechanisms to maintained transformations and their admission checks."""
    from merlin.library import catalog, observation_routes

    entries = catalog()
    routes = observation_routes(entries)
    compiler = result["candidate"].get("compiler")
    for row in result.get("extra_operand_reads", ()):
        for key in routes.get(row["family"], ()):
            entry = entries[key]
            row["library_route"] = {key: entry[key] for key in ("id", "when", "checker", "test")} | {
                "status": "check_admission", "probe": entry["cca"]["probe"],
            }
    for hint in result.get("compiler_hints", ()):
        hint["library_routes"] = []
        for id_ in routes.get(hint["family"], ()):
            op = (compiler or {}).get("contract", {}).get("operation")
            if id_.startswith("dense.") and op not in (None, "matmul"):
                continue
            if id_ == "dense.stage_weights":
                tensors = (compiler or {}).get("contract", {}).get("tensors", [])
                if (len(tensors) < 2 or hint["buffer"] != tensors[1]["name"]
                        or hint["candidate"]["band_sequence"]["changes"] >= hint["expert"]["band_sequence"]["changes"]):
                    continue
            if id_ not in entries:
                continue
            entry = entries[id_]
            # An observed effect can motivate a library check even across shapes and targets.
            route = {key: entry[key] for key in ("id", "when", "checker", "test")}
            route["status"] = "check_admission"
            route["probe"] = entry["cca"]["probe"]
            if compiler and entry.get("level") == "commands":
                matched = [row for row in compiler["passes"]
                           if row.get("declared_library") == id_
                           or row.get("declared_derivative", {}).get("entry") == id_]
                route["candidate_pass_evidence"] = [
                    {"pass": row["pass"], "changed_selected_commands": row["changed_selected_commands"]}
                    for row in matched
                ]
            hint["library_routes"].append(route)
