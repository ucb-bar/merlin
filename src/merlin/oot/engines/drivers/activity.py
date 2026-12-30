"""Projection of one Annotated Spike counter window into compiler feedback.

Resource reservations, in-flight lifetimes and executed MACs have different
denominators. Preserve all three. Never add overlapping activity intervals.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from merlin.compiler.semantic.work import selected_readouts, static_contractions


def _count(value):
    return type(value) is int and value >= 0


def _movement(counters):
    """Command classes and requested payloads measured in the same window.

    A zero fill may count as a load but reads no host bytes. The exact
    distribution and repeated addresses require checked command replay.
    """
    out = {}
    for short, key in (("loads", "class.load"), ("fences", "fences"),
                       ("zero_rows", "posted.zero_row_requests"),
                       ("read_admission_wait_cycles", "posted.mshr_admission.device_read.wait_cycles"),
                       ("fence_wait_cycles", "posted.modeled_target_fence_wait_cycles")):
        value = counters.get("target." + key)
        if _count(value):
            out[short] = value
    stores = [v for k, v in counters.items()
              if k.startswith(("target.class.store", "target.class.pool_store"))]
    if stores and all(map(_count, stores)):
        out["stores"] = sum(stores)
    for direction, command in (("read", "load"), ("write", "store")):
        count = out.get(command + "s")
        size = counters.get(f"target.requested_{direction}_bytes")
        if count and _count(size):
            out[f"bytes_per_{command}"] = size / count
    requested = counters.get("target.requested_read_bytes")
    transferred = counters.get("device.requested_read_bytes")
    if _count(requested) and requested and _count(transferred):
        out["device_read_per_requested_byte"] = transferred / requested
    return out


def _ratio(value, total):
    return value / total if value is not None and total else None


def _scope(report, key, cycles):
    activity = report.get(key) or {}
    if activity.get("complete") is not True or activity.get("unit") != "model_cycles":
        return None
    begin, end = activity.get("begin_cycle"), activity.get("end_cycle")
    if not (_count(begin) and _count(end) and end - begin == cycles):
        return None
    for field in ("model_sha256", "scope_sha256", "elf_sha256", "scope_binding_sha256"):
        if not report.get(field) or activity.get(field) != report[field]:
            return None
    return activity


def _units(scope, cycles, *, actors=False):
    key = "actors" if actors else "resources"
    work = "resident_unit_cycles" if actors else "busy_unit_cycles"
    units, ids = {}, {}
    for row in scope[key]:
        name = row["name"]
        if actors and row.get("availability") != "modeled":
            continue
        active, busy, width = row["active_cycles"], row[work], row.get("capacity")
        identity = name if actors else row["resource_id"]
        if (
            not _count(active)
            or not _count(busy)
            or active > cycles
            or active > busy
            or name in units
            or identity in ids
            or not active
            and busy
        ):
            raise ValueError("inconsistent activity counters")
        if width is None and not actors:
            raise ValueError("missing capacity")
        if width is not None and (
            not _count(width) or not width or busy > active * width
        ):
            raise ValueError("inconsistent resource capacity")
        ids[identity] = name
        units[name] = {
            "active_cycles": active,
            "active_fraction": active / cycles,
            work: busy,
            "capacity": width,
            "utilization": busy / (cycles * width) if width else None,
        }
        for counter in (
            "peak_units",
            "starts_in_scope",
            "queued_entry_cycles",
            "queue_active_cycles",
            "peak_queue_entries",
            "peak_active_units",
        ):
            if counter in row:
                units[name][counter] = row[counter]
    overlaps = []
    for row in scope.get("overlaps", ()):
        left, right = ids[row["left"]], ids[row["right"]]
        a, b = units[left]["active_cycles"], units[right]["active_cycles"]
        both = row["active_cycles"]
        if not _count(both) or both > min(a, b) or a + b - both > cycles:
            raise ValueError("invalid overlap")
        overlaps.append(
            dict(left=left, right=right, both_cycles=both, either_cycles=a + b - both)
        )
    if not units:
        raise ValueError("missing unit counters")
    return units, overlaps


def _groups(units, cycles):
    """Capacity-weighted reservation and bounds on any unit active in a domain."""
    groups = {}
    for name, row in units.items():
        domain = name.partition(".")[0]
        for group in (domain, "all"):
            entry = groups.setdefault(
                group,
                dict(capacity=0, busy_unit_cycles=0, active_lower=0, active_upper=0),
            )
            entry["capacity"] += row["capacity"]
            entry["busy_unit_cycles"] += row["busy_unit_cycles"]
            entry["active_lower"] = max(entry["active_lower"], row["active_cycles"])
            entry["active_upper"] = min(
                cycles, entry["active_upper"] + row["active_cycles"]
            )
    for entry in groups.values():
        entry["reservation_fraction"] = entry["busy_unit_cycles"] / (
            cycles * entry["capacity"]
        )
    return groups


def _roof(counts, model, cycles, macs):
    """Ideal overlap of independent read, write and arithmetic service.

    The inverse per-MAC service price is an asymptotic *model* rate. Neither
    array geometry alone nor the largest observed rate establishes a peak.
    """
    prices = model["target"]["prices"]
    rates = {
        price["occupancy_per_mac_cycles"]
        for op, price in prices.items()
        if counts.get("target.class." + op)
        and price.get("occupancy_per_mac_cycles", 0) > 0
    }
    if len(rates) != 1 or not _count(macs) or not macs:
        return None
    price = rates.pop()
    if type(price) not in (int, float) or not math.isfinite(price):
        return None
    peak = 1 / price
    dram = model["memory"]["dram_service"]
    if dram.get("schema") != "merlin.outer_memory_port_service":
        return None
    beat = dram["beat_bytes"]
    capacities = {r["name"]: r["capacity"] for r in model["resources"]}
    traffic, rates = {}, {}
    for direction in ("read", "write"):
        beats = counts["modeled.dram." + direction + "_beats"]
        capacity = capacities["memory.dram." + direction]
        if (
            not _count(beats)
            or not _count(capacity)
            or not capacity
            or not _count(beat)
            or not beat
        ):
            return None
        traffic[direction] = beats * beat
        rates[direction] = capacity * beat
    total = sum(traffic.values())
    if total != counts["modeled.dram_request_bytes"]:
        return None
    lower = {"compute": macs / peak, **{k: traffic[k] / rates[k] for k in rates}}
    ideal = max(lower.values())
    return {
        "macs_per_cycle": macs / cycles,
        "peak_macs_per_cycle": peak,
        "compute_utilization": macs / (peak * cycles),
        "dram_bytes_per_cycle": rates,
        "dram_bytes": traffic,
        "service_lower_bounds": lower,
        "limiting_service": max(lower, key=lower.get),
        "roof_macs_per_cycle": macs / ideal,
        "attainment": ideal / cycles,
    }


def _host_inventory(directory):
    """Inventory bufferized operations once. Dynamic frequencies remain unknown."""
    from xdsl.dialects.linalg.ops import GenericOp
    from xdsl.dialects.memref import CopyOp, MemRef
    from merlin.compiler.frontend.ir import parse

    path = directory / "compile" / "host" / "buffers.mlir"
    if not path.is_file() or path.resolve() != directory.resolve() / "compile" / "host" / "buffers.mlir":
        return None
    module = parse(path.read_text(), dialects=(MemRef,))
    loops = []
    copies = {"sites": 0, "known_payload_bytes": 0, "unknown_sizes": 0}
    for op in module.walk():
        if isinstance(op, CopyOp):
            copies["sites"] += 1
            source = op.source.type
            shape = source.get_shape()
            bits = getattr(source.element_type, "bitwidth", None)
            if not _count(bits) or not bits or bits % 8 or any(d < 0 for d in shape):
                copies["unknown_sizes"] += 1
            else:
                copies["known_payload_bytes"] += math.prod(shape) * (bits // 8)
        if not isinstance(op, GenericOp):
            continue
        shapes = [out.type.get_shape() for out in op.outputs]
        loops.append({
            "site": len(loops),
            "origin": getattr(op.attributes.get("prov.aten"), "data", None),
            "iterators": " ".join(it.data.value for it in op.iterator_types),
            "outputs": ", ".join(str(out.type) for out in op.outputs),
            "output_elements": sum(math.prod(s) for s in shapes)
            if all(d >= 0 for shape in shapes for d in shape) else None,
            "body": " ".join(inst.name for inst in op.body.block.ops),
        })
    return loops, copies


def host_loops(directory):
    """Static Linalg bodies retained for per-site inspection."""
    inventory = _host_inventory(directory)
    return inventory[0] if inventory is not None else None


def _host_contractions(directory):
    """Only expose aggregate integer fields from the host compilation receipt."""
    path = directory / "compile" / "compile.json"
    if not path.is_file() or path.resolve() != directory.resolve() / "compile" / "compile.json":
        return None
    record = json.loads(path.read_bytes())
    if record.get("schema") == "merlin.oot.compile":
        record = record.get("host_compilation", {})
    elif record.get("schema") != "merlin.runtime.host-phase.v1":
        return None
    summary = record.get("static_fp_contractions")
    if not isinstance(summary, dict):
        return None
    lanes = record.get("contraction_lanes", 1)
    fields = ("sites", "macs", "max_width", "blocked_sites", "blocked_macs")
    if not (_count(lanes) and 1 <= lanes <= 8 and all(_count(summary.get(k)) for k in fields)):
        return None
    if (not 0 < summary["max_width"] <= summary["macs"]
            or not 0 < summary["sites"] <= summary["macs"]
            or summary["blocked_sites"] > summary["sites"]
            or summary["blocked_macs"] > summary["macs"]
            or bool(summary["blocked_sites"]) != (min(lanes, summary["max_width"]) > 1)
            or bool(summary["blocked_macs"]) != bool(summary["blocked_sites"])):
        return None
    return {"lanes": lanes, **{key: summary[key] for key in fields}}


def _placement(directory):
    """Static site counts. These are not instruction counts or runtime shares."""
    path = directory / "compile" / "input.placement.json"
    if (
        not path.is_file()
        or path.is_symlink()
        or path.resolve().parent != directory.resolve() / "compile"
    ):
        return None
    data = json.loads(path.read_bytes())
    if data.get("schema") != "merlin.placement":
        return None
    sites = Counter(s["placed"] for s in data["sites"])
    if sites != data["sites_by_placement"] or not set(sites) <= {
        "host",
        *data["units"],
    }:
        return None
    return {
        "sites": dict(sites),
        **({"host_gaps": data["host_gaps"]} if data.get("host_gaps") else {}),
        **({"fusion": data["fusion"]} if data.get("fusion") else {}),
        "static_integer_macs": static_contractions(data["sites"]),
        "selected_readouts": selected_readouts(data["sites"]),
        "dispatches": data["dispatches"],
        "device_site_fraction": _ratio(
            sum(sites.values()) - sites["host"], sum(sites.values())
        ),
    }


def analyze(report, *, model_path=None, directory=None):
    cycles = report.get("estimated_cycles")
    if report.get("timing_complete") is not True or not _count(cycles) or not cycles:
        return None
    windows = report.get("counter_windows")
    if (
        not isinstance(windows, list)
        or len(windows) != 1
        or not isinstance(windows[0], dict)
    ):
        return None
    window = windows[0]
    binding = report.get("scope_binding") or {}
    if (
        report.get("execution_completed") is not True
        or window.get("estimated_cycles") != cycles
        or not _count(window.get("instructions"))
        or any(
            window.get(key) != binding.get(key) or not _count(window.get(key))
            for key in ("begin_pc", "end_pc")
        )
    ):
        return None
    counters = report.get("feature_counts", {})
    if not isinstance(counters, dict):
        return None
    result = {"schema": "merlin.model_activity.v1", "cycles": cycles, "missing": []}
    result["host_instructions"] = window["instructions"]
    for key in ("elf_sha256", "scope_sha256"):
        if report.get(key) and report[key] == binding.get(key):
            result[key] = report[key]
    start = None
    for key, group in (
        ("scoped_resource_activity", "resources"),
        ("scoped_source_actor_activity", "actors"),
    ):
        try:
            scoped = _scope(report, key, cycles)
            if not scoped:
                raise ValueError("unbound activity")
            if start is not None and scoped["begin_cycle"] != start:
                raise ValueError("counter window mismatch")
            units, pairs = _units(scoped, cycles, actors=group == "actors")
            if group == "resources":
                start = scoped["begin_cycle"]
                groups = _groups(units, cycles)
                result["groups"] = groups
                if "cpu" in groups and "accelerator" in groups:
                    host, device = groups["cpu"], groups["accelerator"]
                    result["host_device_overlap_bounds"] = {
                        "lower": max(
                            0, host["active_lower"] + device["active_lower"] - cycles
                        ),
                        "upper": min(host["active_upper"], device["active_upper"]),
                    }
            else:
                result["unavailable"] = scoped.get("not_available", [])
            result[group] = units
            result[group + "_overlap"] = pairs
        except (KeyError, ValueError, TypeError, AttributeError):
            result["missing"].append(group)
    fields = {
        "host_data": "cpu_data.requested",
        "host_fetch": "cpu_fetch.requested",
        "device": "device.requested",
        "target": "target.requested",
        "local": "target.local",
    }
    traffic = {}
    for name, prefix in fields.items():
        read, write = (counters.get(f"{prefix}_{d}_bytes") for d in ("read", "write"))
        if _count(read) and _count(write):
            traffic[name] = dict(read=read, write=write)
    useful, padded = (
        counters.get("target." + k + "_macs")
        for k in ("useful_shape", "nominal_padded")
    )
    if _count(useful):
        result.update(useful_macs=useful, macs_per_cycle=useful / cycles)
        if _count(padded) and padded >= useful:
            result.update(padded_macs=padded, shape_efficiency=_ratio(useful, padded),
                          unused_mac_slots=padded - useful)
        boundaries = {
            k: sum(d.values())
            for k, d in traffic.items()
            if k in ("device", "target", "local")
        }
        if _count(counters.get("modeled.dram_request_bytes")):
            boundaries["dram"] = counters["modeled.dram_request_bytes"]
        result["intensity_macs_per_byte"] = {
            k: _ratio(useful, b) for k, b in boundaries.items()
        }
    from .issue import device_sites, issue_cost, output_cost

    if issue := issue_cost(window["instructions"], counters, useful):
        result["issue"] = issue
    if movement := _movement(counters):
        result["movement"] = movement
    result["traffic_bytes"] = traffic
    result["wait_cycles"] = {
        k: v for k, v in counters.items() if k.endswith("wait_cycles") and _count(v)
    }
    try:
        raw = Path(model_path).read_bytes() if model_path else b""
        if raw and hashlib.sha256(raw).hexdigest() == report.get("model_sha256"):
            model = json.loads(raw)
            result["roofline"] = _roof(counters, model, cycles, useful)
            if result["roofline"]:
                from .service import streams, envelope, pressure

                result["streams"] = streams(result, model)
                result["service"] = envelope(result)
                result["peak_reservations"] = pressure(result)
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, AttributeError):
        pass
    if not result.get("roofline"):
        result["missing"].append("roofline")
    try:
        if directory:
            from xdsl.utils.exceptions import ParseError

            root = directory.resolve() / "compile"
            for key, read in (("output_cost", lambda: output_cost(root, window["instructions"], traffic)),
                              ("static_device", lambda: device_sites(root))):
                try:
                    if diagnostics := read():
                        result[key] = diagnostics
                except (ParseError, OSError, KeyError, ValueError, TypeError, AttributeError, IndexError):
                    result["missing"].append(key)
            try:
                inventory = _host_inventory(directory)
                if inventory is not None:
                    loops, copies = inventory
                    result["static_host_copies"] = copies
                    result["host_loops"] = loops
                    result["host_generic_sites"] = len(loops)
            except (ParseError, OSError, ValueError, AttributeError, TypeError):
                result["missing"].append("host_loops")
            try:
                if contractions := _host_contractions(directory):
                    result["static_host_fp_contractions"] = contractions
            except (OSError, ValueError, AttributeError, TypeError):
                result["missing"].append("static_host_fp_contractions")
            placement = _placement(directory)
            result["placement"] = placement
            if placement and (work := placement["static_integer_macs"]):
                total = sum(work.values())
                result["static_integer_work"] = {
                    "macs": total,
                    "device_fraction": (total - work.get("host", 0)) / total,
                    "macs_per_cycle": total / cycles,
                    "dram_macs_per_byte": _ratio(
                        total, counters.get("modeled.dram_request_bytes")
                    )
                    if _count(counters.get("modeled.dram_request_bytes"))
                    else None,
                }
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return result


def feedback(row):
    """Compact public diagnostics that fit in a single agent message."""
    if not row:
        return {}
    active = {
        name: [v["active_cycles"], v["utilization"]]
        for name, v in row.get("resources", {}).items()
    }
    actors = {
        name: [v["active_cycles"], v["utilization"]]
        for name, v in row.get("actors", {}).items()
    }
    return {k: v for k, v in row.items() if k not in ("resources", "actors", "host_loops")} | {
        "resource_active_cycles_and_utilization": active,
        "actor_active_cycles_and_occupancy": actors,
    }
