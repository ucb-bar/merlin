"""Throughput demands within a single, model-bound execution window."""

from math import isfinite


def _positive(x):
    return type(x) in (float, int) and isfinite(x) and x > 0


def streams(row, model):
    """Keep hierarchy boundaries separate. Bytes at different levels overlap."""
    roof = row["roofline"]
    work = row["useful_macs"]
    result = {}

    def add(name, amount, unit, rate=None):
        if amount is None:
            return
        result[name] = {
            "amount": amount,
            "unit": unit,
            "per_cycle": amount / row["cycles"],
            "macs_per_byte": work / amount if amount and unit == "B" else None,
            "capacity_per_cycle": rate,
        }

    # The array price is per MAC. Charge padding only when its volume is known.
    add("compute", row.get("padded_macs"), "MAC", roof["peak_macs_per_cycle"])
    for side, op, port in (("read", "load", "reader"), ("write", "store", "writer")):
        add(
            "dram." + side,
            roof["dram_bytes"][side],
            "B",
            roof["dram_bytes_per_cycle"][side],
        )
        target = model["target"]
        price = target["prices"].get(op, {}).get("occupancy_per_byte_cycles")
        beat = target.get("hardware", {}).get(port + "_beat_bytes")
        rate = min(beat, 1 / price) if _positive(beat) and _positive(price) else None
        for boundary, volume in row["traffic_bytes"].items():
            if boundary == "target":
                add("dma." + side, volume[side], "B", rate)
            elif boundary != "host_fetch" or side == "read":
                add(boundary + "." + side, volume[side], "B")
    return result


def envelope(row, rates=None):
    """Max of concurrent service times, never the sum of overlapping waits."""
    demands = {}
    for name, s in row["streams"].items():
        rate = s["capacity_per_cycle"] if rates is None else rates.get(name)
        if _positive(rate) and s["amount"]:
            demands[name] = s["amount"] / rate
    if not demands:
        return None

    cycles = row["cycles"]
    # For traffic this equals operational intensity times bandwidth.
    # For compute it includes the useful fraction of padded operations.
    ceilings = {k: row["useful_macs"] / cycles_needed for k, cycles_needed in demands.items()}
    need = max(demands.values())
    limit = max(demands, key=demands.get)
    compute = demands.get("compute")
    return {
        "limit": limit,
        "near_limit": sorted(k for k, v in demands.items() if v >= 0.95 * need),
        "service_cycles": demands,
        "ceilings": ceilings,
        "macs_per_cycle": ceilings[limit],
        "fraction": need / cycles,
        "outside_envelope": need > cycles,
        "memory_to_compute": (
            max((v for k, v in demands.items() if k != "compute"), default=0) / compute
            if compute and len(demands) > 1
            else None
        ),
        "unrated": sorted(
            k for k, s in row["streams"].items() if s["amount"] and k not in demands
        ),
    }


def pressure(row):
    """Reservations are diagnostic signals, not transferable bandwidth limits."""
    units = row.get("resources", {})
    hot = {}
    for prefix in (
        "cpu.",
        "accelerator.controller.",
        "accelerator.storage.scratchpad",
        "accelerator.storage.accumulator",
        "memory.l2.",
        "memory.dram.",
    ):
        names = [n for n in units if n.startswith(prefix)]
        if names:
            name = max(names, key=lambda n: units[n]["utilization"])
            hot[name] = units[name]["utilization"]
    return hot


def host_pressure(row, service):
    """Compare a measured reservation to ideal service, without assuming serialization."""
    if not _positive(row.get("cycles")):
        return {}
    host = {
        name: unit["busy_unit_cycles"] / unit["capacity"]
        for name, unit in row.get("resources", {}).items()
        if name.startswith("cpu.") and _positive(unit.get("capacity"))
        and _positive(unit.get("busy_unit_cycles"))
        and unit["busy_unit_cycles"] <= row["cycles"] * unit["capacity"]
    }
    if not host:
        return {}
    resource = max(host, key=host.get)
    cycles = host[resource]
    demands = (service or {}).get("service_cycles", {})
    return {
        "host_resource": resource,
        "host_reservation_cycles": cycles,
        "host_reservation_fraction": cycles / row["cycles"],
        "host_exceeds_service": cycles > max(demands.values()) if demands else None,
    }


def reservation_summary(row):
    """Keep host pressure and bounds on concurrent device work in the same timing window."""
    values = host_pressure(row, row.get("service"))
    device = (row.get("groups") or {}).get("accelerator") or {}
    low, high = device.get("active_lower"), device.get("active_upper")
    if (type(low) is int and type(high) is int and _positive(row.get("cycles"))
            and 0 <= low <= high <= row["cycles"]):
        values.update(device_active_lower=low, device_active_upper=high)
    return values
