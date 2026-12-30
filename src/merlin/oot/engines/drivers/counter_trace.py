"""Ingest a scoped post-handshake PE / memory-port trace from an independent monitor."""

import json

from merlin.common.digest import is_sha256, sha256_file


def _uint(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {label}")
    return value


def observe(path, *, elf_sha256, scope_sha256):
    """One JSON header and one row per clock tick. An idle tick is mandatory."""
    with path.open() as lines:
        header = json.loads(next(lines, "null"))
        if (
            not isinstance(header, dict)
            or header.get("schema") != "merlin.counter_trace.v1"
            or header.get("source") not in ("rtl", "board")
            or not is_sha256(header.get("monitor_sha256", ""))
            or not is_sha256(elf_sha256)
            or not is_sha256(scope_sha256)
            or header.get("elf_sha256") != elf_sha256
            or header.get("scope_sha256") != scope_sha256
        ):
            raise ValueError("counter provenance or execution scope mismatch")
        cycles = _uint(header["cycles"], "cycles")
        lanes = _uint(header["pe_count"], "pe_count")
        ports = header["ports"]
        if not cycles or not lanes or not isinstance(ports, dict) or not ports:
            raise ValueError("no observable window, array or memory ports")
        for name, capacity in ports.items():
            if not name or not _uint(capacity, "port bytes per cycle"):
                raise ValueError("invalid port capacity")
        totals = {name: {"bytes": 0, "busy_cycles": 0} for name in ports}
        active = busy = memory_busy = overlap = count = 0
        for count, line in enumerate(lines, 1):
            tick = json.loads(line)
            if _uint(tick["cycle"], "cycle") != count - 1 or count > cycles:
                raise ValueError("missing or repeated counter tick")
            mask = _uint(tick["pe_mac_mask"], "lane mask")
            volume = tick["accepted_bytes"]
            if (
                mask.bit_length() > lanes
                or not isinstance(volume, dict)
                or volume.keys() != ports.keys()
            ):
                raise ValueError("unexpected lane or memory port")
            active += mask.bit_count()
            busy += bool(mask)
            for name, amount in volume.items():
                if _uint(amount, "accepted bytes") > ports[name]:
                    raise ValueError("port service exceeds capacity")
                totals[name]["bytes"] += amount
                totals[name]["busy_cycles"] += bool(amount)
            memory_busy += any(volume.values())
            overlap += bool(mask) and any(volume.values())
    if count != cycles:
        raise ValueError("truncated counter window")
    for name, row in totals.items():
        row["utilization"] = row["bytes"] / (ports[name] * cycles)
    return {
        **header,
        "trace_sha256": sha256_file(path),
        "pe_mac_cycles": active,
        "pe_utilization": active / (cycles * lanes),
        "array_busy_cycles": busy,
        "memory_busy_cycles": memory_busy,
        "simultaneous_cycles": overlap,
        "activity": totals,
    }
