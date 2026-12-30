"""Compare proven convolution traffic and render a bounded review."""

def compare_reads(before, after):
    """Only compare fully attributed logical intervals, in separate tensor coordinates."""
    a, b = before.get("read", {}), after.get("read", {})
    if any(x.get("unresolved_requests") != 0 or x.get("unattributed_bytes") != 0 for x in (a, b)):
        return {}
    result = {}
    for name in ("image", "weights", "bias"):
        left, right = (x["by_buffer"].get(name) for x in (a, b))
        if (left and right and left.get("unique_ranges_sha256")
                and left["unique_ranges_sha256"] == right.get("unique_ranges_sha256")
                and left["unique_bytes"] == right["unique_bytes"]):
            result[name] = {"unique_bytes": left["unique_bytes"],
                            "intervals_sha256": left["unique_ranges_sha256"],
                            "delta": {k: right[k] - left[k] for k in ("requests", "footprint_bytes")}}
    return result


def render(report):
    plan = report["plan"]
    lines = [f"CCA citation {report['citation']}",
             f"Convolution {report['elf'][:16]} passed numerical checks and ordered PC, word and operand replay.",
             f"Input, filter and result shapes {[t['shape'] for t in report['contract']['tensors']]}.",
             f"Issued {plan['loads']} loads, {plan['computes']} computes, {plan['stores']} stores, "
             f"{plan['fences']} fences. Reference scope {report['expert']['scope']}."]
    reads = report["expert"].get("reads", {})
    # Order by excess requested bytes. This is an exposure measure, not a cycle model.
    for name, pair in sorted(reads.items(), key=lambda item: item[1]["delta"]["footprint_bytes"]):
        delta = pair["delta"]
        lines.append(f"Reference minus candidate on {name}, {delta['requests']:+d} requests and "
                     f"{delta['footprint_bytes']:+d} requested bytes over the same {pair['unique_bytes']} bytes.")
        if delta["footprint_bytes"] < 0 and pair["unique_bytes"]:
            volume = report["traffic"]["read"]["by_buffer"][name]["footprint_bytes"]
            reference = volume + delta["footprint_bytes"]
            lines.append(f"Requested {name} bytes divided by unique bytes, "
                         f"candidate {volume / pair['unique_bytes']:.2f}×, "
                         f"reference {reference / pair['unique_bytes']:.2f}×.")
            if name == "weights":
                lines.append("Test weight reuse across output positions. Check storage capacity and "
                             "last consumers before overwriting a tile. Image grouping alone does not prove reuse.")
    for probe in report.get("probes", []):
        readout = probe.get("rolling_readout", {})
        if readout.get("status") == "refused":
            lines.append("Transport only. Existing rolling routes cannot implement this readout. "
                         "Preserve the output width and seed when lowering.")
        elif probe["status"] == "checked":
            lines.append(f"Checked proposal spatial.grouped_rolling_window. Grouping "
                         f"{probe['grouped']['rows_per_group']} rows removes {probe['transport_groups_removed']} "
                         f"transport groups relative to ungrouped rolling and costs {probe['additional_cache_bytes']} "
                         "additional ring bytes. Check weight and accumulator placement and all consumer fences.")
        else:
            lines.append(f"Rolling proposal {probe['status']}.")
    lines.append("The transport check does not establish emitted grouping or timing. Verify a new complete call.")
    return "\n".join(lines)
