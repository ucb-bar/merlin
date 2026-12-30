"""Check read-before-overwrite order for one projected launch at one observation point."""

from __future__ import annotations

from dataclasses import dataclass

from merlin.common.digest import canonical_sha256
from merlin.contracts.views import Record


@dataclass
class _Visits:
    count: int
    first: int
    last: int


def _events(uses: dict[str, Record], events: list[Record]) -> dict[str, dict[int, _Visits]]:
    visits: dict[str, dict[int, _Visits]] = {key: {} for key in uses}
    previous = -1
    for event in events:
        if not isinstance(event, dict) or set(event) != {"operand", "rows", "cycle"}:
            raise ValueError("expected operand, rows and cycle for each observation")
        key, span, cycle = event["operand"], event["rows"], event["cycle"]
        if not isinstance(key, str) or key not in uses:
            raise ValueError("unrecognized or inactive operand")
        if type(cycle) is not int or cycle < previous or cycle < 0:
            raise ValueError("expected nonnegative cycles in observation order")
        previous = cycle
        low, high = uses[key]["rows"]
        if (not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span)
                or not low <= span[0] < span[1] <= high):
            raise ValueError(f"{key}: observed rows exceed their declared extent")
        for row in range(*span):
            item = visits[key].setdefault(row, _Visits(0, cycle, cycle))
            if item.count and item.last == cycle:
                raise ValueError(f"{key}: ambiguous repeated row in one cycle")
            item.last = cycle
            item.count += 1
    for key, use in uses.items():
        lo, hi = use["rows"]
        if len(visits[key]) != hi - lo or any(v.count != use["visits"] for v in visits[key].values()):
            raise ValueError(f"{key}: observed row visit counts do not match the launch")
    return visits


def reconcile(projections: dict[int, Record], *, batch: str, trace: Record) -> Record:
    """Check exact multiplicity before comparing last reads with first writes.

    An issue observation describes the command order only. A physical access
    observation must timestamp reads at consumption and writes at overwrite.
    """
    if (not isinstance(trace, dict) or set(trace) != {"batch_sha256", "launch", "point", "events"}
            or trace["batch_sha256"] != batch or type(trace["launch"]) is not int
            or trace["launch"] not in projections or trace["point"] not in ("issue", "access")
            or not isinstance(trace["events"], list)):
        raise ValueError("expected a projected launch and observation point for the selected batch")
    launch = projections[trace["launch"]]
    uses = {u["operand"]: u for u in launch["uses"] if u["status"] != "inactive"}
    if not uses or any(not u.get("in_bounds") or not u.get("visits") for u in uses.values()):
        raise ValueError("each active operand needs bounded rows and a visit count")
    visits = _events(uses, trace["events"])
    pairs = early = same = 0
    examples: list[Record] = []
    for overlap in launch["reused_rows"]:
        reader, writer = overlap["reader"], overlap["writer"]
        for row in range(*overlap["rows"]):
            read, write = visits[reader][row].last, visits[writer][row].first
            pairs += 1
            early += int(write < read)
            same += int(write == read)
            if write <= read and len(examples) < 8:
                examples.append({"store": overlap["store"], "reader": reader, "writer": writer,
                                 "row": row, "last_read": read, "first_write": write})
    status = "read_before_write" if pairs else "disjoint"
    if early:
        status = "write_before_final_read"
    elif same:
        status = "same_cycle_unresolved"
    return {"scope": "supplied_row_" + trace["point"], "status": status, "launch": trace["launch"],
            "trace_sha256": canonical_sha256(trace), "events": len(trace["events"]), "row_pairs": pairs,
            "early_writes": early, "same_cycle": same, "examples": examples}
