"""Check a posted row trace against one decoded, write-only batch.

Times refer to samples at the start of a cycle. Enqueue and issue occur at
the following edge. Visible is the first sample with the entire row updated.
The caller supplies these observations independently of the idle register.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.systems import PostedRows
from merlin.contracts.views import Record


@dataclass(frozen=True)
class RowWrite:
    command: int
    row: int
    enqueue: int
    issue: int
    visible: int

    def __post_init__(self) -> None:
        if (any(type(v) is not int or v < 0 for v in (self.command, self.row, self.enqueue, self.issue, self.visible))
                or not self.enqueue < self.issue < self.visible):
            raise ValueError("expected row identity and strictly ordered enqueue, issue and visibility cycles")


def check_writes(
    queues: PostedRows,
    layout: RowLayout,
    expected: Sequence[tuple[int, range]],
    writes: Sequence[RowWrite],
    *,
    idle: int,
    use: int,
) -> Record:
    """Check complete coverage and FIFO feasibility, then compare visibility with the two samples."""
    if type(idle) is not int or type(use) is not int or not 0 <= idle <= use:
        raise ValueError("expected an idle sample followed by a consumer sample")
    if not expected or not writes or sum(len(rows) for _, rows in expected) != len(writes):
        raise ValueError("expected exactly one observation per written row")
    owners = {}
    for command, rows in expected:
        if (type(command) is not int or command < 0 or not 0 <= rows.start < rows.stop <= layout.rows
                or rows.step != 1):
            raise ValueError("expected bounded contiguous destination rows")
        for row in rows:
            if row in owners:
                raise ValueError("a repeated row needs a versioned trace")
            owners[row] = command

    banks: dict[int, list[RowWrite]] = defaultdict(list)
    for write in writes:
        if write.enqueue >= idle:
            raise ValueError("idle poll does not cover the final enqueue")
        if owners.pop(write.row, None) != write.command:
            raise ValueError("unmatched command or duplicate destination row")
        banks[write.row // (layout.bank_rows or layout.rows)].append(write)

    peak = 0
    for events in banks.values():
        # A full non-pipelined queue cannot enqueue on the same edge as a dequeue.
        pending: deque[int] = deque()
        enqueue = issue = -1
        for event in sorted(events, key=lambda e: e.enqueue):
            if event.enqueue <= enqueue or event.issue <= issue:
                raise ValueError("one enqueue and issue per bank per cycle, in FIFO order")
            enqueue, issue = event.enqueue, event.issue
            while pending and pending[0] < enqueue:
                pending.popleft()
            pending.append(issue)
            peak = max(peak, len(pending))
            if len(pending) > queues.depth:
                raise ValueError("posted row queue capacity exceeded")

    ready = max(w.visible for w in writes)
    return {
        "scope": "supplied_row_observations",
        "status": "visible_at_use" if ready <= use else "early_use",
        "writes": len(writes), "peak_queued_per_bank": peak, "all_visible": ready,
        "idle": idle, "use": use,
        "pending_at_idle": sum(w.visible > idle for w in writes),
        "pending_at_use": sum(w.visible > use for w in writes),
        "queued_at_idle": sum(w.enqueue < idle <= w.issue for w in writes),
        "late_examples": [
            {"command": w.command, "row": w.row, "visible": w.visible} for w in writes if w.visible > use
        ][:8],
    }


def reconcile(
    queues: PostedRows,
    layout: RowLayout,
    expected: Sequence[tuple[int, range]],
    *,
    batch: str,
    trace: Record,
) -> Record:
    """A row trace is bound to the complete packet sequence and the system instance."""
    if (not isinstance(trace, dict) or set(trace) != {"batch_sha256", "idle", "use", "writes"}
            or trace["batch_sha256"] != batch or not isinstance(trace["writes"], list)):
        raise ValueError("expected row observations for this system and packet batch")
    writes = []
    for row in trace["writes"]:
        if not isinstance(row, dict) or set(row) != {"command", "row", "enqueue", "issue", "visible"}:
            raise ValueError("expected command and row with enqueue, issue and visibility cycles")
        writes.append(RowWrite(**row))
    result = check_writes(queues, layout, expected, writes, idle=trace["idle"], use=trace["use"])
    return {**result, "trace_sha256": canonical_sha256(trace)}
