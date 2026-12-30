"""Contiguous-banked posted writes on a small independent geometry."""

from dataclasses import asdict, replace

import pytest

from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.systems import PostedRows
from merlin.verification.posted import RowWrite, check_writes, reconcile

QUEUE = PostedRows(2)
LAYOUT = RowLayout(12, 4)
RANGES = [(1, range(2, 4)), (4, range(4, 5))]
WRITES = [RowWrite(1, 2, 0, 3, 7), RowWrite(1, 3, 1, 4, 5), RowWrite(4, 4, 0, 3, 6)]


def test_backpressure_is_per_bank_and_visibility_can_lag():
    a = check_writes(QUEUE, LAYOUT, RANGES, WRITES[::-1], idle=3, use=6)
    assert a["status"] == "early_use"
    assert a["pending_at_use"] == 1 and a["queued_at_idle"] == 3
    assert a["peak_queued_per_bank"] == 2
    assert a["late_examples"] == [{"command": 1, "row": 2, "visible": 7}]
    b = check_writes(QUEUE, LAYOUT, RANGES, WRITES, idle=3, use=7)
    assert b["status"] == "visible_at_use" and b["pending_at_idle"] == 3
    with pytest.raises(ValueError, match="capacity"):
        check_writes(PostedRows(1), LAYOUT, RANGES, WRITES, idle=3, use=7)


def test_a_full_bank_cannot_accept_on_the_dequeue_edge():
    third = RowWrite(2, 0, 3, 7, 8)
    spans = [*RANGES, (2, range(1))]
    with pytest.raises(ValueError, match="capacity"):
        check_writes(QUEUE, LAYOUT, spans, [*WRITES, third], idle=5, use=8)
    check_writes(QUEUE, LAYOUT, spans, [*WRITES, replace(third, enqueue=4)], idle=5, use=8)


@pytest.mark.parametrize("change,error", [
    ({"row": 2}, "duplicate"),
    ({"command": 3}, "unmatched"),
    ({"enqueue": 0}, "FIFO order"),
    ({"issue": 3}, "FIFO order"),
    ({"issue": 2}, "FIFO order"),
    ({"enqueue": 3}, "final enqueue"),
    ({"visible": 4}, "strictly ordered"),
    ({"visible": True}, "strictly ordered"),
])
def test_malformed_trace(change, error):
    with pytest.raises(ValueError, match=error):
        rows = [WRITES[0], replace(WRITES[1], **change), WRITES[2]]
        check_writes(QUEUE, LAYOUT, RANGES, rows, idle=3, use=7)


def test_trace_requires_exact_coverage_and_binding():
    obs = {"batch_sha256": "A", "idle": 4, "use": 7, "writes": [asdict(w) for w in WRITES]}
    assert reconcile(QUEUE, LAYOUT, RANGES, batch="A", trace=obs)["status"] == "visible_at_use"
    with pytest.raises(ValueError, match="packet batch"):
        reconcile(QUEUE, LAYOUT, RANGES, batch="B", trace=obs)
    with pytest.raises(ValueError, match="repeated row"):
        reconcile(QUEUE, LAYOUT, [(1, range(2, 4)), (2, range(3, 4))], batch="A", trace=obs)
    obs["writes"].pop()
    with pytest.raises(ValueError, match="one observation"):
        reconcile(QUEUE, LAYOUT, RANGES, batch="A", trace=obs)
    with pytest.raises(ValueError, match="depth"):
        PostedRows(True)
