"""Preserve a final use even when an earlier read of the same row has already issued."""

import pytest

from merlin.verification.row_order import reconcile


def run(*events, point="issue", batch="kernel", bounded=True):
    uses = [
        {"operand": "x", "rows": [2, 4], "status": "resolved", "visits": 2, "in_bounds": bounded},
        {"operand": "y", "rows": [3, 5], "status": "resolved", "visits": 1, "in_bounds": True},
        {"operand": "unused", "status": "inactive"},
    ]
    overlap = {"store": "local", "reader": "x", "writer": "y", "rows": [3, 4]}
    trace = {"launch": 2, "point": point, "batch_sha256": batch, "events": [
        {"operand": name, "rows": [lo, hi], "cycle": cycle} for name, lo, hi, cycle in events
    ]}
    return reconcile({2: {"uses": uses, "reused_rows": [overlap]}}, batch="kernel", trace=trace)


FIRST = ("x", 2, 4, 0)
SECOND = ("x", 2, 4, 2)
WRITE = ("y", 3, 5, 3)


def test_row_order():
    assert run(FIRST, SECOND, WRITE)["status"] == "read_before_write"
    result = run(FIRST, ("y", 3, 5, 1), SECOND)
    assert result["scope"] == "supplied_row_issue"
    assert result["status"] == "write_before_final_read" and result["early_writes"] == 1
    assert result["examples"][0]["row"] == 3
    assert run(FIRST, SECOND, ("y", 3, 5, 2))["status"] == "same_cycle_unresolved"
    assert run(FIRST, SECOND, WRITE, point="access")["scope"] == "supplied_row_access"


@pytest.mark.parametrize("events,kwargs", [
    ((FIRST, WRITE), {}),
    ((FIRST, SECOND, SECOND, WRITE), {}),
    ((SECOND, FIRST, WRITE), {}),
    ((FIRST, SECOND, ("y", 2, 5, 2)), {}),
    ((FIRST, SECOND, ("y", 3, 5, True)), {}),
    ((FIRST, SECOND, WRITE, ("unused", 3, 4, 4)), {}),
    ((FIRST, SECOND, WRITE), {"batch": "different"}),
    ((FIRST, SECOND, WRITE), {"bounded": False}),
    ((FIRST, SECOND, WRITE), {"point": "assumed"}),
])
def test_missing_duplicated_or_incompatible_trace(events, kwargs):
    with pytest.raises(ValueError):
        run(*events, **kwargs)
