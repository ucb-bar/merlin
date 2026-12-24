"""How many capsules of one grade passed, failed and were not measured."""

from __future__ import annotations

from collections import Counter

#: A capsule whose mandatory tier did not run is ``incomplete``; it failed only when a tier that ran failed.
_UNFINISHED = ("incomplete", "not_gradeable_no_oracle")


def _outcome(row: dict) -> str:
    from merlin.targetgen.capsule_common import NOT_MEASURED_STATUSES

    status = str(row.get("status"))
    if status == "pass":
        return "passed"
    if status in NOT_MEASURED_STATUSES:
        return "not measured"
    if status in _UNFINISHED and "fail" not in (row.get("tiers") or {}).values():
        return "not measured"
    return "failed"


def grade_counts(verdict: dict) -> str:
    """``18 passed, 3 failed, 299 not measured of 320``, counted from the verdict's own rows."""
    rows = verdict.get("per_capsule")
    if not rows or not isinstance(rows, list):
        return "no capsule was graded"
    counts = Counter(_outcome(row) for row in rows)
    return ", ".join(f"{counts[name]} {name}" for name in ("passed", "failed", "not measured")) + f" of {len(rows)}"
