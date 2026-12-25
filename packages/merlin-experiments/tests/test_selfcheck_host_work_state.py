"""A self-check row whose host work breaks the rules, or cannot be counted, is not a screen pass."""

from __future__ import annotations

import pytest
from merlin_experiments.phase1.feedback.selfcheck_results import _operator_feedback_state

from merlin.targetgen import offload_census as OC


@pytest.mark.parametrize("category", sorted(OC.VETO_CATEGORIES))
def test_a_host_work_failure_is_neither_certified_nor_screened(category: str) -> None:
    result = {
        "capsule": "p",
        "status": "fail",
        "failure": {"plane": "host_compute", "category": category},
        "tiers": {"L2": {"status": "pass"}, "L3": {"status": "unavailable"}},
        "trace_check": {"status": "pass"},
    }
    certified, screened, _, structural = _operator_feedback_state(
        result, {"name": "p"}, target=None, barrier_status="pass"
    )
    assert (certified, screened) == (False, False)
    assert structural == {"status": "failed", "component": "host_accelerator_placement"}
