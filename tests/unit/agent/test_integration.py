"""Admission, priority and fallback use only matched, independently checked evidence."""

from collections import deque
from types import SimpleNamespace

import pytest

from merlin.agent import integration, priorities
from merlin.agent.nodes.steps.grade import Verdict
from merlin.agent.team import Team, lost_cases


def measured(values, *, protocol="warm", counts=None):
    metrics = dict(workload_sha256="catalog", engine_build="pin", invocation_protocol=protocol,
                   cycles_by_program=values, application_occurrences_by_program=counts or {})
    checks = [dict(name=key, passed=True) for key in values]
    return Verdict(True, measured={"speed": dict(passed=True, metrics=metrics, checks=checks)})


def panels(grade):
    return integration.panels(grade, ["speed"])


def proposal(worker, revision, values):
    return dict(arm=worker, round=revision, commit=f"{worker}-{revision}", ready_at=10,
                focused_scores={"speed": 2.}, panels=panels(measured(values)))


def test_priority_uses_paired_weighted_cycles_and_cost_then_ages():
    slow = proposal(0, 1, {"a": 40, "b": 50})
    quick = proposal(1, 1, {"a": 60, "b": 100})
    options = dict(before=panels(measured({"a": 100, "b": 100}, counts={"a": 4})), peak={"speed": 1.},
                   history=[dict(arm=0, attempts=[dict(seconds=40)]), dict(arm=1, attempts=[dict(seconds=10)])],
                   seed_seconds=15, now=10, coverage=set(), min_gain=.01)
    assert integration.rank([slow, quick], **options)[0] == quick
    assert slow["priority"]["cycles_saved"] == 290
    slow["ready_at"] = -100
    assert integration.rank([quick, slow], **options)[0] == slow
    slow["panels"] = panels(measured({"a": 1, "b": 1}, protocol="cold"))
    assert integration.rank([slow, quick], **options)[0] == quick
    assert slow["priority"]["cycles_saved"] is None


def test_no_credit_for_missing_or_unmatched_evidence():
    base = measured({"a": 100, "b": 100})
    for other in (measured({"a": 1}), measured({"a": 1, "b": float("nan")}),
                  measured({"a": 1, "b": 101}, protocol="cold")):
        assert lost_cases(base, other)
        assert integration.delta(panels(base), panels(other)) is None
    incomplete = measured({"a": 1, "b": 101})
    incomplete.measured["speed"]["checks"].pop()
    assert not panels(incomplete)


def test_profitable_regression_is_quarantined():
    base = panels(measured({"a": 100, "b": 100}))
    change = measured({"a": 25, "b": 120})
    team = SimpleNamespace(adaptive=True, reference=base)
    team.finish = lambda p, status, reason: p.update(status=status)
    row = dict(arm=1, scores={"speed": 2.})
    Team.performance_refusal(team, row, change, "regression")
    assert row["status"] == "repairable"
    assert row["repair"]["weighted_cycles_saved"] == 55
    assert "speed/b" in integration.repair_brief(row["repair"])
    row = dict(arm="reconcile", scores={"speed": 2.})
    Team.performance_refusal(team, row, change, "regression")
    assert row["status"] == "rejected"


@pytest.mark.parametrize("related,weak_case,first", [(True, 49, 2), (True, 51, 1), (False, 49, 1)])
def test_dominating_descendant_keeps_recoverable_ancestor(related, weak_case, first):
    parent = proposal(1, 1, {"a": 50, "b": 50})
    child = proposal(1, 2, {"a": 49, "b": weak_case})
    parent["ready_at"] = 0
    child["ready_at"] = 100
    team = SimpleNamespace(
        driver=SimpleNamespace(plan=SimpleNamespace(workflow={"allocation": "adaptive"})),
        team={"seed_grade": {"error": None, "seconds": 1}},
        incumbent=SimpleNamespace(commit="base"), stage=SimpleNamespace(objective=SimpleNamespace(min_gain=.01)),
        pending=deque([parent, child]), reference={}, peak={}, proposals={}, descends=lambda *args: related,
    )
    assert Team.next_proposal(team)["round"] == first
    assert Team.next_proposal(team)["round"] == 3 - first


def test_locality_requires_measured_read_bytes_at_both_boundaries():
    activity = dict(useful_macs=256, streams={"dma.read": dict(amount=128, unit="B"),
                                             "dram.read": dict(amount=32, unit="B")})
    assert priorities.locality(activity) == {"dram_read_per_dma_read": .25, "useful_macs_per_dram_read_byte": 8}
    activity["streams"]["dram.read"]["unit"] = "cycles"
    assert not priorities.locality(activity)
