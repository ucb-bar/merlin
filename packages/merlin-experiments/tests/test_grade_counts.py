"""A grade line says how many capsules passed, failed and were not measured."""

import json

from merlin_experiments.phase1.feedback.grade_counts import grade_counts
from merlin_experiments.phase1.feedback.loop_grading import write_verdict

from merlin.targetgen.capsule_common import NOT_MEASURED_STATUSES
from merlin.targetgen.contract.schemas import load_schema


def row(status, **tiers):
    return {"capsule": status, "status": status, "tiers": tiers}


def test_a_capsule_waiting_for_a_later_tier_is_not_a_failure():
    rows = [row("pass"), row("fail", L2="fail"), row("incomplete", L2="pass", L3="unavailable")]
    rows += [row("incomplete", L2="fail", L3="unavailable"), row("screened_only", L2="pass")]
    assert grade_counts({"per_capsule": rows}) == "1 passed, 2 failed, 2 not measured of 5"
    assert grade_counts({"n_passed": 0}) == "no capsule was graded"


def test_every_published_verdict_carries_the_counts(tmp_path):
    path = tmp_path / "round.json"
    write_verdict(path, {"per_capsule": [row("pass")]})
    assert json.loads(path.read_text())["counts"] == "1 passed, 0 failed, 0 not measured of 1"


def test_the_result_schema_knows_every_status_the_runner_writes():
    assert set(NOT_MEASURED_STATUSES) <= set(load_schema("capsule_result")["properties"]["status"]["enum"])
