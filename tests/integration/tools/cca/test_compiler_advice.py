"""Replay a pinned seed, development candidate and same-shape expert."""

import json
import os
from pathlib import Path

import pytest

from merlin.tools.cca import advice, followup


@pytest.fixture
def experiment():
    root = os.getenv("MERLIN_CCA_ADVICE_ROOT")
    facts = os.getenv("MERLIN_GEMMINI_FACTS")
    if not root or not facts:
        pytest.skip("set MERLIN_CCA_ADVICE_ROOT to a directory of saved dense grade verdicts with bank/catalog.json and MERLIN_GEMMINI_FACTS to the Gemmini CIRCT facts")
    target = Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec"
    return Path(root), dict(target=target, facts=Path(facts), expert_catalog=Path(root) / "bank/catalog.json",
                            expert_id="reference")


def test_development_seed_refusal_and_checked_alternative(experiment, tmp_path):
    root, inputs = experiment
    grade = json.loads((root / "reproduction/seed/development/verdict.json").read_bytes())
    case = advice.focus(grade, inputs["target"], inputs["facts"])
    assert case == "matmul:1x2048x47"
    seed = advice.diagnose(grade=grade, case=case, out=tmp_path / "seed", **inputs)
    assert seed["expert"]["scope"] == "different_workload_hypothesis"
    assert "plan_minus_expert" not in seed["expert"]
    assert "insufficient retained compute reuse" in advice.render(seed)
    assert seed["plan"]["first_compute"]["loads"] == seed["plan"]["loads"] == 160
    overlap, = (x for x in seed["probes"] if x["id"] == "dense.overlap_loads")
    assert overlap["status"] == "checked" and overlap["effect"] == "observed"
    assert overlap["benefit"] == "unmeasured"
    assert overlap["after"]["first_compute"]["loads"] == 36
    assert overlap["after"]["bytes"] == seed["plan"]["bytes"] == 98304
    candidate = json.loads((root / "reproduction/cca2/development/verdict.json").read_bytes())
    emitted = advice.diagnose(grade=candidate, case=case, out=tmp_path / "candidate", admission=False, **inputs)
    assert emitted["plan"]["first_compute"]["loads"] == 34
    assert emitted["plan"]["bytes"] == seed["plan"]["bytes"]
    assert "probes" not in emitted and "Checked proposal" not in advice.render(emitted)
    brief = tmp_path / "brief.md"
    brief.write_text("No automatic evidence supplied")
    compare = dict(directory=tmp_path / "seed", citation=seed["citation"], brief=brief,
                   before_grade=root / "reproduction/seed/development/verdict.json",
                   after_grade=root / "reproduction/cca2/development/verdict.json",
                   out=tmp_path / "review", **{k: v for k, v in inputs.items() if k != "expert_id"})
    with pytest.raises(ValueError, match="evaluator brief"):
        followup.reconcile(**compare)
    brief.write_text(advice.render(seed))
    result = followup.reconcile(**compare)

    def cycles(receipt):
        folder = Path(receipt["metrics"]["profile_by_program"][case]["report"]).parent
        return json.loads((folder / "spike-timing.json").read_bytes())["estimated_cycles"]

    assert result["modeled_cycle_delta"] == cycles(candidate) - cycles(grade) < 0
    assert "rtl" not in result
    probe, = (r for r in result["probes"] if r["id"] == "dense.overlap_loads")
    assert probe["proposal_effect"] == probe["emitted_effect"] == "observed"
    assert not probe["same_command_ir_as_proposal"]
    grade["artifacts"] = candidate["artifacts"]
    with pytest.raises(ValueError, match="passing grade"):
        advice.diagnose(grade=grade, case=case, out=tmp_path / "swapped", **inputs)


def test_matched_expert_only_on_bound_workload(experiment, tmp_path):
    root, inputs = experiment
    grade = json.loads((root / "single-shape/seed/verdict.json").read_bytes())
    case = "matmul:16x2048x2048"
    seed = advice.diagnose(grade=grade, case=case, out=tmp_path / "seed", admission=False, **inputs)
    assert seed["expert"]["scope"] == "matched_workload"
    assert seed["expert"]["first_compute"]["known_bytes"] == 34816
    assert seed["plan"]["first_compute"]["known_bytes"] == 163840
    assert "plan minus expert" in advice.render(seed)
    grade["metrics"]["profile_by_program"][case]["executed_command_schedule"]["exact_match"] = False
    with pytest.raises(ValueError, match="executed schedule"):
        advice.diagnose(grade=grade, case=case, out=tmp_path / "inexact", **inputs)
