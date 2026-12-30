"""Join a real broker offer, checked SCF, emitted operands and matched grades."""

import json
import os
from pathlib import Path

import pytest

from merlin.tools.cca import counted, feedback


def test_replay_pinned_dense_offer_and_refuse_swapped_grade(tmp_path):
    if not (root := os.getenv("MERLIN_CCA_DENSE_PAIR")) or not (facts := os.getenv("MERLIN_GEMMINI_FACTS")):
        pytest.skip("set MERLIN_CCA_DENSE_PAIR and MERLIN_GEMMINI_FACTS for the single-shape replay")
    root = Path(root)
    target = Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec"
    before, after = (root / arm / "grade/candidate/000" for arm in ("wide", "retain"))
    plan = counted.inspect(commands=before / "compile/ir/2-commands.mlir", target=target, facts=facts,
                           entry="gemmini_device_0", expert_catalog=root / "catalog.json", expert_id="reference")
    assert [s["extent"] for s in plan["schedule"]["product_order"]["outer_to_inner"]] == [32,128,4]
    assert plan["expert"]["plan_minus_expert"]["lhs"]["footprint_bytes"] == 31 * 32768
    assert plan["schedule"]["first_compute"]["known_bytes"] == 160 * 1024
    assert plan["schedule"]["first_compute"]["loads"] == 160
    assert plan["expert"]["before_first_compute"] == {
        "scope": "issue_order",
        "expert": {"loads": 136, "known_bytes": 34 * 1024},
        "plan_minus_expert": {"loads": 24, "known_bytes": 126 * 1024},
    }
    log = root / "broker.jsonl"
    citation = next(key for line in log.read_text().splitlines()
                    for key, value in json.loads(line).get("evidence", {}).get("citations", {}).items()
                    if value["family"] == "operand_residency")
    result = feedback.qualify(analysis=root / "compared/analysis.json", broker_log=log, citation=citation,
                              candidate=root / "wide/lift", before=before, before_grade=root / "wide/grade.json",
                              after=after, after_grade=root / "retain/grade.json", target=target, facts=Path(facts),
                              out=tmp_path / "qualification")
    assert result["mechanism"]["verified_change"] and result["mechanism"]["closed_expert_gap"]
    assert result["before"]["spatial"]["order"] == result["after"]["spatial"]["order"] == plan["schedule"]["product_order"]
    assert result["mechanism"]["removed_bytes"] == 31 * 32768
    assert result["library"]["entry"] == "dense.reuse_operands"
    pair = result["command_pipeline"]
    assert pair["isolated_command_insertion"] and pair["insertion_index"] == 0
    for side in ("before", "after"):
        assert [check["entry"] for check in pair["surrounding_checks"][side]] == ["dense.widen_loads"]
    # A second change cannot receive the same attribution, even with a valid citation.
    result["before"]["compiler"]["passes"].clear()
    assert not feedback._pipeline_pair(before, after, result["before"], result["after"],
                                       "dense.reuse_operands", None)["isolated_command_insertion"]
    assert result["modeled_cycle_delta"] == -68604
    old = json.loads((tmp_path / "qualification/before/lifted.json").read_bytes())
    with pytest.raises(ValueError, match="exact dense grade"):
        feedback._grade(root / "retain/grade.json", before, old)
    with pytest.raises(ValueError, match="RTL replay"):
        feedback._rtl(root / "retain/rtl/elf-replay.json", result["before"])
