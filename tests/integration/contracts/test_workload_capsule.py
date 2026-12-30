import json
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.testgen.workload.sections import workload_sections

ROOT = Path(__file__).resolve().parents[3]


def test_select_only_declared_workload_and_replay_parent_output(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("torch")
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    bundle = ROOT / "tests/fixtures/frontend/attention-int8"
    with raises(ValueError, contains="bound to"):
        workload_sections(design, bundle, {}, tmp_path / "unbound")
    design.application["workloads"] = [{"id": "fixture", "capture": "merlin_attention_fixture", "phases": ["inference"],
                                         "capture_phases": {"inference": "forward"}}]
    support = {"cases": [{"source": "registry", "form": "raw", "batched": False, "overload": "aten._int_mm.default",
                          "mapping": "matmul", "widened": False, "exit": "raw",
                          "sites": [{"site": "op", "overload": "aten._int_mm.default"}],
                          "regions": [{"sites": ["op"], "exit": "raw", "parameters": {}}]}]}
    destination = tmp_path / "sections"
    rows = workload_sections(design, bundle, support, destination, count=1)
    (folder, origin), = rows
    assert origin["kind"] == "workload_section" and origin["phase"] == "inference"
    assert origin["parent_aten_sites"] and (folder / "program.pt2").is_file()
    (phase,) = json.loads((destination / "selection.json").read_text())["phases"]
    assert phase["contractions"] == len(phase["chosen"]) + len(phase["skipped"]) + len(phase["rejected"])
    absent = tmp_path / "absent-witness"
    assert not workload_sections(design, bundle, {}, absent)
    (phase,) = json.loads((absent / "selection.json").read_text())["phases"]
    assert phase["contractions"] == len(phase["rejected"]) and not phase["eligible"]
    assert any(row["reason"] == "target mapping has no checked registry witness" for row in phase["rejected"])
