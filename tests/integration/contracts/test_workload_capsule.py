from pathlib import Path

import pytest
from merlin.testgen.workload_capsule import workload_sections

from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[3]


def test_select_only_declared_workload_and_replay_parent_output(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("torch")
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    bundle = ROOT / "tests/fixtures/frontend/attention-int8"
    with pytest.raises(ValueError, match="bound to"):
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
    assert (destination / "selection.json").is_file()
    assert not workload_sections(design, bundle, {}, tmp_path / "absent-witness")


def test_live_fp32_panel_uses_the_mapping_numerics(tmp_path):
    import json

    import numpy as np

    pytest.importorskip("torchao")
    pytest.importorskip("m2m")
    from merlin.api import load_bundle, prepare
    from merlin.oot.grading.families import workload_witnesses
    from merlin.testgen.quantization.floating import verify_frontend_roundtrip
    from merlin.testgen.workload.families import workload_profile
    from merlin.testgen.workload.panel import panel_from_program

    design = load_design(ROOT / "examples/designs/atlas/spec")
    path = ROOT / "tests/fixtures/frontend/fp32"
    bundle = load_bundle(path)
    design.application["workloads"] = [{"id": "fixture", "capture": bundle.workload, "phases": ["forward"]}]
    mapping = design.application["matmuls"][0]["mapping"]
    design.software["mappings"][mapping]["tile"] = [2, 3, 2]
    folder = tmp_path / "sections"
    (case, origin), = workload_sections(design, path, {}, folder, count=1)
    assert origin["kind"] == "torchao_float" and origin["mapping"] == mapping
    lhs, rhs, source = panel_from_program(bundle, prepare(bundle)[0], (2, 3, 2))
    assert origin["parent"] == source and not source["complete_reduction"]
    with np.load(case / "tensors.npz", allow_pickle=False) as tensors:
        np.testing.assert_array_equal(tensors["lhs"], lhs, strict=True)
        np.testing.assert_array_equal(tensors["rhs"], rhs.T, strict=True)
    verify_frontend_roundtrip(case)
    profile = workload_profile(design, [path])
    assert any(profile["patterns"].values())
    assert not list(workload_witnesses(profile, tmp_path / "integer-templates"))
    limited = tmp_path / "limited"
    assert not workload_sections(design, path, {}, limited, max_macs=11)
    phase, = json.loads((limited / "selection.json").read_text())["phases"]
    assert phase["skipped"] == [{"mapping": mapping, "reason": "MAC budget"}]
