"""A mixed tile panel must carry both CPU recipes through capture, replay and cache hits."""

import json
from pathlib import Path

import pytest

from merlin.common import cache
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.testgen.workload import study_tiles
from merlin.testgen.workload.study_geometry import seeded_probes
from merlin.testgen.workload.study_panel import _seeded_cases, emit_kernels
from merlin.testgen.workload.study_timing import emit_performance
from merlin.verification.numerical import load_program

SPEC = Path(__file__).parents[4] / "examples/designs/atlas/spec"


def _report(design):
    candidates, contracts = {}, []
    for mapping, signature in virtual_tile_signatures(design).items():
        probes = seeded_probes(design, mapping, signature)
        m, n, k = signature.mnk
        contracts.append({"mapping": mapping, "logical_tile_mkn": (m, k, n)})
        for row in _seeded_cases(mapping, signature, probes, [], {}, {}):
            key = f"{mapping}:{'x'.join(map(str, row['shape_mkn']))}"
            candidates[key] = dict(row, covers=sorted(row["covers"]), anchors=[])
    return {"design_sha256": design.sha256, "functional_mapping_contracts": contracts,
            "performance_candidates": candidates, "performance_cover": {"selected_cases": sorted(candidates)}}


def test_two_reductions_keep_shared_inputs_and_private_goldens(tmp_path, monkeypatch):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.oot.grading.image_panel import check_split, create_panel

    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MERLIN_EVAL_SEED", "72")
    design = load_design(SPEC)
    report = _report(design)
    report["performance_cover"]["selected_cases"] = [
        key for key, row in report["performance_candidates"].items() if row["grid_mkn"] in ((2, 1, 1), (2, 3, 1))
    ]
    public, private = tmp_path / "development", tmp_path / "qualification"
    for folder in public, private:
        panel = emit_performance(design, report, folder, development=folder == public)
        bundle = folder / "bundle"
        assert {family: len(rows) for family, rows in panel["families"].items()} == {
            "shared-projection": 2, "reduction": 2,
        }
        cases = []
        for family, names in panel["families"].items():
            for name in names:
                data = load_program(bundle, name, io_only=True)
                assert len(data.goldens) == 2
                if family == "shared-projection":
                    assert len(data.arguments) == 3
                else:
                    assert len(data.arguments) == 9
                    # One BF16 tie, followed by cancellation, across three K windows.
                    assert data.goldens[0][0, 0] == 0
                cases.append((name, folder / "lowered" / name / "interface.mlir", bundle, name))
        create_panel(SPEC, Path(__file__), cases, folder / "images.json")
    check_split(public / "images.json", private / "images.json")
    from merlin.testgen.workload.saved_pytorch_workload import load_programs

    model = private / "bundle/pytorch-reference.json"
    metadata = json.loads(model.read_text())
    metadata["contracts"].reverse()
    model.unlink()
    model.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different tile mapping"):
        list(load_programs(private / "bundle"))

    receipt = json.loads((public / "package.json").read_text())
    monkeypatch.setattr(study_tiles, "_build", lambda *_: pytest.fail("expected a cache hit"))
    assert emit_kernels(design, report, tmp_path / "again") == receipt
    entry = cache.lookup("tests", receipt["cache_key"]) / "panel"
    pin = entry / "bundle/pytorch-reference.json"
    pin.unlink()
    pin.write_text("{}")
    with pytest.raises(ValueError, match="changed matrix tile bundle"):
        emit_kernels(design, report, tmp_path / "changed")


def test_renamed_design_only_admits_checked_grids(tmp_path, monkeypatch):
    import numpy as np

    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao.float8.float8_utils")
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    design = load_design(SPEC)
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    report = _report(design)
    key = next(k for k in report["performance_candidates"] if k.endswith(":64x32x32"))
    report["performance_cover"]["selected_cases"] = [key]
    # Equal activation bytes still represent two distinct arguments at the interface.
    def equal_operands(shape, key):
        m, k, n = shape
        return np.ones((m, k), np.float32), np.ones((k, n), np.float32)

    monkeypatch.setattr(study_tiles, "_logical_inputs", equal_operands)
    receipt = emit_kernels(design, report, tmp_path / "renamed")
    assert receipt["programs"][0]["interface"]["dispatches"] == {"quartz": 2}
    name = receipt["programs"][0]["name"]
    operands = load_program(tmp_path / "renamed/bundle", name, io_only=True).arguments
    assert len(operands) == 3
    np.testing.assert_array_equal(operands[0], operands[1])
    report["performance_candidates"][key]["shape_mkn"] = (64, 2 ** 20, 32)
    with pytest.raises(ValueError, match="invalid or oversized"):
        emit_kernels(design, report, tmp_path / "large")
