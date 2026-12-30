from types import SimpleNamespace

from tests.assertions import raises

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.testgen.workload.functional_gate import plan
from merlin.testgen.workload.study_geometry import convolution_output


def test_gate_preserves_distinct_placement_and_retains_all_evidence(tmp_path):
    design = SimpleNamespace(name="example", sha256="test-design")
    panel = {"target": design.name, "design_sha256": design.sha256, "machine_sha256": "machine",
             "facts_sha256": "facts", "functional_mapping_contracts": [{"mapping": "example", "logical_tile_mkn": [8, 8, 8]}]}
    panel_path = tmp_path / "panel.json"
    write_pretty_json(panel_path, panel)
    rows = []
    for name, width, dispatches in (("small", 2, {"example": 1}), ("large", 3, {"example": 1}), ("host", 2, {})):
        directory = tmp_path / name
        directory.mkdir()
        for filename in ("program.py", "program.pt2", "program.mlir", "interface.mlir", "tensors.npz"):
            (directory / filename).write_text(f"{name}/{filename}")
        rows.append({"status": "checked", "directory": name, "overload": "aten.conv2d.default", "mapping": "example",
                     "arguments": 2, "outputs": 1, "input_shapes": [[1, 1, 2, width], [1, 1, 1, 1]],
                     "options": {"stride": [1, 1], "dilation": [1, 1], "groups": 1, "padding": [0, 0]},
                     "origins": [{"obligation": "width"}], "mlir_sha256": sha256_file(directory / "program.mlir"),
                     "interface": {"sha256": sha256_file(directory / "interface.mlir"),
                                   "dispatches": dispatches, "host_ops": 1}})
    report = tmp_path / "report.json"
    write_pretty_json(report, {"study_panel_sha256": canonical_sha256(panel), "cases": rows})
    result = plan(design, panels=[panel_path], operators=report)
    assert set(result["selected"]) == {"op/host", "op/small"}
    assert result["uncovered"] == []
    assert set(result["full_cases"]) == {"op/host", "op/small", "op/large"}
    assert {row["placement"] for row in result["obligations"].values()} == {"host", "mixed"}

    write_pretty_json(panel_path, panel | {"facts_sha256": "different facts"})
    with raises(ValueError, contains=('study panel', 'was not supplied')):
        plan(design, panels=[panel_path], operators=report)


def test_convolution_output_retains_geometry_for_each_padding_mode():
    assert convolution_output((9, 15), (3, 4), (2, 3), (2, 1), (2, 1)) == (5, 5)
    assert convolution_output((9, 15), (3, 4), (2, 3), "valid", (2, 1)) == (3, 4)
    assert convolution_output((9, 15), (3, 4), (1, 1), "same", (2, 1)) == (9, 15)


def test_checked_aten_witness_must_be_packaged(tmp_path):
    from merlin.testgen.workload.functional_gate import _aten

    index, support = tmp_path / "index.json", tmp_path / "support.json"
    write_pretty_json(index, {"cases": []})
    write_pretty_json(support, {"cases": [{"overload": "aten.mm.default", "form": "mm", "status": "checked"}]})
    with raises(ValueError, contains="missing checked ATen case"):
        _aten({}, {}, [], index, support)


def test_declared_quantization_refusal_cannot_shrink_the_gate(tmp_path):
    from merlin.testgen.workload.functional_gate import _quantization, require_complete

    path = tmp_path / "quantization.json"
    refused = {"status": "refused", "recipe_sha256": "a", "parameters": {"observer": "range"}}
    write_pretty_json(path, {"mappings": {"dot": {"arms": [refused]}, "other": {"arms": [], "status": "missing"}}})
    cases, required, excluded = {}, {}, []
    _quantization(cases, required, excluded, path)
    assert not cases and len(required) == 2
    assert all(row["placement"] == "uncovered" for row in required.values())
    assert excluded[0]["recipe_sha256"] == refused["recipe_sha256"]
    accepted = {"schema": "merlin.functional_gate.v1", "uncovered": [], "selected": ["a"],
                "full_cases": {"a": {"covers": ["round"]}}, "obligations": {"round": {}},
                "replay": {"ok": True, "cases": [{"case": "a", "ok": True}]}}
    require_complete(accepted | {"excluded_evidence": [{"family": "aten", "status": "opaque"}]})
    with raises(ValueError, contains="omits requested quantization"):
        require_complete(accepted | {"excluded_evidence": excluded})
    with raises(ValueError, contains="obligations"):
        require_complete(accepted | {"obligations": {"round": {}, "saturate": {}}})
    with raises(ValueError, contains="every selected"):
        require_complete(accepted | {"replay": {"ok": True, "cases": [{"case": "a", "ok": False}]}})
    with raises(ValueError, contains="selection"):
        require_complete(accepted | {"selected": ["a", "a"]})
