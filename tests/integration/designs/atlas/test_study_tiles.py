"""A mixed tile panel must carry both CPU recipes through capture, replay and cache hits."""

import json
from pathlib import Path

import pytest

from merlin.common import cache
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.testgen.workload import study_tiles
from merlin.testgen.workload.study_geometry import rectifier, seeded_probes
from merlin.testgen.workload.study_panel import _seeded_cases, emit_kernels
from merlin.testgen.workload.study_precision import dense_holdout
from merlin.testgen.workload.study_timing import emit_performance
from merlin.verification.numerical import load_program

SPEC = Path(__file__).parents[4] / "examples/designs/atlas/spec"


def _report(design, *, application=False):
    candidates, contracts = {}, []
    for mapping, signature in virtual_tile_signatures(design).items():
        probes = seeded_probes(design, mapping, signature)
        m, n, k = signature.mnk
        contracts.append({"mapping": mapping, "logical_tile_mkn": (m, k, n)})
        phases = {("sample", "decode"): {"invocations": 3, "program": "forward"}}
        precision = [{"mapping": mapping, "mkn": (1, 4 * k, n),
                      "origins": [{"application": "sample", "phase": "decode", "sites": ["project"]}]}]
        for row in _seeded_cases(mapping, signature, probes, precision if application else [], phases, {},
                                 consumer=rectifier(design, mapping, signature)):
            key = f"{mapping}:{'x'.join(map(str, row['shape_mkn']))}"
            candidates[key] = dict(row, covers=sorted(row["covers"]), anchors=[])
    return {"design_sha256": design.sha256, "functional_mapping_contracts": contracts,
            "performance_candidates": candidates, "performance_cover": {"selected_cases": sorted(candidates)}}


def test_unseen_grids_exclude_the_development_panel():
    design = load_design(SPEC)
    report = _report(design)
    seen = {row["grid_mkn"] for row in report["performance_candidates"].values()}
    assert len(report["performance_candidates"]) == 10
    hidden = dense_holdout(design, report)["performance_candidates"]
    assert len(hidden) == 4
    assert all(row["grid_mkn"] not in seen for row in hidden.values())


def test_matrix_consumer_needs_a_route_and_exact_word_semantics(tmp_path, monkeypatch):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement.outlined import dispatches
    from merlin.contracts import scalar

    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    design = load_design(SPEC)
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    lanes = design.software["elementwise_mappings"]
    lanes["rectify"] = lanes.pop("relu")
    flow = design.software["dataflow"]
    flow["engines"]["vpu"].remove("relu")
    flow["engines"]["vpu"].append("rectify")
    # Restrict one matrix engine to a one-way route.
    flow["edges"].remove(["vpu", "tree"])
    report = _report(design)
    selected = [key for key, row in report["performance_candidates"].items() if row.get("consumer") == "rectify"]
    assert len(selected) == 2
    report["performance_cover"]["selected_cases"] = selected
    receipt = emit_kernels(design, report, tmp_path / "mixed")
    for row in receipt["programs"]:
        module = ir.parse((tmp_path / "mixed/lowered" / row["name"] / "interface.mlir").read_text())
        product, lane, *rest = dispatches(module)
        assert product.is_tile and lane.mapping == "rectify" and lane.call.arguments[0] is product.call.results[0]
        assert row["final_check"] and not row["interface"]["host_ops"]
        data = load_program(tmp_path / "mixed/bundle", row["name"], io_only=True)
        if product.mapping in flow["engines"]["tree"]:
            assert not rest and len(data.goldens) == 1
        else:
            final, = rest
            assert final.call.arguments[1] is product.call.arguments[1]
            assert final.call.arguments[2] is lane.call.results[0]
            assert len(data.arguments) == 3 and len(data.goldens) == 2

    first, second = virtual_tile_signatures(design).items()
    flow["edges"] = [pair for pair in flow["edges"] if first[0] not in flow["engines"][pair[0]]]
    assert rectifier(design, *first) is None and rectifier(design, *second) == "rectify"
    # This alternative differs only on negative zero.
    design.numerics["functions"]["relu"] = scalar("relu", [("x", 16, False)], [16, False], "0 if x > 32768 else x")
    assert rectifier(design, *second) is None


def test_unit_scale_pack_checks_byte_order_and_rounding_under_renaming(tmp_path):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement.outlined import dispatches
    from merlin.testgen.qualification.probes import packing_cases

    design = load_design(SPEC)
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    lanes = design.software["elementwise_mappings"]
    lanes["convert"] = lanes.pop("pack_fp8")
    wiring = design.software["dataflow"]["engines"]["vpu"]
    wiring[wiring.index("pack_fp8")] = "convert"
    captures = []
    for seed in (1, 2):
        case, = packing_cases(design, tmp_path / f"pack{seed}", seed=seed)
        _, interface, bundle, name = case
        lane, = dispatches(ir.parse(interface.read_text()))
        assert lane.mapping == "convert"
        result, = load_program(bundle, name, io_only=True).goldens
        assert result.shape == (lanes["convert"]["max_rows"], lanes["convert"]["columns"])
        assert result.tobytes()[:8] == bytes([0, 0, 0x38, 0xba, 0x7e, 0xfe, 0, 8])
        captures.append(result.tobytes())
    assert captures[0] != captures[1]
    lanes.pop("convert")
    with pytest.raises(ValueError, match="no admitted"):
        packing_cases(design, tmp_path / "missing", seed=0)


def test_two_reductions_keep_shared_inputs_and_private_goldens(tmp_path, monkeypatch):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.common.digest import sha256_file
    from merlin.oot.grading.image_panel import check_split, create_panel

    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    monkeypatch.setenv("MERLIN_RTL_FACTS", str(tmp_path))
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MERLIN_EVAL_SEED", "72")
    design = load_design(SPEC)
    report = _report(design, application=True)
    report["performance_cover"]["selected_cases"] = [
        key for key, row in report["performance_candidates"].items() if row["grid_mkn"] in ((2, 1, 1), (2, 3, 1), (1, 4, 1))
    ]
    public, private = tmp_path / "development", tmp_path / "qualification"
    for folder in public, private:
        panel = emit_performance(design, report, folder, development=folder == public)
        bundle = folder / "bundle"
        expected = {"shared-projection": 2, "reduction": 2}
        if folder == private:
            expected.update({"unseen-grid": 4, "application-window": 2})
            assert panel["application_occurrences"] == {"application-window": 3}
        else:
            assert not panel["sources"]
        assert {family: len(rows) for family, rows in panel["families"].items()} == expected
        cases = []
        for family, names in panel["families"].items():
            for name in names:
                data = load_program(bundle, name, io_only=True)
                assert len(data.goldens) == (1 if family in {"unseen-grid", "application-window"} else 2)
                if family == "application-window":
                    assert len(data.arguments) == 8
                elif family == "unseen-grid":
                    assert len(data.arguments) in (4, 6)
                elif family == "shared-projection":
                    assert len(data.arguments) == 3
                else:
                    assert len(data.arguments) == 9
                    # One BF16 tie, followed by cancellation, across three K windows.
                    assert data.goldens[0][0, 0] == 0
                cases.append((name, folder / "lowered" / name / "interface.mlir", bundle, name))
        create_panel(SPEC, Path(__file__), cases, folder / "images.json")
        assert json.loads((folder / "images.json").read_text())["facts_sha256"] == sha256_file(facts)
    check_split(public / "images.json", private / "images.json")
    reused = private / "reused.json"
    create_panel(SPEC, Path(__file__), [cases[-1]], reused, check_panels=[public / "images.json"])
    with pytest.raises(ValueError, match="share a capture"):
        check_split(public / "images.json", reused)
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
    emit_performance(design, report, tmp_path / "again", development=True)
    assert json.loads((tmp_path / "again/package.json").read_text()) == receipt
    entry = cache.lookup("tests", receipt["cache_key"]) / "panel"
    pin = entry / "bundle/pytorch-reference.json"
    pin.unlink()
    pin.write_text("{}")
    with pytest.raises(ValueError, match="changed matrix tile bundle"):
        emit_performance(design, report, tmp_path / "changed", development=True)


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
