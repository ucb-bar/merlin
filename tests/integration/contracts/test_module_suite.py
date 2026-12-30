"""Distinguish refused modules, checked host programs and dispatch witnesses."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from merlin.cli import main
from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.testgen.modules.suite import run_modules


def test_capture_refusal_does_not_erase_a_placement(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    capture = pytest.importorskip("m2m.capture")
    original = capture.capture

    def refuse_one(workload, **kwargs):
        if workload.parent.name == "image_stem":
            raise ValueError("test refusal")
        return original(workload, **kwargs)

    monkeypatch.setattr(capture, "capture", refuse_one)
    spec = repo_root() / "examples/designs/gemmini/spec"
    out = tmp_path / "suite"
    args = ["design", "module-tests", str(spec), "--seed", "11", "--out", str(out)]
    assert main([*args, "--module", "image_stem", "--module", "matmul_edges"]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["complete"] and report["device_execution"] == "unmeasured"
    assert report["summary"]["module_refusals"] == 1
    assert report["modules"]["image_stem"]["stage"] == "capture"
    assert report["modules"]["matmul_edges"]["checked_with_dispatch"] == 1
    assert main([*args, "--module", "image_stem"]) == 2  # Refuse to overwrite.
    assert json.loads((out / "report.json").read_text()) == report


@pytest.mark.parametrize(("name", "mappings"), [
    ("atlas", {"mxu0_matmul", "bias", "scale", "tanh"}), ("mx_gemmini", {"projection", "add", "multiply", "vpu_scalar"})])
def test_a_module_reaches_the_matmul_and_the_vector_unit(tmp_path, name, mappings):
    """The suite computes each placed operation again as the device does it, and finds the errors within the limits."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec, out = repo_root() / "examples/designs" / name / "spec", tmp_path / "suite"
    assert main(["design", "module-tests", str(spec), "--module", "gelu_layer", "--seed", "11",
                 "--out", str(out), "--tolerance", "0.0625", "--require-dispatch"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert {mapping for mapping, row in report["operations"].items() if row["status"] == "placed"} == mappings
    program, = json.loads((out / "gelu_layer/qualification/programs.json").read_text()).values()
    computed = program["device_arithmetic"]
    assert Counter(row["mapping"] for row in computed) == report["modules"]["gelu_layer"]["checked_placements"]
    product, = [row for row in computed if row["mapping"] in report["available_profiles"]]
    assert 0 < product["tile_rel_l2"] <= product["maximum"]


def test_each_matmul_mapping_runs_on_numbers_that_it_admits(tmp_path, monkeypatch):
    """Placement prefers one of the two matmul units of Atlas. The other one takes no subnormal FP8 numbers."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    from merlin.oot.grading.image_panel import load_panel
    from merlin.testgen.modules.suite import pin_images

    spec = repo_root() / "examples/designs/atlas/spec"
    out = tmp_path / "suite"
    report = run_modules(load_design(spec), out, names=["matmul_edges"], tolerance=0.0625)
    assert {name: report["operations"][name]["status"] for name in ("mxu0_matmul", "mxu1_matmul")} == {
        "mxu0_matmul": "placed", "mxu1_matmul": "placed"}

    runner = tmp_path / "runner"
    runner.write_bytes(b"pinned test runner")
    (tmp_path / "facts.json").write_text("{}")
    monkeypatch.setenv("MERLIN_RTL_FACTS", str(tmp_path))
    pin_images(spec, out, runner, report)
    _, cases = load_panel(out / "image-panel.json")
    assert len(cases) == 2
    assert {program for _, _, program in cases.values()} == {"matmul_edges"}
    assert {bundle.parent.name for _, bundle, _ in cases.values()} == set(report["modules"])
    for interface, _, _ in cases.values():
        final = json.loads(interface.with_name("lowering.json").read_text())["check"]["final"]
        assert final["rewrite_words"]["capture"] != final["rewrite_words"]["placed"]


@pytest.mark.parametrize("limits", [{}, {"projection": 2.0**-10}])
def test_a_device_error_above_the_limit_fails_the_program(tmp_path, limits):
    """The matmul of MX-Gemmini rounds more than PyTorch does. Without a limit it has to be exact."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    design = deepcopy(load_design(repo_root() / "examples/designs/mx_gemmini/spec"))
    design.application["acceptance"]["device_errors"]["maximum"] = limits
    report = run_modules(design, tmp_path / "suite", names=["matmul_edges"], tolerance=0.0625)
    failure = report["modules"]["matmul_edges"]["failures"]["matmul_edges"]
    assert failure.startswith("above the error limit of the design: projection")
    assert report["operations"]["projection"]["status"] != "placed"


def test_checked_host_output_does_not_satisfy_require_dispatch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec = repo_root() / "examples/designs/atlas/spec"
    out = tmp_path / "host"
    args = ["design", "module-tests", str(spec), "--module", "max_pool", "--seed", "11",
            "--out", str(out), "--tolerance", "0.0625", "--require-dispatch"]
    assert main(args) == 1
    summary = json.loads((out / "report.json").read_text())["summary"]
    assert summary["checked"] == 1 and summary["checked_with_dispatch"] == 0


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_module_uses_the_bound_quantizer_and_cached_interface(tmp_path, monkeypatch, mapping):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("m2m.quantize.authored")
    from dataclasses import replace

    from m2m.workload import load_workload

    from merlin.contracts import load_design
    from merlin.testgen.modules.suite import run_modules
    from merlin.testgen.qualification import panel

    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    design = load_design(repo_root() / "examples/designs/atlas/spec")
    views = ("software", "numerics", "configuration", "isa", "application")
    design = replace(design, **{key: dict(getattr(design, key), target="laboratory") for key in views})
    names = ["relu_feed_forward", "attention_scores", "scaled_dot_product_attention", "dot_relu_add", "pointwise_conv"]
    variant = "tile_dynamic" if mapping == "mxu1_matmul" else "tensor"
    with pytest.raises(ValueError, match="recipe"):
        run_modules(design, tmp_path / "invalid", names=names, mapping=mapping, recipe="unknown")
    for folder in (tmp_path / "first", tmp_path / "again"):
        report = run_modules(design, folder, names=names, mapping=mapping, recipe=variant)
        assert report["summary"]["checked_with_dispatch"] == len(names)
        for name, count in zip(names, [4, 1, 4, 1, 2], strict=True):
            row = report["modules"][name]
            assert row["source"] == "torchao"
            assert {key: value for key, value in row["checked_placements"].items()
                    if key in report["available_profiles"]} == {mapping: count}
            assert row["recipe"] == variant
            outputs = row["fp32_comparison"][name]
            assert len(outputs) == (2 if name == "dot_relu_add" else 1)
            assert all(metric["rel_l2"] > 0 and metric["tile_rel_l2"] > 0 for metric in outputs)
            workload = load_workload(folder / name / "workload")
            source, = workload.build()
            calibration, = workload.build(seed=row["calibration_seed"])
            assert not torch.equal(calibration.inputs[0], source.inputs[0])
            assert all(x.dtype == torch.float32 for x in source.inputs)
            if name == "relu_feed_forward":
                assert source.inputs[0].ndim == 3
            recipe = json.loads((folder / name / "bundle/recipe.json").read_text())
            assert recipe["design_sha256"] == design.sha256 and recipe["mapping"] == mapping
        sites = json.loads((folder / names[0] / "sources" / names[0] / "annotations.json").read_text())
        assert [site["status"] for site in sites] == ["replaced", "replaced"]
        if variant == "tile_dynamic":
            attention = folder / "scaled_dot_product_attention/sources/scaled_dot_product_attention"
            sites = json.loads((attention / "annotations.json").read_text())
            assert [s["role"] for s in sites] == ["qk", "pv"]
        monkeypatch.setattr(panel, "_build", lambda *_: pytest.fail("recompiled the same placed module"))


def test_program_panel_requires_complete_dispatch_and_pins_the_lowering(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("m2m.capture")
    from merlin.oot.grading.image_panel import _bound_inputs, create_panel, load_panel
    from merlin.verification.numerical import load_program

    source = repo_root() / "examples/designs/atlas/spec"
    runner = tmp_path / "runner"
    runner.write_bytes(b"pinned test runner")
    (tmp_path / "facts.json").write_text("{}")
    monkeypatch.setenv("MERLIN_RTL_FACTS", str(tmp_path))
    args = ["design", "module-tests", str(source), "--image-runner", str(runner), "--mapping", "mxu1_matmul", "--recipe", "tensor"]
    out = tmp_path / "complete"
    name = "relu_feed_forward"
    assert main([*args, "--module", name, "--out", str(out)]) == 0
    record, cases = load_panel(out / "image-panel.json")
    interface, bundle, program = cases[name]
    digest = record["cases"][name]["lowering_sha256"]
    selected = [(name, interface, bundle, program)]
    split = tmp_path / "split.json"
    create_panel(source, runner, selected, split, programs=True, split_before={name: [1]})
    pinned, same = load_panel(split)
    assert same == cases and pinned["cases"][name]["split_before"] == [1]
    assert pinned["cases"][name]["lowering_sha256"] == digest
    mixed = tmp_path / "panels/development.json"
    timed = [("timed", interface, bundle, program)]
    create_panel(source, runner, timed, mixed, programs=True, check_panels=[split])
    mixed_record, entries = load_panel(mixed)
    assert entries == {name: cases[name], "timed": cases[name]}
    assert "check_only" not in mixed_record["cases"]["timed"]
    check = mixed_record["cases"][name]
    assert check["check_only"] and check["lowering_sha256"] == digest and check["split_before"] == [1]
    with pytest.raises(ValueError, match="duplicate"):
        create_panel(source, runner, selected, tmp_path / "duplicate.json", check_panels=[split])
    with pytest.raises(ValueError, match="different design, runner or RTL facts"):
        create_panel(source, tmp_path / "facts.json", timed, tmp_path / "stale.json", check_panels=[split])
    with pytest.raises(ValueError, match="selected program"):
        create_panel(source, runner, selected, split, programs=True, split_before={"missing": [1]})
    data = load_program(bundle, program, io_only=True)
    args_bound, rewrite = _bound_inputs(interface, digest, bundle, program, data.arguments)
    assert rewrite is None
    assert args_bound[0].shape == data.arguments[0].T.shape
    with pytest.raises(ValueError, match="lowering changed"):
        _bound_inputs(interface, "0" * 64, bundle, program, data.arguments)
    host = tmp_path / "host"
    assert main([*args, "--module", "max_pool", "--tolerance", "0.0625", "--out", str(host)]) == 1
    assert not (host / "image-panel.json").exists()
