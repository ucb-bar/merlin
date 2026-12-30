"""Distinguish refused modules, checked host programs and dispatch witnesses."""

import json

import pytest

from merlin.cli import main
from merlin.common.paths import repo_root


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


def test_checked_host_output_does_not_satisfy_require_dispatch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec = repo_root() / "examples/designs/atlas/spec"
    out = tmp_path / "host"
    args = ["design", "module-tests", str(spec), "--module", "softmax", "--seed", "11",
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
    variant = "tile_dynamic" if mapping == "mxu1_matmul" else None
    with pytest.raises(ValueError, match="recipe"):
        run_modules(design, tmp_path / "invalid", names=names, mapping=mapping, recipe="unknown")
    for folder in (tmp_path / "first", tmp_path / "again"):
        report = run_modules(design, folder, names=names, mapping=mapping, recipe=variant)
        assert report["summary"]["checked_with_dispatch"] == len(names)
        for name, count in zip(names, [4, 1, 4, 1, 2], strict=True):
            row = report["modules"][name]
            assert row["source"] == "torchao" and row["checked_placements"] == {mapping: count}
            assert row["recipe"] == (variant or "tensor")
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
        if variant:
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
    args = ["design", "module-tests", str(source), "--image-runner", str(runner), "--mapping", "mxu1_matmul"]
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
    args_bound = _bound_inputs(interface, digest, bundle, program, data.arguments)
    assert args_bound[0].shape == data.arguments[0].T.shape
    with pytest.raises(ValueError, match="lowering changed"):
        _bound_inputs(interface, "0" * 64, bundle, program, data.arguments)
    host = tmp_path / "host"
    assert main([*args, "--module", "softmax", "--tolerance", "0.0625", "--out", str(host)]) == 1
    assert not (host / "image-panel.json").exists()
