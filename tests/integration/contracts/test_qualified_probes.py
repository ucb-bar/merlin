"""ATen probes reach the mapping that they are made for, unless a compiler refuses the form of the dispatch."""

import json
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.qualification.probes import generate


@pytest.mark.parametrize("design", ["atlas", "gemmini", "mx_gemmini"])
def test_placed_aten_probes(design, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("m2m")
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    spec = Path(__file__).resolve().parents[3] / "examples/designs" / design / "spec"
    out = tmp_path / "probes"
    result = generate(load_design(spec), out, seed=7, connected=True)
    assert result["checked"] == result["programs"] > 0
    assert not result["unplaced_requests"]
    programs = json.loads((out / "qualification/programs.json").read_text())
    _check_execution_coverage(spec, out, result, tmp_path, monkeypatch)
    if design == "atlas":
        assert programs["multiply_chain_32_32"]["chains"]["atlas->host->atlas"] == 1
        _check_rounded_chain(load_design(spec), out, programs, monkeypatch)
    elif design == "gemmini":
        assert programs["chain_16_16_16"]["chains"]["gemmini->host->gemmini"] == 1
        assert programs["boundary_16_16_16"]["chains"]["host->gemmini->host"] == 1
        window, = programs["window_2_17"]["dispatches"]
        assert (window["mapping"], window["schedule"]) == ("matmul", "direct_convolution")
        assert programs["dot_33_16_34"]["placements"] == {"matmul": 1}


def _check_rounded_chain(design, out, programs, monkeypatch):
    from merlin.compiler.frontend import ir
    from merlin.oot.grading.image_panel import _program
    from merlin.testgen.qualification.panel import evaluate_device
    from merlin.verification.numerical import load_program

    key = "add_chain_32_32"
    data = load_program(out / "bundle", key, io_only=True)
    text = (out / "qualification" / programs[key]["directory"] / key / "interface.mlir").read_text()
    module = ir.parse(text)
    (source,), _ = evaluate_device(design, module, data.arguments)
    (rounded,), checks = evaluate_device(design, module, data.arguments, propagate=True)
    assert source.tobytes() == data.goldens[0].tobytes() != rounded.tobytes()
    assert len(checks) == 2 and all(check["ok"] for check in checks)

    with pytest.raises(ValueError, match="quantized PyTorch capture"):
        _program(text, design, out, {}, data.arguments, [rounded], pytest.fail)
    monkeypatch.setattr("merlin.testgen.qualification.panel.accepted_device_error", lambda *_: 0.0)
    with pytest.raises(ValueError, match="declared device error"):
        _program(text, design, out, {}, data.arguments, data.goldens, pytest.fail)


def _check_execution_coverage(spec, root, result, tmp_path, monkeypatch):
    from merlin.common.digest import sha256_file
    from merlin.oot.grading import image_panel
    from merlin.testgen.qualification.device import grade_probes

    runner = tmp_path / "runner"
    runner.write_bytes(b"test")
    monkeypatch.setenv("MERLIN_IMAGE_RUNNER", str(runner))
    monkeypatch.setenv("MERLIN_IMAGE_RUNNER_SHA256", sha256_file(runner))
    monkeypatch.setenv("MERLIN_IMAGE_CHECKER", "unused")
    monkeypatch.setenv("MERLIN_RTL_FACTS", str(tmp_path))
    (tmp_path / "facts.json").write_text("{}")

    def grade(compiler, panel, spec, checker, runner, out):
        record, cases = image_panel.load_panel(panel)
        if load_design(spec).software.get("timing", {}).get("register_holds"):
            assert record["facts_sha256"] == sha256_file(tmp_path / "facts.json")
        else:
            assert "facts_sha256" not in record
        out.mkdir()
        verdict = {"cases": {key: {"passed": i != 0} for i, key in enumerate(cases)}}
        (out / "verification.json").write_text(json.dumps(verdict))
        return verdict

    monkeypatch.setattr(image_panel, "grade", grade)
    coverage = grade_probes(spec, None, root, tmp_path / "grade")
    assert not coverage["passed"] and len(coverage["failed_or_unmeasured"]) == 1
    assert coverage["unplaced"] == sorted({name for name, _ in result["unplaced_requests"]})
    assert len(coverage["executed_exact"]) + len(coverage["unplaced"]) + 1 == result["programs"]
    _, cases = image_panel.load_panel(tmp_path / "grade/image-panel.json")
    interface, _, _ = next(iter(cases.values()))
    interface.unlink()
    interface.write_text("stale interface")
    with pytest.raises(ValueError, match="interface changed"):
        grade_probes(spec, None, root, tmp_path / "stale")


def test_timed_interface_probes_require_the_same_facts_as_bound_programs(tmp_path, monkeypatch):
    from merlin.testgen.qualification import device

    spec = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    monkeypatch.delenv("MERLIN_RTL_FACTS", raising=False)
    with pytest.raises(ValueError, match="MERLIN_RTL_FACTS"):
        device.run(spec, None, tmp_path, seed=7, runner=None, pin="", checker=None)


def test_compiler_accepting_only_raw_products_does_not_earn_bias_credit(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("m2m")
    from merlin.oot.repository.scaffold import create
    from merlin.testgen.qualification.panel import qualify

    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    repo = tmp_path / "compiler"
    design = load_design(spec)
    create(repo, target=design.name, flavor="xdsl", levels=["commands", "isa"], design=spec,
           input="merlin.placed", accepts=("dispatch",), outlined_dispatches=True)
    out = tmp_path / "probes"
    report = generate(design, out, seed=7, repository=repo, connected=True)
    assert report["checked_with_dispatch"] == report["programs"] - 1
    assert report["unplaced_requests"] == [["bias_16_16_16", "matmul"], ["window_2_17", "matmul"]]
    assert "direct_convolution" in report["mapping_decisions"]["window_2_17"]["matmul"]["reason"]
    window = json.loads((out / "qualification/programs.json").read_text())["window_2_17"]
    assert window["excluded_schedules"] == {"matmul": ["direct_convolution"]}
    assert "matmul" not in window["excluded_forms"]
    assert "dispatch_bias" in report["mapping_decisions"]["bias_16_16_16"]["matmul"]["reason"]
    result = qualify(design, out / "bundle", tmp_path / "covers", covers=4)
    assert not result["refused"]
    bias = json.loads((tmp_path / "covers/programs.json").read_text())["bias_16_16_16"]
    assert bias["forms"] == {"dispatch_bias": 1}
    assert any(trial["forms"] == ["dispatch"] for trial in bias["covers"]["trials"])
