"""The same source operation can have different numerical and shape admission."""

import json
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.qualification.probes import generate


@pytest.mark.parametrize("design", ["atlas", "gemmini"])
def test_placed_aten_probes(design, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("m2m")
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    spec = Path(__file__).resolve().parents[3] / "examples/designs" / design / "spec"
    out = tmp_path / "probes"
    result = generate(load_design(spec), out, seed=7, connected=True)
    assert result["checked"] == result["programs"] > 0
    programs = json.loads((out / "qualification/programs.json").read_text())
    if design == "atlas":
        assert programs["multiply_chain_32_32"]["chains"]["atlas->host->atlas"] == 1
        outcomes = result["mapping_decisions"]
        assert "double round" in outcomes["multiply_small_32_32"]["scale"]["reason"]
        assert "shape" in outcomes["multiply_large_33_32"]["scale"]["reason"]
        assert programs["multiply_large_32_32"]["placements"] == {"scale": 1}
        assert not programs["multiply_small_32_32"]["placements"]
        assert not programs["multiply_large_33_32"]["placements"]
    else:
        assert programs["chain_16_16_16"]["chains"]["gemmini->host->gemmini"] == 1
        assert programs["boundary_16_16_16"]["chains"]["host->gemmini->host"] == 1
        assert not result["unplaced_requests"]
        window, = programs["window_2_17"]["dispatches"]
        assert (window["mapping"], window["schedule"]) == ("matmul", "direct_convolution")
        assert programs["dot_33_16_34"]["placements"] == {"matmul": 1}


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
