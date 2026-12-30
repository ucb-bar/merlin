"""The archived comparison belongs exclusively to the frozen evaluator."""

import json
import sys
from dataclasses import replace

import pytest

from merlin.agent.config import ConfigError, load_config, read_settings, settings_digest
from merlin.agent.experiments import recipes
from merlin.agent.preflight import declared_inputs, require_timing_baselines, reusable_inputs
from merlin.common.paths import repo_root

ROOT = repo_root() / "examples/experiments"
HISTORICAL = {
    "MERLIN_HISTORICAL_FIXTURES": "cases.json",
    "MERLIN_HISTORICAL_TIMING_REFERENCE": None,
    "MERLIN_HISTORICAL_CAPTURES": "summary.json",
}


def test_generic_study_needs_no_archive(monkeypatch, tmp_path):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    monkeypatch.setitem(sys.modules, "merlin.oot.grading.archive", None)
    monkeypatch.setitem(sys.modules, "merlin.oot.grading.historical_cases", None)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"environment": {key: "unavailable" for key in HISTORICAL}}))
    for key in HISTORICAL:
        monkeypatch.setenv(key, str(tmp_path / "unavailable"))
    for path in ROOT.glob("*/*.yaml"):
        settings = read_settings(path)
        assert "MERLIN_HISTORICAL_" not in json.dumps(settings)
        assert all("historical" not in arm["final"] for arm in recipes.preview(settings)["configurations"])
    path = ROOT / "full/el3-optimizer.yaml"
    assert not reusable_inputs(path, receipt)
    require_timing_baselines(path, {})


@pytest.mark.parametrize("name", ["el3-no-cca", "el3-team-no-cca", "el3-optimizer"])
def test_historical_comparison_is_private_and_final(monkeypatch, tmp_path, name):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    path = tmp_path / "study.yaml"
    path.write_text((ROOT / f"full/{name}.yaml").read_text())
    original = read_settings(path)
    digest = settings_digest(path)
    files = declared_inputs(path)["files"]
    inputs = {key: tmp_path / key for key in HISTORICAL}
    for key, value in inputs.items():
        monkeypatch.setenv(key, str(value))
    assert not set(inputs.values()).intersection(load_config(path).private_inputs)
    path.write_text(path.read_text() + "\nhistorical_comparison: reference\n")
    settings = read_settings(path)
    assert settings_digest(path) != digest
    assert declared_inputs(path)["files"] == files | HISTORICAL
    assert settings["defer_final"]
    assert settings["run"]["task"] == original["run"]["task"]
    assert settings["run"]["stages"] == original["run"]["stages"]
    config = load_config(path)
    assert set(inputs.values()) <= set(config.private_inputs)
    tier, = [tier for tier in config.tiers if tier.name == "historical"]
    assert tier.final and "--paired" in tier.argv and "--historical-reference-env" in tier.argv
    for argv in (tier.argv, ("grade-panel", "--kind=historical"), ("grade-panel", "--kind", "historical"),
                 ("grade-panel", "--historical-reference-env=REFERENCE")):
        leaked = replace(tier, name="other", argv=argv, final=False)
        with pytest.raises(ConfigError, match="historical comparisons require a final tier"):
            replace(config, tiers=(*config.tiers, leaked)).validate()
    if name == "el3-optimizer":
        with pytest.raises(ConfigError, match="MERLIN_HISTORICAL_TIMING_REFERENCE"):
            require_timing_baselines(path, {})


def test_archive_rejects_other_designs_and_unsupported_settings(monkeypatch, tmp_path):
    path = tmp_path / "study.yaml"
    source = (ROOT / "full/el3-optimizer.yaml").read_text()
    for name, option in (("full/el3-optimizer", "true"), ("pilots/compiler-smoke", "reference"),
                         ("pilots/coordination-solo", "reference"), ("pilots/scheduling-single-shape", "reference")):
        path.write_text((ROOT / f"{name}.yaml").read_text() + f"\nhistorical_comparison: {option}\n")
        with pytest.raises(ConfigError, match="historical_comparison"):
            read_settings(path)
    path.write_text(source + "\nhistorical_comparison: reference\n")
    sim = tmp_path / "examples/designs/independent/sims/cycle-approx.json"
    sim.parent.mkdir(parents=True)
    sim.write_text(json.dumps({"target": "independent", "evaluation": {"suite": "compiler-panels"}}))
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "independent")
    monkeypatch.setattr(recipes, "repo_root", lambda: tmp_path)
    with pytest.raises(ConfigError, match="different design"):
        read_settings(path)
