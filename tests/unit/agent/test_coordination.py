"""Coordination measures and assignments follow the selected design and enabled tiers."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from merlin.agent.config import ConfigError, read_settings
from merlin.agent.experiments import recipes
from merlin.agent.preflight import require_timing_baselines
from merlin.common.paths import repo_root
from merlin.contracts.io import load_design, write_design
from merlin.contracts.isa.operands import commands
from merlin.testgen.workload.study_panel import plan
from merlin.tools.circt.facts import FactSet

EXAMPLES = repo_root() / "examples"
PILOT = EXAMPLES / "experiments/pilots/coordination-specialists.yaml"


@pytest.fixture
def changed():
    design = deepcopy(load_design(EXAMPLES / "designs/gemmini/spec"))
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "mosaic"
    for group in ("mappings", "readout_bindings"):
        entries = design.software[group]
        entries["blockdot"] = entries.pop("matmul")
    for names in design.software["dataflow"]["engines"].values():
        if "matmul" in names:
            names[names.index("matmul")] = "blockdot"
    for case in design.application["matmuls"]:
        case["mapping"] = "blockdot"
    for region in design.software["region_mappings"].values():
        if region.get("products") == "matmul":
            region["products"] = "blockdot"
    for paths in (design.software["readout_bindings"]["blockdot"], design.numerics["readouts"]):
        paths["narrow"] = paths.pop("scaled")
    for _, _, _, form in commands(design.isa):
        for mode in form.get("reductions", {}).get("cases", ()):
            if mode["readout"] == "scaled":
                mode["readout"] = "narrow"
    mapping = design.software["mappings"]["blockdot"]
    mapping["tile"] = [8, 6, 4]
    design.software["memories"][mapping["operand_storage"]]["bytes"] = 32768
    mover, = design.software["transfers"].values()
    mover["load"]["max_row_bytes"] = 32
    return replace(design, rtl=(design.name, "test"))


def test_coordination_on_changed_geometry(changed, tmp_path, monkeypatch):
    directory = tmp_path / "examples/designs" / changed.name
    write_design(changed, directory / "spec")
    sim = directory / "sims/cycle-approx.json"
    sim.parent.mkdir()
    sim.write_text(json.dumps({"target": changed.name, "evaluation": {"suite": "compiler-panels", "rtl": "check"}}))
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", changed.name)
    monkeypatch.setattr(recipes, "repo_root", lambda: tmp_path)
    run = read_settings(PILOT)["run"]
    cases = {}
    for tier in run["grader"]["tiers"]:
        if tier.get("measure"):
            argv = tier["argv"]
            cases[argv[argv.index("--kind") + 1]] = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--case"]
    assert cases["dense"] == ["blockdot:7x32x32", "blockdot:8x32x32", "blockdot:9x32x32", "blockdot:1x512x7"]
    assert cases["performance"] == ["int8_blockdot_8x4x6", "int8_blockdot_7x3x5"]
    FactSet(*changed.rtl, {}).write(tmp_path / "facts.json")
    report = plan(changed, tmp_path, [])
    assert set(cases["dense"]) <= set(report["performance_cover"]["selected_cases"])

    dense = tmp_path / "dense.json"
    dense.write_text(json.dumps({"selected_cases": cases["dense"]}))
    timing = tmp_path / "panel.json"
    timing.write_text(json.dumps({"families": {"int8-readout": cases["performance"]}}))
    env = {"MERLIN_PERFORMANCE_PANEL": str(dense), "MERLIN_STUDY_TIMING_PANEL": str(tmp_path)}
    require_timing_baselines(PILOT, env)
    timing.write_text(json.dumps({"families": {"other": cases["performance"]}}))
    with pytest.raises(ConfigError, match="missing cases"):
        require_timing_baselines(PILOT, env)
    dense.write_text(json.dumps({"selected_cases": []}))
    with pytest.raises(ConfigError, match="blockdot:1x512x7"):
        require_timing_baselines(PILOT, env)


def test_specialists_follow_active_measures(changed):
    run = {"stages": [{"tiers": ["selected"], "objective": {}}], "budget": {"max_total_tokens": 123},
           "grader": {"tiers": [{"name": name, "measure": True, "argv": ["--kind", "dense"]}
                                for name in ("inactive", "selected")]}}
    recipes._coordination(run, changed, "specialists")
    stage, = run["stages"]
    assert stage["case_tiers"] == [["selected"]] and stage["arms"] == 1
    assert stage["objective"] == {"tier": "selected", "also": []}
    assert run["budget"]["max_total_tokens"] == 123


@pytest.mark.parametrize("missing", ["transfers", "readout_bindings"])
def test_refuse_missing_coordination_capabilities(changed, missing):
    settings, _ = recipes._settings_stack(recipes._DEFAULTS / "coordination.yaml")
    changed.software[missing].clear()
    changed.software["region_mappings"].clear()  # a region needs the readouts that this test removes
    with pytest.raises(ConfigError, match="no supported"):
        recipes._coordination(settings["run"], changed, "specialists")
