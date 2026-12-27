"""Study controls apply to a pinned inline evaluator and an isolated run directory."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from merlin.agent.config import ConfigError, load_config, read_settings, settings_digest
from merlin.agent.study import launch_output, load_study
from merlin.common import experiment, paths


ROOT = Path(__file__).resolve().parents[3] / "examples/experiments"
SIMS = sorted((ROOT.parent / "designs").glob("*/sims/cycle-approx.json"))
SMOKE_SUITES = {"compiler-panels", "image-panels", "profiled-panels"}


def suite_of(sim):
    return json.loads(sim.read_text()).get("evaluation", {}).get("suite")


@pytest.mark.parametrize("sim", SIMS, ids=lambda path: path.parents[1].name)
def test_same_smoke_recipe_resolves_each_spec(tmp_path, monkeypatch, sim):
    design = sim.parents[1].name
    suite = suite_of(sim)
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", design)
    path = ROOT / "pilots/compiler-smoke.yaml"
    if suite not in SMOKE_SUITES:
        with pytest.raises(ConfigError, match="compatible evaluator"):
            read_settings(path)
        return
    assert experiment.source_of(path) == (design, "compiler-smoke")
    study = load_study(path, out=tmp_path)
    config = load_config(study.run_config)
    assert config.inputs["DESIGN"] == ROOT.parent / "designs" / design / "spec"
    assert config.oot.target == design
    if suite != "compiler-panels":
        with pytest.raises(ConfigError, match="compatible evaluator"):
            read_settings(ROOT / "full/el3-no-cca.yaml")


def test_versioned_output_is_atomic_and_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "run_id", lambda: "20260101T000000Z")
    path = tmp_path / "small.yaml"
    launch = (ROOT / "full/el3-no-cca.yaml").read_text().replace("repeats: 1", "repeats: 2")
    path.write_text(launch.replace("version: 2", f"root: {tmp_path}/results, version: 3"))
    raw = read_settings(path)
    proposed = load_study(path)
    assert proposed.repeats == 2
    assert proposed.out == tmp_path / "results/runs/20260101T000000Z-small-v3"
    assert not proposed.out.exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        folders = set(pool.map(lambda _: launch_output(path, raw, reserve=True), range(8)))
    assert proposed.out in folders and len(folders) == 8
    digest = settings_digest(path)
    path.write_text(launch)
    assert settings_digest(path) != digest
    for change in ("output: {version: false}", "outpt: {}", "run: {}", "output: {bad: 7}"):
        path.write_text(launch.replace("output: {version: 2}", change))
        with pytest.raises(ConfigError):
            load_study(path)


def test_all_compiler_protocols_share_the_task_and_pin_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    from merlin.agent.preflight import _prompt_digests
    from merlin.agent.prompts import text

    root = Path(__file__).resolve().parents[3] / "examples/experiments"
    for path in root.glob("*/*.yaml"):
        load_study(path, out=tmp_path)
        raw = read_settings(path)
        if not isinstance(raw.get("run"), dict) or raw["run"].get("loop") != "compiler":
            continue
        for variant in (None, *raw.get("runs", {})):
            from merlin.agent.config import read_run_settings

            run = read_run_settings(path, variant=variant)
            assert not {"prompt", "instructions", "prompt_file", "instructions_file"} & run.get("task", {}).keys()
            if "arms" in raw and path.parent.name != "shared":
                assert "compiler" in _prompt_digests(path, variant=variant)
    for name in ["full/el3-no-cca", "full/el3-team-no-cca", "pilots/compiler-smoke"]:
        cfg = load_config(root / f"{name}.yaml", run_dir=root.parents[1] / "out/tests" / name)
        assert cfg.task == text("turns/compiler")


def test_preview_shows_only_the_intended_increment(monkeypatch, capsys):
    import json
    from merlin.agent.cli import main

    monkeypatch.delenv("MERLIN_EXPERIMENT_DESIGN", raising=False)
    command = ["describe", str(ROOT / "full/el3-add-tools.yaml"), "--design", "gemmini"]
    assert main(command) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runs"] == 4
    baseline, *increments = plan["arms"]
    tools = set(baseline["tools"])
    assert not tools.intersection({"schedule", "transformations", "cca"})
    for arm, addition in zip(increments, ("schedule", "transformations", "cca"), strict=True):
        tools.add(addition)
        assert set(arm["tools"]) == tools
        assert arm["stages"] == baseline["stages"] and arm["final"] == baseline["final"]
    assert main([*command, "--expanded"]) == 0
    assert "MERLIN_EXPERT_CATALOG" in json.loads(capsys.readouterr().out)["preparation"]["files"]
    assert main(["describe", str(ROOT / "pilots/compiler-smoke.yaml")]) == 2
    assert "--design" in capsys.readouterr().err


def test_single_document_cannot_substitute_an_external_run_or_grader(tmp_path):
    source = (ROOT / "full/el3-no-cca.yaml").read_text()
    path = tmp_path / "study.yaml"
    for change in ("run: other.yaml", "prompt: custom", "grader: custom"):
        path.write_text(source.replace("level: 3", "level: 3, " + change))
        with pytest.raises(ConfigError):
            read_settings(path)


def test_launch_respects_the_declared_start(capsys):
    from merlin.agent.cli import main

    assert main(["study", str(ROOT / "pilots/coordination-solo.yaml")]) == 2
    assert "--continue-from" in capsys.readouterr().err
    assert main(["study", str(ROOT / "full/el3-no-cca.yaml"), "--continue-from", ".", "HEAD"]) == 2
    assert "start: fresh" in capsys.readouterr().err


@pytest.mark.parametrize("design", [sim.parents[1] for sim in SIMS if suite_of(sim) in SMOKE_SUITES],
                         ids=lambda path: path.name)
def test_controller_policy_is_a_study_restriction(monkeypatch, tmp_path, design):
    from merlin.agent.experiments.recipes import preview
    from merlin.contracts import load_design

    rows = load_design(design / "spec").isa["instructions"]
    commands = {op["id"] for op in rows}
    controlled = {op["id"] for op in rows if op.get("hw_ctrl")}
    blocked = {op["id"] for op in rows if op.get("compiler_use", {}).get("policy") == "forbidden"}
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", design.name)
    path = ROOT / "pilots/compiler-smoke.yaml"
    default = preview(read_settings(path))["compiler_use"]
    assert set(default["hw_ctrl"]) == controlled
    assert set(default["forbidden"]) == blocked
    assert set(default["allowed"]) == commands - blocked
    custom = tmp_path / "software-only.yaml"
    custom.write_text(path.read_text() + "\nexclude_hw_ctrl: true\n")
    limited = preview(read_settings(custom))["compiler_use"]
    assert set(limited["forbidden"]) == blocked | controlled
    assert set(limited["allowed"]) == commands - blocked - controlled
    cfg = load_config(custom)
    assert cfg.exclude_hw_ctrl
    from merlin.agent.nodes.tools import BrokerLaunch
    from merlin.agent.preflight import _prompt_digests
    from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

    assert "controller_policy" in _prompt_digests(custom)
    broker = BrokerLaunch(tmp_path, (), tmp_path / "broker.log", exclude_hw_ctrl=cfg.exclude_hw_ctrl)
    assert broker.server([]).env[EXCLUDE_HW_CTRL] == "1"
    custom.write_text(path.read_text() + '\nexclude_hw_ctrl: "false"\n')
    with pytest.raises(ConfigError, match="exclude_hw_ctrl"):
        read_settings(custom)
