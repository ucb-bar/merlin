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
    assert config.oot.output == ("device_image" if suite == "image-panels" else "llvm")
    if suite != "compiler-panels":
        with pytest.raises(ConfigError, match="compatible evaluator"):
            read_settings(ROOT / "full/el3-no-cca.yaml")


@pytest.mark.parametrize("sim", [file for file in SIMS if suite_of(file) in ("image-panels", "profiled-panels")],
                         ids=lambda path: path.parents[1].name)
def test_standalone_panels_support_timed_framework_studies(tmp_path, monkeypatch, sim):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", sim.parents[1].name)
    path = ROOT / "full/el2-framework.yaml"
    study = load_study(path, out=tmp_path)
    config = load_config(study.run_config)
    assert study.authoring_seconds == 14400 and study.defer_final
    assert config.codex.helpers == 0 and config.codex.ignore_user_config
    assert config.oot.author_lowering and config.seed is None
    assert not any("--min-case-speedup" in tier.argv for tier in config.tiers)
    assert {tier.name for tier in config.tiers if tier.final} == {"heldout"}
    assert config.budget.plateau_rounds == 0 and not config.budget.accept_author_stop
    assert read_settings(ROOT / "pilots/el2-dispatch.yaml")["run"]["task"]["tool_inputs"]["lower"]["bundle"] == (
        "$" + json.loads(sim.read_text())["evaluation"]["development"]
    )
    with pytest.raises(ConfigError, match="one EL2"):
        read_settings(ROOT / "full/el3-optimizer.yaml")


@pytest.mark.parametrize("sim", [file for file in SIMS if suite_of(file) in ("image-panels", "profiled-panels")],
                         ids=lambda file: file.parents[1].name)
def test_pilot_preflight_requires_the_design_derived_tile_form(tmp_path, monkeypatch, sim):
    from merlin.agent.preflight import _check_public_catalogs

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", sim.parents[1].name)
    study = load_study(ROOT / "pilots/compiler-smoke.yaml", out=tmp_path)
    catalog = tmp_path / "catalog.json"
    environment = {"MERLIN_DEVELOPMENT_DISPATCH_CATALOG": catalog}
    required = ["dispatch_tile"]
    if suite_of(sim) == "image-panels":
        required.append("dispatch_elementwise")
        catalog.write_text(json.dumps({"scaffold_accepts": ["dispatch_tile"]}))
        with pytest.raises(ValueError, match="initial dispatch forms"):
            _check_public_catalogs(environment, study.run_configs)
    catalog.write_text(json.dumps({"scaffold_accepts": required}))
    _check_public_catalogs(environment, study.run_configs)
    catalog.write_text(json.dumps({"scaffold_accepts": ["dispatch"]}))
    with pytest.raises(ValueError, match="initial dispatch forms"):
        _check_public_catalogs(environment, study.run_configs)


def test_versioned_output_is_atomic_and_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "run_id", lambda: "20260101T000000Z")
    path = tmp_path / "small.yaml"
    launch = (ROOT / "full/el3-no-cca.yaml").read_text().replace("repeats: 1", "repeats: 2")
    path.write_text(launch.replace("version: 3", f"root: {tmp_path}/results, version: 4"))
    raw = read_settings(path)
    proposed = load_study(path)
    assert proposed.repeats == 2
    assert proposed.out == tmp_path / "results/runs/20260101T000000Z-small-v4"
    assert not proposed.out.exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        folders = set(pool.map(lambda _: launch_output(path, raw, reserve=True), range(8)))
    assert proposed.out in folders and len(folders) == 8
    digest = settings_digest(path)
    path.write_text(launch)
    assert settings_digest(path) != digest
    for change in ("output: {version: false}", "outpt: {}", "run: {}", "output: {bad: 7}"):
        path.write_text(launch.replace("output: {version: 3}", change))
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
            task = run.get("task", {})
            assert not {"prompt", "instructions", "prompt_file"} & task.keys()
            if "instructions_file" in task:
                assert (path.parent / task["instructions_file"]).resolve() == (
                    root.parents[1] / "src/merlin/agent/prompts/developer/compiler-interface.md"
                )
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
    baseline, *increments = plan["configurations"]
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
    custom.write_text(path.read_text() + "\ncompiler:\n  hardware_control: forbidden\n")
    limited = preview(read_settings(custom))["compiler_use"]
    assert limited["hardware_control"] == "forbidden"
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


def test_team_peak_preserves_matched_gates_and_separates_experts(tmp_path, monkeypatch):
    from merlin.agent.experiments.recipes import preview
    from merlin.agent.preflight import declared_inputs

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    path = tmp_path / "trial.yaml"
    template = (ROOT / "full/el3-team-no-cca.yaml").read_text() + "score: peak_percent\n"
    plans = []
    for arm in ("level: 3", "level: 4"):
        path.write_text(template.replace("level: 3", arm))
        settings = read_settings(path)
        plan, = preview(settings)["configurations"]
        files = declared_inputs(path)["files"]
        assert not any(key.endswith("_BASELINE") for key in files)
        assert ("MERLIN_EXPERT_CATALOG" in files) == ("cca" in plan["tools"])
        assert settings["run"]["oot"]["split_pipeline"]
        assert "dispatch_batched" in settings["run"]["oot"]["accepts"]
        assert "functional-full" in plan["final"]
        plans.append(plan)
    baseline, optimized = plans
    assert baseline["stages"] == optimized["stages"]
    assert baseline["final"] == optimized["final"]
    assert set(optimized["tools"]) - set(baseline["tools"]) == {"cca"}


@pytest.mark.parametrize("name,addition", [
    ("scheduling-single-shape", "schedule"), ("scheduling-multi-shape", "schedule"),
    ("cca-on-vs-off", "cca"),
])
def test_focused_pairs_keep_the_same_seed_grader_and_budget(name, addition, monkeypatch):
    from merlin.agent.experiments.recipes import treatments

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    raw = read_settings(ROOT / f"pilots/{name}.yaml")
    (control, first), (treatment, second) = treatments(raw)
    assert set(second.names) == set(first.names) | {addition}
    assert addition not in first.names
    for key in ("seed", "grader", "budget", "codex", "stages", "oot"):
        assert control.get(key) == treatment.get(key)
    assert control == treatment and first.feedback == second.feedback
    assert ("MERLIN_EXPERT_CATALOG" in raw["preparation"]["files"]) == (addition == "cca")


def test_schedule_library_cross_has_four_isolated_configurations(monkeypatch):
    from merlin.agent.experiments.recipes import treatments

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    raw = read_settings(ROOT / "pilots/transformation-library.yaml")
    variants = list(treatments(raw))
    reference, _ = variants[0]
    assert len(variants) == 4
    observed = set()
    for run, grant in variants:
        for key in ("seed", "grader", "budget", "codex", "stages", "oot"):
            assert run[key] == reference[key]
        library = "transformations" in grant.names
        assert ("library" in grant.feedback) == library
        assert ("TRANSFORMATIONS" in run["task"]["paths"]) == library
        assert run["compiler_profile"] == ("optimized" if library else "planner")
        observed.add(("schedule" in grant.names, library))
    assert observed == {(False, False), (False, True), (True, False), (True, True)}


def test_level_requires_the_matching_compiler_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    recipe = (ROOT / "full/el3-optimizer.yaml").read_text()
    path = tmp_path / "arm.yaml"
    for change in ("run: framework", "run: informed"):
        path.write_text(recipe.replace("run: optimized", change).replace("feedback: [library], ", ""))
        with pytest.raises(ConfigError, match="optimized"):
            read_settings(path)


@pytest.mark.parametrize("value, expected", [("allowed", False), ("forbidden", True)])
def test_compiler_policy_has_one_owner(value, expected):
    from merlin.agent.config import excludes_hardware_control

    policy = {"compiler": {"hardware_control": value}}
    assert excludes_hardware_control(policy) is expected
    assert excludes_hardware_control({"exclude_hw_ctrl": expected}) is expected
    with pytest.raises(ConfigError, match="not both"):
        excludes_hardware_control({**policy, "exclude_hw_ctrl": expected})
    with pytest.raises(ConfigError, match="compiler.hardware_control"):
        excludes_hardware_control({"compiler": {"hardware_control": expected}})
    with pytest.raises(ConfigError, match="compiler"):
        excludes_hardware_control({"compiler": {"hardware_ctrl": value}})
