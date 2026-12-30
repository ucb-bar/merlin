"""Studies: arms differ only in their grant; reruns skip finished runs and resume interrupted ones."""

import csv
import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from tests.assertions import raises
from scripted import EXAMPLE

from merlin.agent import ConfigError, RunError
from merlin.agent.preflight import _panel_digest, check_study_inputs, prepare_receipt, prepared_environment
from merlin.agent.state import RoundRecord, RunState
from merlin.agent.stats import quartiles, wilson
from merlin.agent.study import arm_config, blocking, load_study, plan, progress_svg, run_study, write_results
from merlin.common.digest import sha256_file
from merlin.common.paths import repo_root


def test_yaml_study_reads_an_inline_run_and_pins_it(tmp_path):
    from merlin.agent import stages
    from merlin.agent.config import settings_digest

    path = tmp_path / "study.yaml"
    path.write_text("""name: inline
arms:
  - level: 1
run:
  name: compiler
  task:
    prompt: Improve the compiler.
    paths: {DESIGN: spec}
  grader:
    tiers:
      - {name: gate, argv: ['{python}', grader.py]}
  stages:
    - {name: functional, tiers: [gate]}
""")
    study = load_study(path, out=tmp_path / "out")
    config = arm_config(study, study.arms[0], study.out)
    assert [(run.path, run.variant) for run in study.run_configs] == [(path, None)]
    assert config.name == "compiler"
    assert config.inputs["DESIGN"] == tmp_path / "spec"
    assert stages.load(path, config).stages[0].name == "functional"
    assert settings_digest(path) == sha256_file(path)

    path.write_text(path.read_text() + "run: {}\n")
    with pytest.raises(ConfigError, match="duplicate key"):
        load_study(path, out=tmp_path / "out")


def test_time_to_target_counts_only_clean_verified_rounds(tmp_path):
    from merlin.agent.nodes.steps.grade import Verdict
    from merlin.agent.study import _timed_objective

    child = tmp_path / "stages/performance/gen-0/arm-0"
    child.mkdir(parents=True)
    record = RoundRecord(0, "ok", None, Verdict(True, measured={
        "timing": {"metrics": {"cycle_reduction": 0.11}, "passed": True}
    }).to_dict(), {"clean": False}, None, None, 10, graded_at=115)
    state = RunState("arm", rounds=[record])
    study = {"grading_deadline": 200, "stages": [{
        "name": "performance", "authoring_started_at": 100,
        "plan": {"arms": 1, "objective": {"tier": "timing", "metric": "cycle_reduction", "target": 0.1}},
    }]}
    state.save(child)
    assert _timed_objective(study, tmp_path) == {
        "metric": "cycle_reduction", "target": 0.1, "reached": False, "seconds": 15
    }

    state.rounds.append(replace(record, index=1, graded_at=123, audit={"clean": True}))
    state.save(child)
    assert _timed_objective(study, tmp_path)["reached"]
    assert _timed_objective(study, tmp_path)["seconds"] == 23


def test_objective_report_pairs_repeats_and_keeps_censored_runs():
    from merlin.agent.study import _objective_pairs

    def run(repeat, seconds, reached=True):
        return {"repeat": repeat, "timed_objective": {
            "metric": "cycle_reduction", "target": 0.1, "seconds": seconds, "reached": reached,
        }}

    result = _objective_pairs([
        {"grant": "control", "runs": [run(0, 52), run(1, 60, False), run(2, 70)]},
        {"grant": "treatment", "runs": [run(1, 31), run(0, 32)]},
    ])
    first, second = result["pairs"]
    assert result["first_grant"] == "control"
    assert result["second_grant"] == "treatment"
    assert first["second_minus_first_seconds"] == -20
    assert second["first"]["reached"] is False
    assert second["second_minus_first_seconds"] is None


def _study(tmp_path, arms, **extra):
    run = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    run["task"] = {
        **run["task"],
        "prompt_file": str(base / "task.md"),
        "instructions_file": str(base / "instructions.md"),
    }
    run["task"]["skills"] = [str(base / "skills" / "public-check")]
    run["workspace_template"] = str(base / "starter")
    run["codex"]["deny_read"] = [str(base / "grader")]
    run["codex"]["model"] = "pinned-model"
    for tier in run["grader"]["tiers"]:
        tier["cwd"] = str(base / "grader")
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "study.json").write_text(json.dumps({"name": "s", "run": "run.json", "arms": arms, **extra}))
    return load_study(tmp_path / "study.json", out=tmp_path / "out")


def test_arm_run_overrides_preserve_the_study_name_and_evaluation(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 2, "run": "framework.json"}], repeats=3)
    framework = tmp_path / "framework.json"
    framework.write_text(json.dumps({"extends": "run.json", "name": "framework"}))

    assert study.name == "s"
    assert [run.name for run in study.run_configs] == ["run.json", "framework.json"]
    assert arm_config(study, study.arms[1], study.out / "framework").name == "framework"
    assert not blocking(plan(study)[1])

    framework.write_text(json.dumps({"extends": "run.json", "codex": {"model": "different"}}))
    assert any("differs in the model" in problem for problem in blocking(plan(study)[1]))


def test_arms_of_one_level_can_have_their_own_runs(tmp_path):
    study = _study(tmp_path, [{"level": 2}, {"level": 2, "without": ["design"], "run": "other.json"}])
    (tmp_path / "other.json").write_text(json.dumps({"extends": "run.json", "name": "other"}))
    assert [study.config_for(arm).name for arm in study.arms] == ["run.json", "other.json"]


def test_named_inline_study_runs_resolve_stages_and_preflight(tmp_path, monkeypatch):
    from merlin.agent import doctor, stages
    from merlin.agent.config import load_config, settings_digest

    path = tmp_path / "study.yaml"
    path.write_text("""name: inline
repeats: 3
full_stages: true
preparation:
  files: {MERLIN_TEST_FIXTURE: null}
arms:
  - level: 1
  - level: 2
    run: treatment
run:
  name: control
  task: {prompt: Implement the task.}
  codex: {model: pinned-model}
  grader:
    tiers:
      - {name: public, argv: ['{python}', grade.py]}
  stages:
    - {name: functional, tiers: [public]}
runs:
  treatment:
    extends: focused
    name: candidate
    task: {prompt_file: treatment.md}
  focused:
    stages:
      functional:
        focus: [A treatment-specific stage.]
""")
    prompt = tmp_path / "treatment.md"
    prompt.write_text("Implement the treatment.\n")
    input_file = tmp_path / "fixture"
    input_file.write_text("data")
    study = load_study(path, out=tmp_path / "out")
    assert [config.name for config in study.run_configs] == ["study.yaml", "study.yaml#treatment"]
    config = arm_config(study, study.arms[1], study.out)
    assert config.task == prompt.read_text()
    assert config.source_variant == "treatment"
    assert stages.load(path, config).stages[0].focus == ("A treatment-specific stage.",)
    assert not blocking(plan(study)[1])

    control = load_config(path, run_dir=study.out)
    with monkeypatch.context() as no_disk_check:
        no_disk_check.setattr(stages.disk, "guard", lambda *args, **kwargs: None)
        driver = stages.StageDriver(stages.load(path, config))
        driver._open(resume=False, only=None)
        assert driver.record["config_variant"] == "treatment"
        assert driver.record["config_sha256"] == settings_digest(path, variant="treatment")
        with pytest.raises(RunError, match="configuration changed"):
            stages.StageDriver(stages.load(path, control))._open(resume=True, only=None)

    checked = []

    def record_checks(config, arms, parallel):
        checked.append((config.name, tuple(arm.level for arm in arms)))
        return []

    monkeypatch.setattr(doctor, "_config_checks", record_checks)
    doctor._config(path)
    assert checked == [("control", (1,)), ("candidate", (2,))]

    env = {"MERLIN_TEST_FIXTURE": str(input_file)}
    receipt = prepare_receipt(path, env, doctor_exit=0, free_bytes=10, minimum=0)
    assert receipt["run_configs"]["study.yaml"]["sha256"] == settings_digest(path)
    assert receipt["run_configs"]["study.yaml#treatment"]["sha256"] != settings_digest(path)
    assert receipt["run_configs"]["study.yaml#treatment"]["prompts"]["prompt_file"] == sha256_file(prompt)
    saved = tmp_path / "prep.json"
    saved.write_text(json.dumps(receipt))
    assert prepared_environment(path, saved) == env
    prompt.write_text("Changed treatment prompt.\n")
    with pytest.raises(ConfigError, match="changed"):
        prepared_environment(path, saved)

    path.write_text(path.read_text().replace("run: treatment", "run: missing"))
    with pytest.raises(ConfigError, match="unknown inline run"):
        load_study(path)
    path.write_text(path.read_text().replace("  focused:\n", "  focused:\n    extends: treatment\n"))
    with pytest.raises(ConfigError, match="cycle in named run overlays"):
        load_study(path)


def test_plan_can_select_the_first_repeat_of_one_arm(tmp_path, capsys):
    from merlin.agent.cli import main

    study = _study(tmp_path, [{"level": 1}, {"level": 2}], repeats=3)
    assert main(["study", str(study.path), "--out", str(study.out), "--plan", "--only", "EL1", "--repeat", "0"]) == 0
    result = capsys.readouterr().out
    assert "1 runs" in result and "EL1/rep-0" in result
    assert "EL2/" not in result and "rep-1" not in result


def test_report_retains_promoted_stage_when_held_out_grader_times_out(tmp_path):
    from dataclasses import replace

    study = _study(tmp_path, [{"level": 1}])
    (run,) = plan(study)[0]
    config = json.loads(study.run_config.read_text())
    config["stages"] = [{"name": "functional", "tiers": ["public"]}]
    study.run_config.write_text(json.dumps(config))
    study = replace(study, full_stages=True, defer_final=True)
    run = replace(run, full_stages=True)
    run.run_dir.mkdir(parents=True)
    (run.run_dir / "stages.json").write_text(json.dumps({
        "name": "s", "status": "done", "incumbent": {"commit": "promoted"},
        "stages": [{"name": "performance", "status": "done", "commit": "promoted", "score": 1.25}],
        "final_error": "tier model-heldout timed out",
    }))

    assert run.status == "resume"
    (row,) = write_results(study, [run])
    (result,) = row["runs"]
    assert result["selected_commit"] == "promoted"
    assert result["stages"][0]["score"] == 1.25
    assert result["final_passed"] is None
    assert result["final_error"] == "tier model-heldout timed out"
    assert row["final"]["n"] == 0
    assert "tier model-heldout timed out" in (study.out / "results.md").read_text()


def test_prepared_study_rejects_stale_inputs(tmp_path, monkeypatch):
    study = _study(tmp_path, [{"level": 1}])
    fixture = repo_root() / "tests/fixtures/frontend/int8"
    receipt = tmp_path / "prep.json"
    environment = {"MERLIN_DEVELOPMENT_BUNDLE": "capture", "MERLIN_QUALIFY_BUNDLE": "qualification",
                   "MERLIN_GEMMINI_FACTS": "facts", "MERLIN_RTL_FACTS": "facts",
                   "MERLIN_HISTORICAL_FIXTURES": "historical"}
    absolute = {key: str(tmp_path / value) for key, value in environment.items()}
    shutil.copytree(fixture, tmp_path / "capture")
    holdout = shutil.copytree(fixture, tmp_path / "qualification")
    program = holdout / "programs/forward"
    with np.load(program / "inputs.npz") as data:
        inputs = dict(data.items())
    key = next(key for key, array in inputs.items() if array.dtype.kind == "f")
    inputs[key] += 1
    np.savez(program / "inputs.npz", **inputs)
    manifest_path = holdout / "bundle.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["programs"][0]["files"]["inputs.npz"]["sha256"] = sha256_file(program / "inputs.npz")
    manifest_path.write_text(json.dumps(manifest))
    facts = tmp_path / "facts/facts.json"
    facts.parent.mkdir()
    facts.write_text("{}\n")
    catalog = tmp_path / "historical/cases.json"
    catalog.parent.mkdir()
    catalog.write_text("{}\n")
    monkeypatch.setenv("MERLIN_HISTORICAL_CAPTURES", str(tmp_path / "unrequested"))
    record = check_study_inputs(study.path, absolute, facts.parent, "test", 2, 9, 8)
    assert "MERLIN_HISTORICAL_CAPTURES" not in record["environment"]
    assert not record["compiler_preflight_passed"]
    record = check_study_inputs(study.path, absolute, facts.parent, "test", 0, 9, 8)
    assert record["compiler_preflight_passed"]
    receipt.write_text(json.dumps(record | {"environment": environment}))
    assert prepared_environment(study.path, receipt) == absolute
    catalog.write_text("{}\n\n")
    with raises(ConfigError, contains="MERLIN_HISTORICAL_FIXTURES changed"):
        prepared_environment(study.path, receipt)
    catalog.write_text("{}\n")
    facts.write_text("{}\n\n")
    with raises(ConfigError, contains="MERLIN_GEMMINI_FACTS changed"):
        prepared_environment(study.path, receipt)
    study.run_config.write_text(study.run_config.read_text() + "\n")
    with raises(ConfigError, contains="configuration changed"):
        prepared_environment(study.path, receipt)


def test_preflight_requires_an_untuned_development_catalog(tmp_path):
    from merlin.oot.repository.dispatch_catalog import SCHEMA, discovery_digest

    search = tmp_path / "dispatch-search.json"
    catalog = tmp_path / "catalog.json"
    record = {"program_key": "program", "baseline": ["raw"], "selected": ["raw"], "comparisons": [],
              "trial_queue": [], "components": []}

    def write_catalog(digest=discovery_digest()):
        search.write_text(json.dumps(record))
        catalog.write_text(json.dumps({"schema": SCHEMA, "bundle_sha256": "capture", "validation": {"cpu_checked": True},
                                      "discovery_sha256": digest,
                                      "programs": {"forward": {"program_key": "program", "search": search.name,
                                                               "sha256": {"search": sha256_file(search)}}}}))

    write_catalog()
    variable = "MERLIN_DEVELOPMENT_DISPATCH_CATALOG"
    assert _panel_digest(variable, catalog, "capture") == sha256_file(catalog)
    write_catalog("0" * 64)
    with raises(ValueError, contains="--refresh-dispatch"):
        _panel_digest(variable, catalog, "capture")
    for changes in ({"selected": ["fused"]}, {"selected": ["raw"], "comparisons": [{"cycles": 42}]}):
        record.update(changes)
        write_catalog()
        with raises(ValueError, contains="untuned baseline"):
            _panel_digest(variable, catalog, "capture")


def test_declared_preflight_refuses_reused_evidence(tmp_path):
    study = _study(tmp_path, [{"level": 1}], preparation={
        "development": "DEVELOPMENT", "qualification": "QUALIFICATION", "files": {"ENGINE_PIN": None, "DROPPED": False},
    })
    fixture = repo_root() / "tests/fixtures/frontend/int8"
    held = shutil.copytree(fixture, tmp_path / "held")
    manifest = held / "bundle.json"
    record = json.loads(manifest.read_text())
    program = record["programs"][0]
    inputs = held / program["dir"] / "inputs.npz"
    pin = tmp_path / "engine.json"
    pin.write_text("{}")
    environment = {"DEVELOPMENT": str(fixture), "QUALIFICATION": str(held), "ENGINE_PIN": str(pin)}

    def prepare():
        return prepare_receipt(study.path, environment, doctor_exit=0, free_bytes=10, minimum=8)

    assert not prepare()["compiler_preflight_passed"]
    with np.load(inputs) as data:
        updated = dict(data.items())
    name = next(arg["key"] for arg in program["arguments"] if arg["kind"] == "input")
    updated[name] += 1
    np.savez(inputs, **updated)
    program["files"]["inputs.npz"]["sha256"] = sha256_file(inputs)
    manifest.write_text(json.dumps(record))
    receipt = tmp_path / "prep.json"
    receipt.write_text(json.dumps(prepare()))
    assert prepared_environment(study.path, receipt) == environment
    pin.write_text('{"changed":true}')
    with raises(ConfigError, contains="prepared study inputs or study configuration changed"):
        prepared_environment(study.path, receipt)


class FakeArchitect:
    """Records which runs were started and finishes each with the given stop reason."""

    calls = []
    denied = []

    def __init__(self, config, reason="solved", extra_deny=()):
        self.config, self.reason, self.extra_deny = config, reason, list(extra_deny)
        FakeArchitect.denied.append(self.extra_deny)

    def run(self, resume=False):
        FakeArchitect.calls.append((self.config.experiment, resume))
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        usage = {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 10, "reasoning_output_tokens": 4}
        verdict = {"passed": self.reason == "solved", "checks": [{"name": "a", "passed": True}], "tier": "public"}
        rounds = [RoundRecord(0, "completed", "T", verdict, {}, None, usage, 3.0, grade_s=1.5, tool_calls={"shell": 2})]
        final = {"passed": True, "fraction": 1.0, "seed": self.config.eval_seed}
        RunState("s", stop_reason=self.reason, rounds=rounds, usage=usage, final=final).save(run_dir)
        (run_dir / "summary.json").write_text(json.dumps({"starts_from": self.config.starts_from}))


def test_plan_lists_every_run_by_grant_and_repeat(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], repeats=2)
    runs, problems = plan(study)
    assert [(r.grant, r.repeat) for r in runs] == [
        ("EL1", 0),
        ("EL1", 1),
        ("EL1-public-check", 0),
        ("EL1-public-check", 1),
    ]
    assert all(r.status == "new" for r in runs) and runs[1].run_dir == tmp_path / "out" / "EL1" / "rep-1"
    assert problems == ["2 runs per configuration: exploratory results only"]


def test_plan_reports_what_makes_a_study_invalid(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "with": []}, {"level": 2, "with": ["nope"]}])
    _, problems = plan(study)
    assert any("grant the same tools (EL1)" in p for p in problems)
    assert any("unknown tool 'nope'" in p for p in problems)
    with raises(RunError, contains="unknown tool"):
        run_study(study, architect=FakeArchitect)


def test_unpinned_model_is_a_warning(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    run = json.loads(study.run_config.read_text())
    run["codex"].pop("model")
    study.run_config.write_text(json.dumps(run))
    assert any("model is not pinned" in p for p in plan(study)[1])


def test_run_study_skips_finished_runs_and_writes_results(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}])
    FakeArchitect.calls = []
    rows = run_study(study, architect=FakeArchitect)
    assert [c[0].drop for c in FakeArchitect.calls] == [(), ("public-check",)]
    row = rows[0]
    assert (row["grant"], row["planned"], row["finished"], row["stop_reasons"]) == ("EL1", 1, 1, {"solved": 1})
    assert row["solved"] == {"k": 1, "n": 1, "wilson95": [0.207, 1.0]}
    assert row["tokens"] == {"total": 110, "uncached_input": 40, "cached_input": 60, "output": 10, "reasoning": 4}
    assert (row["agent_s"], row["grade_s"], row["cost_usd"], row["tool_calls"]) == (3.0, 1.5, None, {"shell": 2})
    assert row["unused_tools"] == ["public-check"] and rows[1]["unused_tools"] == []
    md = (study.out / "results.md").read_text()
    assert "| EL1-public-check | 1/1 | 1/1 [0.21, 1.00] † | 1.00 | 1/1 [0.21, 1.00] † | 1 [1–1] † |" in md
    assert "| unknown |" in md and "progress.svg" in md
    FakeArchitect.calls = []
    run_study(study, architect=FakeArchitect)
    assert FakeArchitect.calls == []  # everything was done


def test_interrupted_runs_are_resumed(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    run_study(study, architect=lambda config, **kw: FakeArchitect(config, reason="quota_exhausted", **kw))
    assert plan(study)[0][0].status == "resume"
    FakeArchitect.calls = []
    run_study(study, architect=FakeArchitect)
    assert FakeArchitect.calls[0][1] is True


def test_a_study_needs_arms(tmp_path):
    (tmp_path / "study.json").write_text(json.dumps({"name": "empty", "arms": []}))
    with raises(ConfigError, contains="at least one configuration"):
        load_study(tmp_path / "study.json")


def test_every_arm_is_hidden_from_every_other(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], repeats=2)
    FakeArchitect.calls, FakeArchitect.denied = [], []
    run_study(study, architect=FakeArchitect)
    runs = [r.run_dir for r in plan(study)[0]]
    for own, denied in zip(runs, FakeArchitect.denied, strict=True):
        assert own not in denied and set(denied) == set(runs) - {own}


def test_wilson_interval_matches_known_values():
    assert wilson(0, 0) is None
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson(1, 3) == pytest.approx((0.0615, 0.7923), abs=1e-4)


def test_median_and_interquartile_range():
    assert quartiles([]) is None and quartiles([None]) is None
    assert quartiles([7]) == {"n": 1, "median": 7, "q1": 7, "q3": 7}
    assert quartiles([4, 1, None, 3, 2]) == {"n": 4, "median": 2.5, "q1": 1.75, "q3": 3.25}


def test_eval_seed_reaches_every_arm_and_the_results(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], repeats=3, eval_seed=7)
    assert study.eval_seed == 7
    assert {arm_config(study, arm, tmp_path / "x").eval_seed for arm in study.arms} == {7}
    run_study(study, architect=FakeArchitect)
    results = json.loads((study.out / "results.json").read_text())
    assert results["eval_seed"] == 7 and results["differs"] == {}
    assert all(r["settings"]["eval_seed"] == 7 for arm in results["arms"] for r in arm["runs"])
    md = (study.out / "results.md").read_text()
    assert "Evaluation seed: 7" in md and "| EL1 | 3/3 | 3/3 [0.44, 1.00] | 1.00 |" in md  # n=3: no flag


def test_a_staged_run_config_is_studied_on_its_first_stage(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 2}])
    raw = json.loads((tmp_path / "run.json").read_text())
    public = next(t for t in raw["grader"]["tiers"] if t["name"] == "public")
    raw["grader"]["tiers"].append({**public, "name": "perf", "measure": True})
    raw["stages"] = [{"name": "functional", "tiers": ["public"], "budget": {"max_rounds": 3}},
                     {"name": "performance", "tiers": ["public", "perf"], "objective": {"tier": "perf"}}]  # fmt: skip
    (tmp_path / "run.json").write_text(json.dumps(raw))
    config = arm_config(study, study.arms[1], tmp_path / "x")
    assert [(t.name, t.final) for t in config.tiers] == [("public", False), ("final", True)]
    assert config.objective is None and config.budget.max_rounds == 3 and config.experiment.level == 2
    runs, problems = plan(study)
    assert len(runs) == 2 and not blocking(problems)


def test_plan_warns_about_weak_studies_without_blocking(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    run = json.loads(study.run_config.read_text())
    run.pop("eval", None)
    run["grader"]["tiers"].append({**run["grader"]["tiers"][0], "name": "final", "final": True})
    study.run_config.write_text(json.dumps(run))
    problems = plan(study)[1]
    assert any("no eval_seed" in p for p in problems) and any("1 runs per configuration" in p for p in problems)
    run_study(study, architect=FakeArchitect)  # warnings only


def test_report_flags_settings_that_differ_and_prices_tokens(tmp_path):
    price = {"input": 1.0, "cached_input": 0.1, "output": 10.0}
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "without": ["public-check"]}], price=price)
    runs, _ = plan(study)
    for k, run in enumerate(runs):
        FakeArchitect(arm_config(study, run.experiment, run.run_dir)).run()
        reproduce = {"agent": {"model": f"m{k}", "effort": "high"}, "environment": {"codex_cli": "codex 1.0"}}
        (run.run_dir / "workspace" / "experiment").mkdir(parents=True)
        (run.run_dir / "workspace" / "experiment" / "reproduce.json").write_text(json.dumps(reproduce))
    rows = write_results(study, runs)
    assert rows[0]["cost_usd"] == pytest.approx((40 * 1.0 + 60 * 0.1 + 10 * 10.0) / 1e6, abs=1e-4)
    results = json.loads((study.out / "results.json").read_text())
    assert results["differs"] == {"model": {"EL1": ["m0"], "EL1-public-check": ["m1"]}}
    assert "Warning: model differs" in (study.out / "results.md").read_text()


def test_results_csv_has_one_row_per_round(tmp_path):
    study = _study(tmp_path, [{"level": 1}], repeats=2)
    run_study(study, architect=FakeArchitect)
    with (study.out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["grant"], r["repeat"], r["round"]) for r in rows] == [("EL1", "0", "0"), ("EL1", "1", "0")]
    assert rows[0]["passed"] == "True" and (rows[0]["n_passed"], rows[0]["n_checks"]) == ("1", "1")
    assert (rows[0]["cached_input_tokens"], rows[0]["reasoning_output_tokens"], rows[0]["grade_s"]) == (
        "60",
        "4",
        "1.5",
    )
    assert json.loads(rows[0]["tool_calls"]) == {"shell": 2}


def test_report_rebuilds_results_without_running(tmp_path):
    from merlin.agent.cli import main

    study = _study(tmp_path, [{"level": 1}])
    run_study(study, architect=FakeArchitect)
    (study.out / "results.json").unlink()
    assert main(["study", str(study.path), "--out", str(study.out), "--report"]) == 0
    assert json.loads((study.out / "results.json").read_text())["arms"][0]["finished"] == 1


def test_progress_svg_is_well_formed():
    svg = progress_svg({"EL1": [[0, 2, 3], [1, 3]], "EL2 <&>": [[1]], "EL3": []})
    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    lines = root.findall(".//{http://www.w3.org/2000/svg}polyline")
    assert len(lines) == 2 and len(lines[0].get("points").split()) == 3
    assert "EL2 <&>" in [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]


# ---- feedback levels and measurements ------------------------------------------------------


def _measured(engine, fidelity, build):
    return {"cycles": 4000, "engine": engine, "fidelity": fidelity, "engine_build": {"pinned": True, "sha256": build}}


def test_an_arms_feedback_level_is_part_of_its_grant_id(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "feedback_level": "performance"}])
    assert [a.feedback_level for a in study.arms] == ["checks", "performance"]
    runs, _ = plan(study)
    assert [r.grant for r in runs] == ["EL1", "EL1@performance"]
    assert runs[1].run_dir == tmp_path / "out" / "EL1@performance" / "rep-0"
    bad = _study(tmp_path, [{"level": 1, "feedback_level": "everything"}])
    with raises(ConfigError, contains="unknown experiment.feedback_level"):
        plan(bad)


def test_the_report_notes_feedback_levels_and_warns_when_tools_differ_too(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "feedback_level": "verdict"}])
    run_study(study, architect=FakeArchitect)
    results = json.loads((study.out / "results.json").read_text())
    assert results["feedback_levels"] == {"EL1": "checks", "EL1@verdict": "verdict"}
    assert results["arms"][1]["runs"][0]["settings"]["feedback_level"] == "verdict"
    md = (study.out / "results.md").read_text()
    assert "Feedback levels differ between configurations (EL1: checks; EL1@verdict: verdict)." in md
    assert "**Warning:** Feed" not in md
    # Both arms were handed a starter that compiles: the table says so wherever it is read.
    assert results["arms"][0]["runs"][0]["settings"]["starts_from"] == "template"
    assert "**Reference configurations:** these started from a compiler that already compiled programs (EL1: template; " in md
    (tmp_path / "b").mkdir()
    arms = [{"level": 1}, {"level": 1, "without": ["public-check"], "feedback_level": "verdict"}]
    both = _study(tmp_path / "b", arms)
    run_study(both, architect=FakeArchitect)
    assert "**Warning:** Feedback levels differ" in (both.out / "results.md").read_text()


def test_cycles_are_never_pooled_across_fidelities_and_differing_builds_are_flagged(tmp_path):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "feedback_level": "performance"}])
    runs, _ = plan(study)
    measured = [_measured("verilator", "rtl", "a" * 64), _measured("spike-timing", "approximate", "b" * 64)]
    for run, metrics in zip(runs, measured, strict=True):
        FakeArchitect(arm_config(study, run.experiment, run.run_dir)).run()
        state = RunState.load(run.run_dir)
        state.final["verdict"] = {"passed": True, "metrics": metrics, "metrics_by_tier": {"speed": metrics}}
        state.save(run.run_dir)
    rows = write_results(study, runs)
    assert rows[0]["cycles"] == {"final speed (rtl, verilator)": {"n": 1, "median": 4000, "q1": 4000, "q3": 4000}}
    assert list(rows[1]["cycles"]) == ["final speed (approximate, spike-timing)"]
    differs = json.loads((study.out / "results.json").read_text())["differs"]
    assert differs["fidelity of the final tier speed"] == {"EL1": ["rtl"], "EL1@performance": ["approximate"]}
    assert differs["engine build of the final tier speed"] == {
        "EL1": ["aaaaaaaaaaaa"],
        "EL1@performance": ["bbbbbbbbbbbb"],
    }
    md = (study.out / "results.md").read_text()
    assert "Warning: fidelity of the final tier speed differs between runs" in md
    assert "final speed (rtl, verilator): 4,000 [4,000–4,000] †" in md


def test_report_identifies_simulators_by_all_binary_hashes(tmp_path):
    study = _study(tmp_path, [{"level": 1}], repeats=3)
    runs, _ = plan(study)
    hashes = {"emulator": "a" * 64, "extension": "b" * 64}
    builds = [hashes, dict(reversed(tuple(hashes.items()))), {**hashes, "extension": "c" * 64}]
    for run, build in zip(runs, builds, strict=True):
        FakeArchitect(arm_config(study, run.experiment, run.run_dir)).run()
        state = RunState.load(run.run_dir)
        metrics = _measured("gsim", "cycle-accurate", build)
        state.final["verdict"] = {"passed": True, "metrics_by_tier": {"rtl": metrics}}
        state.save(run.run_dir)
    results = write_results(study, runs)
    first, reordered, changed = [row["measurements"][0]["engine_build"] for row in results[0]["runs"]]
    assert len(first) == 12 and first == reordered and first != changed


def test_a_tool_whose_actions_have_other_names_counts_as_called():
    from merlin.agent.study import _names

    assert "oot_compare" in _names("ablation") and _names("custom") == ("custom",)


def test_frozen_console_reports_final_grade_instead_of_missing_state(tmp_path):
    from merlin.agent.study import _stopped

    receipt = {"commit": "0123456789abcdef", "passed": False, "checks": "2/3"}
    (tmp_path / "stages.json").write_text(json.dumps({"status": "done", "final": receipt}))
    assert _stopped(tmp_path / "final") == "frozen 0123456789ab failed (2/3)"


def test_smaller_study_reuses_only_its_declared_inputs(tmp_path):
    from merlin.agent.preflight import resolve_inputs, reusable_inputs

    config = tmp_path / "child.yaml"
    config.write_text("preparation:\n  files: {PUBLIC: null, PRIVATE: false}\n")
    receipt = tmp_path / "prep.json"
    receipt.write_text(json.dumps({"environment": {"PUBLIC": "visible", "PRIVATE": "grader"}}))
    (tmp_path / "visible").touch()
    assert reusable_inputs(config, receipt) == {"PUBLIC": str(tmp_path / "visible")}
    with pytest.raises(ValueError, match="undeclared"):
        resolve_inputs(config, {"PRIVATE": "grader"})


def test_public_witnesses_require_same_capture_programs_and_backend(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.agent import preflight

    timing = tmp_path / "panel.json"
    timing.write_text(json.dumps({"bundle_sha256": "new", "families": {"scores": ["a", "b"]}}))
    catalog = tmp_path / "catalog.json"
    environment = {"MERLIN_DEVELOPMENT_TIMING_WITNESSES": str(timing),
                   "MERLIN_DEVELOPMENT_WITNESS_CATALOG": str(catalog)}
    config = SimpleNamespace(path=tmp_path, variant=None, name="compiler")
    run = {"task": {"tool_inputs": {"development": {}}},
           "oot": {"author_lowering": True, "accepts": ["dispatch_batched"], "dispatch_schedules": ["window"]}}
    monkeypatch.setattr(preflight, "read_run_settings", lambda *args, **kwargs: run)
    record = {"programs": {"a": {}, "b": {}}, "bundle_sha256": "new",
              "scaffold_accepts": ["dispatch_batched"], "scaffold_schedules": ["window"]}
    catalog.write_text(json.dumps(record))
    preflight._check_public_catalogs(environment, [config])
    for change in ({"programs": {"a": {}}}, {"bundle_sha256": "old"},
                   {"scaffold_accepts": ["dispatch"]}, {"scaffold_schedules": []}):
        catalog.write_text(json.dumps(record | change))
        with pytest.raises(ValueError, match="MERLIN_DEVELOPMENT_WITNESS_CATALOG"):
            preflight._check_public_catalogs(environment, [config])


def test_failed_study_is_terminal_but_not_successful(tmp_path):
    from merlin.agent.study import PlannedRun

    study = _study(tmp_path, [{"level": 1}])
    run = PlannedRun("example", 0, study.arms[0], tmp_path, full_stages=True)
    path = tmp_path / "stages.json"
    path.write_text(json.dumps({"status": "failed"}))
    assert run.status == "done" and not run.succeeded
    record = {"status": "done", "incumbent": {"commit": "one"}, "stages": [{"status": "done"}]}
    for state in ("cutoff", "failed", "pending"):
        path.write_text(json.dumps(dict(record, stages=[*record["stages"], {"status": state}])))
        assert not run.succeeded
    path.write_text(json.dumps(record))
    assert run.succeeded
    for final in ({"passed": True, "commit": "two"}, {"passed": False, "commit": "one"}):
        path.write_text(json.dumps(dict(record, final=final)))
        assert not run.succeeded
