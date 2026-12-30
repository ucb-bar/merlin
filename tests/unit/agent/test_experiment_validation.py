"""Invalid treatments and shape cohorts must fail before preparing a study."""

import json
import os

import pytest
import yaml

from merlin.agent.config import ConfigError, read_settings
from merlin.common.paths import repo_root

EXAMPLES = repo_root() / "examples"
PILOT = EXAMPLES / "experiments/pilots/scheduling-single-shape.yaml"
DESIGNS = [
    path.parents[1].name
    for path in sorted((EXAMPLES / "designs").glob("*/sims/cycle-approx.json"))
    if json.loads(path.read_text()).get("evaluation", {}).get("suite") == "compiler-panels"
]


@pytest.fixture(params=DESIGNS)
def pilot(request, monkeypatch, tmp_path):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", request.param)
    path = tmp_path / "study.yaml"
    document = yaml.safe_load(PILOT.read_text())

    def reject(reason, **changes):
        path.write_text(yaml.safe_dump({**document, **changes}))
        with pytest.raises(ConfigError, match=reason):
            read_settings(path)

    return document, reject


def test_disjoint_cohorts_and_supported_arithmetic(pilot):
    document, reject = pilot
    case = document["development"][0]
    mapping, shape = case.split(":")
    reject("positive extents", development=[f"{mapping}:0x16x10"])
    reject("repeats a shape", development=[case, case])
    reject("repeats a shape", held_out=[f"another_mapping:{shape}"])
    reject("unknown mapping", held_out=["unknown_mapping:1x2x3"])
    # The dense frontend requires K * 128**2 < 2**31 for a raw signed dot.
    reject("bounded signed matmul", development=[f"{mapping}:1x131072x1"])


def test_window_study_checks_arithmetic_and_keeps_shapes_private(pilot, tmp_path):
    from merlin.agent.experiments.recipes import treatments
    from merlin.agent.preflight import declared_inputs

    recipe = EXAMPLES / "experiments/pilots/convolution-library.yaml"
    settings = read_settings(recipe)
    assert settings["start"] == "frozen" and settings["qualify_seed_before_authoring"]
    control, library = (grant for _, grant in treatments(settings))
    assert set(library.names) - set(control.names) == {"transformations"}
    assert not set(control.names) - set(library.names)
    assert control.feedback_level == library.feedback_level
    inputs = declared_inputs(recipe)["window_cases"]
    assert len(inputs["development"]["cases"]) == 1
    assert len(inputs["held_out"]["cases"]) == 3
    private = settings["run"]["grader"]["private_inputs"]
    assert "$" + inputs["held_out"]["panel_env"] in private
    assert settings["run"]["task"]["public_tests_env"] == "MERLIN_PUBLIC_STUDY_TESTS"
    assert settings["run"]["compiler_profile"] == "planner"
    assert settings["run"]["oot"]["author_lowering"]
    raw = yaml.safe_load(recipe.read_text())
    mapping, shape = raw["development"][0].split(":")
    path = tmp_path / "window.yaml"
    for case, error in (
        (f"other:{shape}", "repeats a shape"),
        (f"{mapping}:1x8x8x16x16x2", "odd square kernel"),
        (f"{mapping}:1x1x1x131072x16x1", "fit the accumulator"),
        ("missing:1x8x8x16x16x3", "bias preload"),
    ):
        path.write_text(yaml.safe_dump({**raw, "held_out": [case]}))
        with pytest.raises(ConfigError, match=error):
            read_settings(path)


def test_grants_cannot_silently_collapse(pilot):
    document, reject = pilot
    base = document["configurations"][0]
    reject("duplicate name", configurations=[{**base, "without": ["cca", "cca"]}])
    reject("duplicate experiment configuration", configurations=[base, base])
    reject("duplicate experiment configuration", configurations=[
        {**base, "with": ["schedule", "transformations"]},
        {**base, "with": ["transformations", "schedule"]},
    ])


def test_feedback_requires_valid_level_and_bound_tools(pilot):
    document, reject = pilot
    base = document["configurations"][0]
    reject("unknown experiment.feedback_level", configurations=[{**base, "feedback_level": False}])
    reject("unknown experiment.feedback", configurations=[{**base, "feedback": ["typo"]}])
    reject("cca-brief requires", configurations=[{"level": 3}, {**base, "feedback": ["cca-brief"]}])


def test_refuse_a_stale_timing_panel_before_authoring(pilot, tmp_path):
    from merlin.agent.preflight import _panel_digest
    from merlin.testgen.workload.study_timing import SCHEMA

    target = os.environ["MERLIN_EXPERIMENT_DESIGN"]
    stale = dict(schema=SCHEMA, target=target, design_sha256="0" * 64, families={"example": ["case"]})
    (tmp_path / "panel.json").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="selected design spec"):
        _panel_digest("MERLIN_STUDY_TIMING_PANEL", tmp_path, None, target=target)


@pytest.mark.parametrize("recipe", ["utilization-feedback", "feedback-from-seed"])
def test_priority_feedback_keeps_tools_and_budget_fixed(pilot, recipe):
    from merlin.agent.experiments.recipes import treatments

    settings = read_settings(PILOT.with_name(f"{recipe}.yaml"))
    choices = list(treatments(settings))
    assert len(choices) == len({grant.id for _, grant in choices}) == 3
    run, grant = choices[0]
    assert all(config == run and other.names == grant.names for config, other in choices)
    assert {tuple(other.feedback) for _, other in choices} == {
        ("cycles-only",), ("nominal-utilization",), ("roofline",),
    }
    if settings["start"] == "frozen":
        assert settings["qualify_seed_before_authoring"] and run["codex"]["helpers"] == 0
        stage, = run["stages"]
        assert stage["grade_seed"] and stage["arms"] == 1
        assert not {"feedback", "feedback_level"}.intersection(stage.get("experiment", {}))
    document, reject = pilot
    base = document["configurations"][0]
    for level, feedback in [("profile", ["roofline"]), ("performance", ["cycles-only", "library"])]:
        reject("priority feedback", configurations=[{**base, "feedback_level": level, "feedback": feedback}])


@pytest.mark.parametrize("design", DESIGNS)
def test_level_catalogs_follow_access_and_keep_the_same_final_tests(monkeypatch, design):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", design)
    catalogs = {"MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "MERLIN_DEVELOPMENT_WITNESS_CATALOG"}
    tiers = set()
    for level in ("el1-native", "el2-framework", "el3-optimizer", "el4-experts"):
        settings = read_settings(EXAMPLES / f"experiments/full/{level}.yaml")
        grader = settings["run"]["grader"]
        required = catalogs if level.startswith(("el3", "el4")) else set()
        assert catalogs.intersection(settings["preparation"]["files"]) == required
        assert catalogs.intersection(key.removeprefix("$") for key in grader["private_inputs"]) == required
        tiers.add(tuple(tier["name"] for tier in grader["tiers"]))
    assert len(tiers) == 1


@pytest.mark.parametrize("design", DESIGNS)
def test_dispatch_catalog_matches_derived_forms_for_each_dialect_stack(monkeypatch, design):
    from merlin.agent.config import read_run_settings
    from merlin.agent.preflight import _initial_forms
    from merlin.contracts import load_design
    from merlin.oot.repository.scaffold import legal_tile_mappings

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", design)
    spec = load_design(EXAMPLES / "designs" / design / "spec")
    for recipe in ("full/el3-optimizer", "pilots/coordination-solo"):
        run = read_run_settings(EXAMPLES / f"experiments/{recipe}.yaml")
        oot = run["oot"]
        forms = _initial_forms(run)
        assert forms - {"dispatch_tile"} == set(oot["accepts"])
        assert ("dispatch_tile" in forms) == (
            "tile" in oot["levels"] and bool(legal_tile_mappings(spec, exclude_hw_ctrl=True))
        )


@pytest.mark.parametrize("design", DESIGNS)
def test_ordered_session_is_private_and_only_graded_after_freeze(tmp_path, monkeypatch, design):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", design)
    path = tmp_path / "campaign.yaml"
    raw = yaml.safe_load((EXAMPLES / "experiments/full/el3-optimizer.yaml").read_text())
    path.write_text(yaml.safe_dump(raw | {"session_evaluation": True}))
    settings = read_settings(path)
    grader = settings["run"]["grader"]
    role = "MERLIN_EVALUATION_SESSION"
    assert settings["preparation"]["files"][role] is None
    assert "$" + role in grader["private_inputs"]
    tier, = [t for t in grader["tiers"] if t["name"] == "model-session"]
    assert tier["final"] and "grade-session" in tier["argv"]
    assert all("model-session" not in stage["tiers"] for stage in settings["run"]["stages"])
    path.write_text(yaml.safe_dump(raw | {"session_evaluation": "fpga"}))
    run = read_settings(path)["run"]
    link, = [t for t in run["grader"]["tiers"] if t["name"] == "session-link"]
    assert link["final"] and "--link-only" in link["argv"]
    assert not any(t["name"] == "model-session" for t in run["grader"]["tiers"])
    assert all("session-link" not in stage["tiers"] for stage in run["stages"])
    path.write_text(yaml.safe_dump(raw | {"session_evaluation": "yes"}))
    with pytest.raises(ConfigError, match="session_evaluation"):
        read_settings(path)


def test_historical_levels_share_source_level_confirmation(tmp_path, monkeypatch):
    from merlin.oot.grading.archive import ARCHIVE_PATH

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", ARCHIVE_PATH.parents[1].name)
    expected = None
    for name in ("el1-native", "el2-framework", "el3-optimizer", "el4-experts"):
        file = tmp_path / f"{name}.yaml"
        recipe = (EXAMPLES / "experiments/full" / file.name).read_text()
        file.write_text(recipe + "\nhistorical_comparison: reference\nsession_evaluation: true\n")
        run = read_settings(file)["run"]
        active = run["stages"][0]["tiers"]
        assert {"small-rtl", "biased-convolution", "transfer-boundaries"} <= set(active)
        grader = run["grader"]
        argv = {t["name"]: t["argv"] for t in grader["tiers"]}
        assert "--require-dispatch" not in argv["biased-convolution"]
        assert {"--prove", "--runtime-evidence"} <= set(argv["biased-convolution"])
        assert "--confirm-engine" in argv["small-rtl"]
        assert not any("dispatch" in word for word in argv["small-rtl"])
        assert {"historical", "model-session"}.isdisjoint(active)
        assert {"historical", "model-session"} <= {t["name"] for t in grader["tiers"] if t.get("final")}
        assert "$MERLIN_BIASED_CONVOLUTION_PANEL" in grader["private_inputs"]
        assert expected is None or expected == argv
        expected = argv
