"""Public workloads drive assignment even when a design has no dense panel."""

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.agent import workflow
from merlin.agent.config import ConfigError, GradeTier
from merlin.agent.team import Team
from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.oot.repository import package_merge
from merlin.testgen.workload.study_timing import SCHEMA

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


@pytest.mark.parametrize("name", ["gemmini", "mx_gemmini", "atlas"])
def test_inventory_lists_each_design_mapping_and_application(name):
    design = load_design(DESIGNS / name / "spec")
    r = workflow.inventory(design)
    assert set(r["mappings"]) == design.software["mappings"].keys()
    assert r["applications"] and r["target"] == name
    if name == "atlas":
        assert "relu" in r["elementwise"]


def _bundle(directory, names, *, contents=None):
    manifest = directory / "bundle/bundle.json"
    programs = [
        dict(
            name=k,
            dir=k,
            aten_ops=["aten.relu.default"],
            census={"families": ["elementwise"]},
            results=[{}],
        )
        for k in names
    ]
    for row in programs:
        folder = manifest.parent / row["name"]
        folder.mkdir(parents=True, exist_ok=True)
        row["files"] = {}
        for file in ("model.mlir", "inputs.npz"):
            path = folder / file
            path.write_text((contents or {}).get(row["name"], row["name"]))
            row["files"][file] = {"sha256": sha256_file(path)}
    manifest.write_text(json.dumps({"programs": programs}))
    return sha256_file(manifest)


@pytest.fixture
def timing(tmp_path):
    design = load_design(DESIGNS / "atlas/spec")
    path = tmp_path / "panel.json"
    path.write_text(
        json.dumps(
            dict(
                target=design.name,
                design_sha256=design.sha256,
                schema=SCHEMA,
                development=True,
                bundle_sha256=_bundle(tmp_path, ["a", "b"]),
                families={"vpu-activation": ["a"], "vpu-tail": ["b"]},
            )
        )
    )
    return path, design


def test_public_only(timing):
    path, design = timing
    for changes in [
        {"target": "unknown"},
        {"development": False},
        {"bundle_sha256": "stale"},
        {"families": {"one": ["a"], "two": ["a"]}},
        {"families": {"one": ["b"]}},
    ]:
        r = json.loads(path.read_text())
        path.write_text(json.dumps(r | changes))
        with pytest.raises(ConfigError):
            workflow.evidence(path, design)
        path.write_text(json.dumps(r))


def test_fresh_levels_score_the_same_prepared_families(timing, monkeypatch):
    from merlin.agent import stages
    from merlin.agent.config import load_config
    from merlin.agent.study import load_study

    path, _ = timing
    root = DESIGNS.parent / "experiments/full"
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    design = load_design(DESIGNS / "gemmini/spec")
    public = json.loads(path.read_text())
    public.update(target=design.name, design_sha256=design.sha256,
                  families={"projection": ["a"], "new-family": ["b"]})
    path.write_text(json.dumps(public))
    scored = path.parent / "scored"
    scored.mkdir()
    catalog = scored / "panel.json"
    private = dict(public, development=False, bundle_sha256=_bundle(scored, ["hidden", "held"]),
                   families={"projection": ["hidden"], "new-family": ["held"]})
    catalog.write_text(json.dumps(private))
    environment = {"MERLIN_DEVELOPMENT_TIMING_WITNESSES": str(path), "MERLIN_STUDY_TIMING_PANEL": str(scored)}
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    for name in ("el1-native", "el2-framework", "el3-optimizer", "el4-experts"):
        source = root / f"{name}.yaml"
        cfg = load_config(source)
        plan = stages.load(source, cfg)
        stage, = plan.stages
        assert stage.reuse_executions
        assert stage.objective.tiers == ("model-development", "dense-speed", "new-family-speed", "projection-speed")
        assert all(plan.tier(t).measure and t in stage.tiers for t in stage.objective.tiers)
        assert plan.base.tool_inputs == cfg.tool_inputs
        assert "hidden" not in json.dumps(plan.workflow)
        assert {t.name for t in plan.base.tiers if t.measure} == set(stage.objective.tiers)
        replay = {t.name.removeprefix("replay-"): t for t in plan.base.tiers if t.name.startswith("replay-")}
        assert set(replay) == set(stage.objective.tiers)
        for original, tier in replay.items():
            assert tier.final and not tier.measure and tier.name not in stage.tiers
            assert tier.argv == plan.tier(original).argv
        if name == "el1-native":
            assert not cfg.bound("development")
    config, = load_study(root / "el1-native.yaml").run_configs
    receipt = workflow.pin(config, environment)
    assert receipt["workflow"]["families"].keys() == public["families"].keys()
    assert receipt["scored_cases"] == {"projection": 1, "new-family": 1}
    exposure = receipt["exposure"]
    assert exposure["development_witnesses"] == exposure["timing_feedback"] == receipt["scored_cases"]
    assert set(exposure["frozen_objective_replays"]) == {"replay-" + n for n in exposure["selection_objectives"]}
    assert not set(exposure["final_only_tiers"]).intersection(exposure["frozen_objective_replays"])
    assert "hidden" not in json.dumps(receipt) and "held" not in exposure["timing_feedback"]
    private["bundle_sha256"] = _bundle(scored, ["hidden", "held"], contents={"held": "b"})
    # Same public program, new name and operand bytes.
    manifest = scored / "bundle/bundle.json"
    bundle = json.loads(manifest.read_text())
    operands = scored / "bundle/held/inputs.npz"
    operands.write_bytes(b"independent operands")
    bundle["programs"][1]["files"]["inputs.npz"]["sha256"] = sha256_file(operands)
    manifest.write_text(json.dumps(bundle))
    private["bundle_sha256"] = sha256_file(manifest)
    catalog.write_text(json.dumps(private))
    with pytest.raises(ConfigError, match="cases overlap"):
        workflow.pin(config, environment)
    private["families"]["projection"] = ["held"]
    catalog.write_text(json.dumps(private))
    with pytest.raises(ConfigError, match="exactly one family"):
        workflow.pin(config, environment)
    private["families"]["projection"] = []
    catalog.write_text(json.dumps(private))
    with pytest.raises(ConfigError, match="public and scored"):
        workflow.pin(config, environment)
    private["families"].pop("projection")
    catalog.write_text(json.dumps(private))
    with pytest.raises(ConfigError, match="public and scored"):
        workflow.pin(config, environment)


def test_additional_functional_names_do_not_prove_novelty():
    gate = {"selected": ["visible"], "full_cases": {
        name: {"artifacts": {"interface": {"sha256": digest}} if digest else {}}
        for name, digest in (("visible", "a"), ("alias", "a"), ("another", "b"), ("unknown", None))
    }}
    assert workflow._gate_overlap(gate) == {
        "selected_count": 1, "additional_count": 3, "additional_same_interface": 1, "missing_interface_digests": 1,
    }


def test_timing_only_derivation(timing, monkeypatch):
    path, design = timing

    @dataclass
    class Base:
        tiers: tuple

        def bound(self, key):
            return {"timing": path} if key == "development" else {}

        def validate(self):
            assert len(self.tiers) == len({tier.name for tier in self.tiers})

        oot = SimpleNamespace(design_input="design")
        inputs = {"design": DESIGNS / "atlas/spec"}

    base = Base(
        (GradeTier("common", ("check",), path.parent, gate_group="correctness"),
         GradeTier("release", ("python", "-m", "merlin.oot", "rtl-checks", "--families", "a,b"),
                   path.parent, gate_group="correctness"))
    )
    items = [
        dict(tiers=["common"], early_tuning=True),
        dict(team=True, tiers=[], objective={}),
        dict(tiers=[], objective={"tier": "model"}),
    ]
    extended, stages, r = workflow.derive(base, items)
    assert list(stages[1]["specialists"]) == ["vpu-activation", "vpu-tail"]
    assert "release" in r["release_gates"]
    assert all("release" in stage["tiers"] for stage in stages)
    from merlin.agent.nodes.steps.grade import Check, Verdict
    from merlin.agent.recovery import readiness

    # The second family lacks any positive evidence. Only the first can start.
    verdict = Verdict(False, (Check("common/one", True), Check("vpu-activation-ready/one", True),
                              Check("release/b", False)))
    requirements = stages[0]["early_specialists"]
    assert readiness(requirements, verdict) == {"vpu-activation": [], "vpu-tail": ["vpu-tail-ready"]}
    broken = Verdict(False, verdict.checks, error="grader exception")
    assert all(readiness(requirements, broken).values())
    for name, role in stages[1]["specialists"].items():
        assert "aten.relu.default" in role["goal"]
        assert stages[0]["early_specialists"][name] == ["common", name + "-ready"]
        assert name + "-speed" in stages[2]["objective"]["minimums"]
        assert r["families"][name]["witnesses"] == 1
    assert sum("--catalog-baseline" in t.argv for t in extended.tiers) == 2
    assert sum("--development-family" in t.argv for t in extended.tiers) == 2

    # A functional witness alone cannot cover the public performance layouts.
    extra = path.parent / "tiny.json"
    extra.write_text(json.dumps({"full_cases": {"tiny": {"family": "vpu-tail"}}}))
    monkeypatch.setenv("MERLIN_TEST_PANEL", str(extra))
    probe = GradeTier("tiny", ("check", "--kind", "functional", "--panel-env", "MERLIN_TEST_PANEL"),
                      path.parent, gate_group="correctness")
    existing = next(t for t in extended.tiers if t.name == "vpu-tail-ready")
    both, derived, report = workflow.derive(Base((*base.tiers, probe, existing)), items)
    assert derived[0]["early_specialists"]["vpu-tail"] == ["common", "tiny", "vpu-tail-ready"]
    assert {"tiny", "vpu-tail-ready"} <= set(report["release_gates"])
    assert len(both.tiers) == 7

    from merlin.agent.config import Objective
    for stage in items[1:]:
        stage["objective"]["metric"] = "peak_percent"
    peak, stages, _ = workflow.derive(base, items)
    assert all("--catalog-baseline" not in t.argv for t in peak.tiers)
    team = Objective(**stages[1]["objective"])
    assert team.tiers == ("vpu-activation-speed", "vpu-tail-speed")
    assert not team.minimums
    assert team.for_tier(team.tiers[1]).tiers == ("vpu-tail-speed",)
    assert Objective(**stages[2]["objective"]).tiers == ("model", *team.tiers)


def test_priority_keeps_lead_and_resume_order():
    names = ["base", "small", "large", "unknown"]
    plan = SimpleNamespace(
        workflow={"families": {n: {"evidence_tiers": [n]} for n in names}}, stages=[0]
    )

    def metric(c):
        return {
            "profile_by_program": {
                "p": {
                    "activity": {
                        "cycles": c,
                        "roofline": {
                            "service_lower_bounds": {"read": 10, "compute": 15}
                        },
                    }
                }
            }
        }

    metrics = {"small": metric(20), "large": metric(100)}
    driver = SimpleNamespace(
        plan=plan, _stored=lambda *_: SimpleNamespace(metrics_by_tier=metrics)
    )
    team = SimpleNamespace(
        driver=driver,
        team={},
        seed=SimpleNamespace(commit="c"),
        arms=[dict(arm=i, specialty=n) for i, n in enumerate(names)],
    )
    assert Team.author_order(team) == [0, 3, 2, 1]
    metrics.clear()
    assert Team.author_order(team) == [0, 3, 2, 1]


def test_aggregate_only_independent_package_extensions():
    def spec(names):
        paths = {"unit": "src", **{"unit." + k: "src/" + k for k in names}}
        return (
            "[tool.setuptools]\npackages = "
            + json.dumps(list(paths))
            + "\n[tool.setuptools.package-dir]\n"
            + "".join(f'"{k}" = "{v}"\n' for k, v in paths.items())
        )

    original, a, b = map(spec, ["", "a", "b"])
    assert tomllib.loads(package_merge.merge(original, b, a)) == tomllib.loads(
        spec("ab")
    )
    for bad in [
        b.replace("src/b", "other"),
        b + '\n[project]\nversion="2"\n',
        a,
        "bad",
    ]:
        assert package_merge.merge(original, a, bad) is None


def test_optional_panel_is_never_caller_supplied(tmp_path):
    from merlin.agent.nodes.tools import TOOLS
    from merlin.agent.nodes.tools.broker import Broker

    path = tmp_path / "assignment.json"
    path.write_text('{"cases": []}')
    bindings = {"development": {"assignment": path}}
    broker = Broker([TOOLS["development"]], tmp_path, [], None, bindings)
    try:
        action = broker.actions["development_replay"][1]
        for key in ("timing", "panel", "bundle"):
            assert key not in action.input_schema()["properties"]
            text, error = broker.call(
                "development_replay", {"case": "x", key: "outside"}
            )
            assert error and "supplied by the run" in text
    finally:
        broker.close()


def test_slot_reassignment_uses_latest_public_probes():
    from merlin.agent.workflow import priority

    families = {
        name: dict(evidence_tiers=[name], application_occurrences=count)
        for name, count in [("lead", 1), ("cold", 1), ("hot", 4)]
    }
    workflow = {"families": families}

    def metrics(cold, hot):
        def probe(cycles):
            return {
                "profile_by_program": {
                    "example": {
                        "activity": {
                            "cycles": cycles,
                            "roofline": {"service_lower_bounds": {"read": 10}},
                        }
                    }
                }
            }

        return {"cold": probe(cold), "hot": probe(hot)}

    driver = SimpleNamespace(
        plan=SimpleNamespace(workflow=workflow),
        _stored=lambda *_: SimpleNamespace(
            error=None, metrics_by_tier=metrics(110, 30),
            measured={"timed": {"passed": True, "metrics": metrics(70, 30)["cold"]}},
        ),
        _save=lambda: None,
    )
    families["cold"]["measure"] = "timed"
    state = {"public_priority": priority(workflow, metrics(110, 30))}
    team = SimpleNamespace(
        driver=driver,
        stage="performance",
        team=state,
        seed=SimpleNamespace(commit="start"),
        incumbent=SimpleNamespace(commit="start"),
        arms=[{"specialty": k} for k in families],
        directories=list(families),
        owner_paths=[],
    )
    waiting = [SimpleNamespace(run_dir=n) for n in ("hot", "cold")]
    assert Team.select_author(team, waiting).run_dir == "cold"
    team.incumbent.commit = "next"
    assert Team.select_author(team, waiting).run_dir == "hot"
    assert state["allocation"][-1]["priority"]["hot"]["weighted_slack_cycles"] == 80


def test_specialists_leave_moves_and_cross_owner_edits_to_lead():
    from merlin.agent.specialists import conflicts, ownership

    roles = ownership(["lead", "foo-bar", "bar"])
    assert roles["foo-bar"][0] == "dialect/transforms/passes/foo_bar/"
    wiring = ["pipeline.py", "tests/foo_bar/example.py", "tests/barrier.py"]
    assert not conflicts(roles, "foo-bar", wiring, ["notes/foo_bar.md"])
    assert not conflicts(roles, "foo-bar", ["conversion/input_to_tile/rules/foo_bar.py"], [])
    for path in ("tests/bar/other.py", "notes/bar.md", "dialect/transforms/passes/bar/x.py",
                 "conversion/input_to_tile/rules/bar.py"):
        assert "belongs to bar" in conflicts(roles, "foo-bar", [path], [])
    assert "shared path" in conflicts(roles, "foo-bar", wiring, ["pipeline.py"])


def test_integration_waste_includes_regraded_work_only_once():
    from merlin.agent.team import integration_costs

    assert integration_costs([
        dict(status="accepted", grade_seconds=8, attempts=[dict(seconds=4, superseded=True), dict(seconds=8)]),
        dict(status="discarded", grade_seconds=5),
        dict(status="overlap"),
    ]) == dict(retained_grade_seconds=8, unretained_grade_seconds=9, superseded_grade_seconds=4)


def test_adaptive_queue_keeps_high_attainment_with_expensive_padding_visible():
    from merlin.agent.workflow import order, priority

    workflow = {"families": {k: {"evidence_tiers": [k]} for k in ("waiting", "padded")}}

    def probe(compute):
        activity = {
            "cycles": 1000, "useful_macs": 400, "roofline": {"peak_macs_per_cycle": 4},
            "service": {"limit": "compute", "service_cycles": {"compute": compute, "load": 50}},
            "streams": {"compute": {"unit": "MAC", "amount": 4 * compute, "capacity_per_cycle": 4}},
        }
        return {"profile_by_program": {"example": {"activity": activity}}}

    scores = priority(workflow, {"waiting": probe(300), "padded": probe(950)})
    assert scores["padded"]["weighted_slack_cycles"] == 50
    assert scores["padded"]["weighted_sensitivity_cycles"] == 850
    assert order(workflow["families"], scores) == ["padded", "waiting"]
