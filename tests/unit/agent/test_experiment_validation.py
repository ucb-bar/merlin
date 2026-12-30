"""Invalid treatments and dense cohorts must fail before preparing a study."""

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
