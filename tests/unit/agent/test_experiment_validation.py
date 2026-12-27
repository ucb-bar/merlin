"""Invalid treatments and dense cohorts must fail before preparing a study."""

import json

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
    base = document["arms"][0]
    reject("duplicate name", arms=[{**base, "without": ["cca", "cca"]}])
    reject("duplicate experiment arm", arms=[base, base])
    reject("duplicate experiment arm", arms=[
        {**base, "with": ["schedule", "transformations"]},
        {**base, "with": ["transformations", "schedule"]},
    ])


def test_feedback_requires_valid_level_and_bound_tools(pilot):
    document, reject = pilot
    base = document["arms"][0]
    reject("unknown experiment.feedback_level", arms=[{**base, "feedback_level": False}])
    reject("unknown experiment.feedback", arms=[{**base, "feedback": ["typo"]}])
    reject("cca-brief requires", arms=[{"level": 3}, {**base, "feedback": ["cca-brief"]}])
