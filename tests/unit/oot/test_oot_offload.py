"""``merlin oot offload``: the judgement from one Spike run, the harness, the CLI and the experiment wiring."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises

from merlin.agent.codex.settings import ConfigError
from merlin.agent.config import load_config
from merlin.oot import cli
from merlin.oot.grading import offload
from merlin.oot.grading.run import Param

EXPERIMENT = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "experiments" / "compiler"


def _judge(stdout: str, code: int | None = 0, fraction: float = offload.HOST_FRACTION) -> offload.Result:
    return offload.judge(offload.Result("p", "matmul", {"m": 2, "k": 2, "n": 2}), stdout, code, fraction)


def test_no_accelerator_command_fails():
    result = _judge("merlin-oot-offload commands=0 right=4 total=4\n")
    assert not result.passed and "issued no accelerator command" in result.detail


def test_outputs_right_without_the_accelerator_fail():
    result = _judge("merlin-oot-offload commands=12 right=3 total=4\n")
    assert not result.passed and "host core computed them" in result.detail
    assert (result.commands, result.right, result.total) == (12, 3, 4)


def test_outputs_that_need_the_accelerator_pass():
    result = _judge("merlin-oot-offload commands=12 right=1 total=4\n")
    assert result.passed and result.right == 1


def test_the_threshold_is_configurable():
    assert not _judge("merlin-oot-offload commands=5 right=1 total=4\n", fraction=0.25).passed


def test_a_program_spinning_on_commands_depends_on_the_accelerator():
    assert _judge("", offload.SPIN_EXIT).passed


def test_a_program_that_never_returns_or_traps_fails():
    assert "did not return" in _judge("", None).detail and not _judge("", None).passed
    assert not _judge("", 3).passed


def test_the_harness_counts_skipped_commands_and_right_outputs():
    params = [Param("lhs", "i8", (2, 3)), Param("rhs", "i8", (3, 2)), Param("out", "i32", (2, 2), output=True)]
    inputs = [np.ones((2, 3), np.int8), np.ones((3, 2), np.int8)]
    source = offload.harness("p", params, inputs, [np.full((2, 2), 3, np.int32)])
    assert "++merlin_commands" in source and "out_expected" in source and "0x5a5a5a5a" in source
    assert f"tohost_exit({offload.SPIN_EXIT})" in source


def test_the_cli_registers_offload(capsys):
    with pytest.raises(SystemExit):
        cli.main(["offload", "--help"])
    assert "--max-host-fraction" in capsys.readouterr().out


def test_every_arm_of_the_compiler_experiment_is_gated_on_offload():
    from merlin.agent.config import read_settings

    for name in ("run.json", "run-fpga.json"):
        tiers = {t["name"]: t for t in read_settings(EXPERIMENT / name)["grader"]["tiers"]}
        gate, final = tiers["offload"], tiers["offload-final"]
        assert not gate.get("advisory") and not gate.get("final") and "--min-level" not in gate["argv"]
        assert final["final"] and "matmul_bias" in final["argv"][final["argv"].index("--families") + 1]


def test_the_oot_input_is_a_config_choice(tmp_path):
    config = load_config(EXPERIMENT / "run.json")
    assert config.oot.input == "merlin.placed"
    assert config.oot.accepts == ("dispatch", "dispatch_bias")
    raw = json.loads((EXPERIMENT / "run.json").read_text())
    raw["oot"]["input"] = "merlin.prepared"
    del raw["oot"]["accepts"]
    raw["task"]["paths"]["DESIGN"] = str((EXPERIMENT / "../../spec").resolve())
    for key in ("prompt_file", "instructions_file"):
        raw["task"][key] = str(EXPERIMENT / raw["task"][key])
    raw["task"]["tool_inputs"] = {}
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str((EXPERIMENT / tier["cwd"]).resolve())
    (tmp_path / "run.json").write_text(json.dumps(raw))
    assert load_config(tmp_path / "run.json").oot.input == "merlin.prepared"
    raw["oot"]["input"] = "linalg"
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="oot.input"):
        load_config(tmp_path / "run.json")


def test_doctor_requires_the_bundle_a_qualify_tier_grades(monkeypatch, tmp_path):
    from merlin.agent import doctor
    from merlin.agent.config import load_config

    tiers = {t.name: t for t in load_config(EXPERIMENT / "run.json").tiers}
    assert doctor._qualify_bundle(tiers["format"]) is None
    assert doctor._qualify_bundle(tiers["public-phase"]) is None  # it names its bundle
    monkeypatch.setenv("MERLIN_QUALIFY_BUNDLE", str(tmp_path))
    assert doctor._qualify_bundle(tiers["model"]).status == "fail"
    (tmp_path / "bundle.json").write_text("{}")
    assert doctor._qualify_bundle(tiers["whole-phase"]).status == "ok"
