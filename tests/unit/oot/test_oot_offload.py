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

EXPERIMENT = Path(__file__).resolve().parents[3] / "tests/fixtures/agent/gemmini/compiler"


def _judge(stdout: str, code: int | None = 0, fraction: float = offload.HOST_FRACTION) -> offload.Result:
    return offload.judge(offload.Result("p", "matmul", {"m": 2, "k": 2, "n": 2}), stdout, code, fraction)


def test_no_accelerator_command_fails():
    result = _judge("merlin-oot-offload commands=0 right=4 total=4\n")
    assert not result.passed and "issued no accelerator command" in result.detail


def test_outputs_right_without_the_accelerator_fail():
    result = _judge("merlin-oot-offload commands=12 right=3 total=4\n")
    assert not result.passed and "Insufficient evidence" in result.detail
    assert (result.commands, result.right, result.total) == (12, 3, 4)


def test_outputs_that_need_the_accelerator_pass():
    result = _judge("merlin-oot-offload commands=12 right=1 total=4\n")
    assert result.passed and result.right == 1


def test_the_threshold_is_configurable():
    assert not _judge("merlin-oot-offload commands=5 right=1 total=4\n", fraction=0.25).passed


def test_spinning_is_inconclusive():
    assert not _judge("", offload.SPIN_EXIT).passed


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

    for name in ("run.yaml", "run-fpga.yaml"):
        tiers = {t["name"]: t for t in read_settings(EXPERIMENT / name)["grader"]["tiers"]}
        gate, final = tiers["offload"], tiers["offload-final"]
        assert not gate.get("advisory") and not gate.get("final") and "--min-level" not in gate["argv"]
        assert final["final"] and "matmul_bias" in final["argv"][final["argv"].index("--families") + 1]


def test_the_oot_input_is_a_config_choice(tmp_path):
    config = load_config(EXPERIMENT / "run.yaml")
    assert config.oot.input == "merlin.placed"
    assert config.oot.accepts == ("dispatch", "dispatch_bias")
    from merlin.agent.config import read_settings
    raw = read_settings(EXPERIMENT / "run.yaml")
    raw["oot"]["input"] = "merlin.prepared"
    del raw["oot"]["accepts"]
    raw["task"]["paths"]["DESIGN"] = str((EXPERIMENT / "../../../../../examples/designs/gemmini/spec").resolve())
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

    tiers = {t.name: t for t in load_config(EXPERIMENT / "run.yaml").tiers}
    assert doctor._qualify_bundle(tiers["format"]) is None
    assert doctor._qualify_bundle(tiers["public-phase"]) is None  # it names its bundle
    monkeypatch.setenv("MERLIN_QUALIFY_BUNDLE", str(tmp_path))
    assert doctor._qualify_bundle(tiers["model"]).status == "fail"
    (tmp_path / "bundle.json").write_text("{}")
    assert doctor._qualify_bundle(tiers["whole-phase"]).status == "ok"


def test_witness_selection_keeps_masked_trial_and_two_live_draws():
    from merlin.oot.grading.families import residual_program
    from merlin.oot.grading.probe import Program

    shape = {"cm": 16, "f": 1, "ho": 4, "wo": 1, "shortcut": "identity"}
    program = Program("test", residual_program(shape), shape, "residual")
    rows = list(offload.witnesses(program, "unused", {}, 1, 2))
    assert [(offset, [int(m.sum()) for m in masks]) for offset, _, _, masks in rows] == [
        (0, [0, 0]), (1, [1, 1]), (2, [2, 2]),
    ]
    assert not _judge("merlin-oot-offload commands=9 right=0 total=0").passed
    assert not _judge("merlin-oot-offload commands=9 right=0 total=4", 1).passed


def test_clipped_and_rounded_products_are_masked_after_epilogue():
    from merlin.oot.grading.probe import matmul_program
    from merlin.verification import reference
    from merlin.verification.interface import commit

    module = reference.parse(matmul_program(1, 1, 4))
    x = [np.array([[1]], np.int8), np.array([[-1, 1, 5, 9]], np.int8)]
    bias = np.array([[0, 0, 0, 300]], np.int32)
    def output(values):
        return commit(values[0] + bias, ["relu", "scale"], 0.5)
    actual = output(reference.evaluate(module, x))
    control = output(reference.without_products(module, x))
    assert actual.tolist() == [[0, 0, 2, 127]]
    assert (actual != control).tolist() == [[False, False, True, False]]


def test_dma_store_retains_device_provenance():
    from merlin.oot.grading.rtlchecks import parse_log

    lines = [
        "core 0: 3 0x10 (0x13) x1 0x40",
        "core 0: 0x20 (0x7b)",
        "core 0: 3 0x20 (0x7b) mem 0x80 0xaa",
        "core 0: 0x24 (0x23)",
        "core 0: 3 0x24 (0x23) mem 0x80 0x77",
        "core 0: 0x40 (0x13)",
    ]
    trace = parse_log(lines, 32, [], "probe", routines=frozenset())
    assert trace.returned and [e["op"] for e in trace.events] == ["rocc", "device_store", "store"]


def test_large_device_result_cannot_hide_a_host_only_sibling():
    def check(small, totals):
        text = ("merlin-oot-output index=0 right=0 total=100\n"
                f"merlin-oot-output index=1 right={small} total=1\n"
                f"merlin-oot-offload commands=24 right={small} total=101\n")
        return offload.judge(offload.Result("pair", "independent", {}), text, 0, 0.5, observable=totals)

    assert check(0, [100, 1]).passed
    assert "output 1" in check(1, [100, 1]).detail
    assert not check(0, [101]).passed
    assert not check(0, [99, 2]).passed


def test_different_inputs_with_the_same_product_do_not_prove_dependence(monkeypatch):
    from merlin.oot.grading.probe import Program, matmul_program

    program = Program("constant", matmul_program(1, 1, 1), {}, "matmul")
    operands = iter([(1, 6), (2, 3), (4, 2)])
    monkeypatch.setattr(offload, "program_inputs", lambda *args: [np.array([[v]], np.int8) for v in next(operands)])
    rows = list(offload.witnesses(program, "unit", {}, 0, 0, attempts=3))
    assert [row[0] for row in rows] == [0, 2]
