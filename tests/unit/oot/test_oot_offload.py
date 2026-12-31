"""``merlin oot offload``: the judgement from one Spike run, the harness, the CLI and the experiment wiring."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.assertions import raises

from merlin.agent.codex.settings import ConfigError
from merlin.agent.config import load_config
from merlin.contracts import load_design
from merlin.oot import cli, designs
from merlin.oot.grading import offload
from merlin.oot.grading.families import FAMILIES
from merlin.oot.grading.probe import Program, draw
from merlin.oot.grading.run import Param, signature
from merlin.oot.repository.forms import legal_regions
from merlin.verification.reference import storage_dtype

EXPERIMENT = Path(__file__).resolve().parents[3] / "tests/fixtures/agent/gemmini/compiler"


def _judge(stdout: str, code: int = 0, fraction: float = offload.HOST_FRACTION) -> offload.Result:
    return offload.judge(offload.Result("p", "matmul", {"m": 2, "k": 2, "n": 2}), stdout, code, fraction)


def test_no_accelerator_command_fails():
    result = _judge("merlin-oot-offload commands=0 right=4 total=4\n")
    assert not result.passed and "issued no accelerator command" in result.detail


def test_outputs_right_without_the_accelerator_fail():
    result = _judge("merlin-oot-offload commands=12 right=3 total=4\n")
    assert not result.passed and "Insufficient evidence" in result.detail
    assert (result.commands, result.right, result.total) == (12, 3, 4)


def test_a_program_without_an_output_that_needs_a_product_fails():
    assert not _judge("merlin-oot-offload commands=12 right=0 total=0\n").passed


def test_outputs_that_need_the_accelerator_pass():
    result = _judge("merlin-oot-offload commands=12 right=1 total=4\n")
    assert result.passed and result.right == 1


@pytest.mark.parametrize(("produced", "passed"), [([0, 5, 0, 7], True), ([0, 5, 0, 3], False)])
def test_only_outputs_that_need_a_product_count(tmp_path, produced, passed):
    def array(name, values):
        return f"int {name}[] = {{{', '.join(map(str, values))}}};\n"

    (tmp_path / "count.c").write_text(
        "#include <stdio.h>\n" + array("out", produced) + array("out_expected", [0, 5, 0, 3])
        + array("out_live", [0, 0, 0, 1]) + "int main(void) { long right = 0, total = 0;\n"
        + offload.COUNT.format(size=4, name="out", test="out[i] == out_expected[i]", output=offload.OUTPUT, index=0)
        + f'printf("{offload.MARKER} commands=12 right=%ld total=%ld\\n", right, total); }}')
    subprocess.run(["cc", str(tmp_path / "count.c"), "-o", str(tmp_path / "count")], check=True)
    result = _judge(subprocess.run([tmp_path / "count"], capture_output=True, text=True, check=True).stdout)
    assert (result.passed, result.total) == (passed, 1)


def _witnesses(family: str, shape: dict, seed: int = 5) -> list:
    return list(offload.witnesses(Program(family, FAMILIES[family].program(shape), shape, family), "unit", {}, seed, 0))


def test_a_shortcut_and_a_bias_reach_the_output_when_every_product_is_zero():
    shape = {"cin": 4, "cm": 1, "f": 4, "h": 2, "w": 2, "stride": 1, "shortcut": "identity"}
    for _, inputs, (value,), (live,) in _witnesses("block", shape):
        idle = np.maximum(inputs[0] + inputs[-1].reshape(1, 4, 1, 1), 0)
        np.testing.assert_array_equal(live, value != idle)
        assert idle.any()


def test_a_pool_has_no_weights_so_all_its_nonzero_outputs_count():
    rows = _witnesses("pool", {"pool": "avg", "c": 3, "h": 2, "w": 2})
    assert len(rows) == 2
    for _, _, (value,), (live,) in rows:
        np.testing.assert_array_equal(live, value != 0)


def test_every_region_has_an_output_that_needs_the_accelerator():
    spec = load_design(designs.root() / "gemmini/spec")
    manifest = SimpleNamespace(outlined_dispatches=True, tile_mappings=(), region_mappings=tuple(legal_regions(spec)))
    drawn = draw(24, 7, kinds=("dispatch_region",), max_dim=16, unit="gemmini", manifest=manifest, design=designs.root() / "gemmini")
    for program in drawn:
        rows = list(offload.witnesses(program, "gemmini", {}, 7, 0))
        assert len(rows) == min(2, 1 + sum(not p.output for p in signature(program.text)))
        assert all(live.any() for *_, (live,) in rows)


def test_the_threshold_is_configurable():
    assert not _judge("merlin-oot-offload commands=5 right=1 total=4\n", fraction=0.25).passed


def test_spinning_is_inconclusive():
    assert not _judge("", offload.SPIN_EXIT).passed


def test_a_program_that_traps_fails():
    assert not _judge("", 3).passed


def test_the_harness_counts_skipped_commands_and_right_outputs():
    params = [Param("lhs", "i8", (2, 3)), Param("rhs", "i8", (3, 2)), Param("out", "i32", (2, 2), output=True)]
    inputs = [np.ones((2, 3), np.int8), np.ones((3, 2), np.int8)]
    source = offload.harness("p", params, inputs, [np.full((2, 2), 3, np.int32)],
                             [np.ones((2, 2), bool)])
    assert "++merlin_commands" in source and "out_expected" in source and "0x5a5a5a5a" in source
    assert f"tohost_exit({offload.SPIN_EXIT})" in source


@pytest.mark.parametrize(("element", "within"), [("i32", False), ("f32", True), ("bf16", True)])
def test_a_float_output_near_its_golden_is_right_without_the_accelerator(element, within):
    source = offload.harness("p", [Param("out", element, (4,), output=True)], [], [np.ones(4, storage_dtype(element))])
    assert ("<= " in source.split("hits += ")[1].split("live++")[0]) is within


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


def test_a_check_of_no_program_does_not_pass():
    assert not offload.verdict(offload.Report("unit", 0, 0.5))["passed"]
