"""``merlin oot qualify`` on real engines, with the model's own contraction sites and operands.

Skipped unless the RISC-V toolchain and riscv-tests are found (``MERLIN_EXT_CHIPYARD``
in the environment or ``.env``). The sites come from the small int8 frontend fixture
bundle; ``MERLIN_QUALIFY_BUNDLE`` (for example a ResNet-50 int8 capture) adds a run
of its smallest site on Spike.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from oot_fixtures import make_compiler  # noqa: E402

from merlin.oot import cli, engines  # noqa: E402
from merlin.oot.grading import qualify  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "int8"


def _tools():
    try:
        return execution.Tools.find()
    except execution.ToolsMissing:
        return None


TOOLS = _tools()
needs_spike = pytest.mark.skipif(TOOLS is None or not (TOOLS.bin / "spike").is_file(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")


def _has_simulator() -> bool:
    try:
        return TOOLS is not None and bool(engines.engine("verilator", "gemmini").command(TOOLS, Path("forward.elf")))
    except execution.ToolsMissing:
        return False


@needs_spike
def test_a_correct_compiler_qualifies_on_spike(tmp_path, capsys):
    argv = ["qualify", str(make_compiler(tmp_path / "r")), "--bundle", str(BUNDLE), "--sites", "3", "--seed", "1",
            "--out", str(tmp_path / "out"), "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"], verdict["checks"]
    assert [c["name"] for c in verdict["checks"]] == ["forward.matmul_0", "forward.matmul_1", "forward.matmul_2"]
    assert all("(model operands)" in c["detail"] for c in verdict["checks"])
    assert len(verdict["artifacts"]) == 3 and verdict["metrics"]["sites_chosen"] == 3


@needs_spike
def test_wrong_numbers_fail_on_model_sites(tmp_path):
    result = qualify.qualify(make_compiler(tmp_path / "r", cheat="wrong"), BUNDLE, count=1, seed=1,
                             out=tmp_path / "out")  # fmt: skip
    assert not result["passed"] and "output elements wrong" in result["checks"][0]["detail"]


@pytest.mark.skipif(not _has_simulator(), reason="needs the Verilator simulator of the Gemmini design (examples/designs/gemmini/sims/cycle-accurate.json)")
def test_a_model_site_runs_on_verilator(tmp_path):
    result = qualify.qualify(make_compiler(tmp_path / "r"), BUNDLE, count=1, seed=1, engine="verilator",
                             max_macs=300, out=tmp_path / "out", timeout_s=300)  # fmt: skip
    assert result["passed"], result["checks"]
    assert result["metrics"]["cycles"] > 0


@pytest.mark.skipif(not os.environ.get("MERLIN_QUALIFY_BUNDLE"), reason="set MERLIN_QUALIFY_BUNDLE to a model bundle directory")
@needs_spike
def test_a_real_model_bundle_qualifies_on_spike(tmp_path):
    bundle = Path(os.environ["MERLIN_QUALIFY_BUNDLE"])
    result = qualify.qualify(make_compiler(tmp_path / "r"), bundle, count=1, seed=1, out=tmp_path / "out",
                             max_macs=1 << 22, timeout_s=900)  # fmt: skip
    assert result["metrics"]["sites_total"] > 0 and result["passed"], result["checks"]


# What forward() writes, and whether the whole-phase harness accepts it. Floats are judged under
# merlin.verification's FloatPolicy (a signed zero is numerically equal), integers byte for byte.
CAPTURE_CASES = {
    "exact": ("in[0]", "in[1]", "17", True),
    "signed zero": ("0.0f", "in[1]", "17", True),
    "float off by half": ("in[0]", "in[1] * 1.5f", "17", False),
    "integer off by one": ("in[0]", "in[1]", "18", False),
}


@needs_spike
@pytest.mark.parametrize("case", CAPTURE_CASES)
def test_capture_harness_checks_floats_under_the_policy_and_every_returned_tensor(tmp_path, case):
    import numpy as np

    from merlin.oot.engines import Job
    from merlin.oot.grading import phase

    params = [execution.Param("in", "f32", (2,)), execution.Param("copy", "f32", (2,), True),
              execution.Param("value", "i32", (), True)]
    values = np.array([-0.0, 1.25], np.float32)
    expected = [values.copy(), np.array(17, dtype=np.int32)]
    sources = phase.harness(tmp_path, params, [values], expected)
    first, second, value, passes = CAPTURE_CASES[case]
    implementation = tmp_path / "forward.c"
    implementation.write_text(
        f"void forward(const float *in, float *copy, int *value) {{ copy[0] = {first}; copy[1] = {second}; "
        f"*value = {value}; }}")
    elf = tmp_path / "forward.elf"
    assert not TOOLS.link([*sources, implementation], elf)
    result = execution.Outcome("forward", "whole_phase", {}, False)
    engines.engine("spike", "gemmini").execute(TOOLS, [Job(elf, tmp_path, "gemmini", result)], 60)
    assert result.passed is passes, result.detail
    if case == "float off by half":
        assert "1 failed output checks" in result.detail and "1/2 bitwise differences" in result.detail
        assert "rel_l2_ok=0" in result.detail
    elif not passes:
        assert "1 output elements wrong" in result.detail
