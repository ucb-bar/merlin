"""The model families on real engines: Spike (``functional``) and Annotated Spike (``cycle-approx``).

A reference implementation of every family (the host fixture compiler: upstream MLIR lowered
to the Rocket core, no accelerator) passes at both fidelities, so the families, their inputs
and their oracle hold on the engines the experiment uses. The Gemmini fixture compiler
passes ``matmul`` and refuses every model family: its code generator reads the product's
operand shapes from the signature of ``forward`` and has no lowering for anything else
(im2col layout, float epilogues, residual adds, pools, quantization).

Skipped unless the RISC-V toolchain, a spike-timing build and the MLIR tools are found. About
half a minute. The last test grades real residual blocks of ``$MERLIN_QUALIFY_BUNDLE``.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from gemmini_fixture import make_gemmini_compiler  # noqa: E402
from host_fixture import make_host_compiler, tools_available  # noqa: E402

from merlin.oot import engines  # noqa: E402
from merlin.oot.grading import families  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402

KINDS = tuple(sorted(families.FAMILIES))


def _available() -> bool:
    try:
        execution.Tools.find()
        engines.engine("spike-timing", "gemmini").files()
    except execution.ToolsMissing:
        return False
    return tools_available()


pytestmark = pytest.mark.skipif(not _available(), reason="needs the RISC-V toolchain (set MERLIN_EXT_CHIPYARD), the spike-timing build "
                                "(set MERLIN_EXT_SPIKE_TIMING) and the MLIR tools (set MERLIN_MLIR_INSTALL)")


@pytest.mark.parametrize("fidelity", ["cycle-approx", "functional"])
def test_a_correct_implementation_passes_every_family(tmp_path, fidelity):
    repo = make_host_compiler(tmp_path / "r")
    report = execution.run(repo, fidelity=fidelity, count=2 * len(KINDS), seed=11, families=KINDS, max_dim=12,
                           out=tmp_path / "out", timeout_s=300)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert verdict["metrics"]["fidelity"] == fidelity
    assert {r.family for r in report.results} == set(KINDS)
    assert all(r.cycles and r.cycles > 0 for r in report.results)


def test_a_wrong_epilogue_fails(tmp_path):
    """The oracle catches an implementation that subtracts where the program adds (bias and residual)."""
    repo = make_host_compiler(tmp_path / "r", wrong=True)
    report = execution.run(repo, fidelity="cycle-approx", count=1, seed=2, families=("residual",), max_dim=12,
                           out=tmp_path / "out", timeout_s=300)  # fmt: skip
    (result,) = report.results
    assert not result.passed and "failed output checks" in result.detail, result.detail
    assert "float tensor out0" in result.detail and "rel_l2_ok=0" in result.detail


def test_the_gemmini_fixture_refuses_the_model_families(tmp_path):
    repo = make_gemmini_compiler(tmp_path / "r")
    report = execution.run(repo, fidelity="cycle-approx", count=1 + len(KINDS), seed=11,
                           families=("matmul", *KINDS), max_dim=12, out=tmp_path / "out", timeout_s=300)  # fmt: skip
    by_family = {r.family: r for r in report.results}
    assert by_family["matmul"].passed
    for kind in KINDS:
        assert not by_family[kind].passed and by_family[kind].detail.startswith("compile:"), by_family[kind].detail


@pytest.mark.skipif(not os.environ.get("MERLIN_QUALIFY_BUNDLE"), reason="set MERLIN_QUALIFY_BUNDLE to a model bundle directory")
def test_real_residual_blocks_at_cycle_approx(tmp_path):
    from merlin.oot.grading.blocks import qualify_blocks

    repo = make_host_compiler(tmp_path / "r")
    result = qualify_blocks(repo, Path(os.environ["MERLIN_QUALIFY_BUNDLE"]), count=1, seed=3, out=tmp_path / "out",
                            timeout_s=3600)  # fmt: skip
    if result["metrics"]["blocks_total"] == 0:
        pytest.skip("the bundle has no residual blocks")
    assert result["passed"], result["checks"]
    assert result["metrics"]["fidelity"] == "cycle-approx"
