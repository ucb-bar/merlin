"""``merlin oot run --engine spike-timing`` on the real Annotated Spike build.

Skipped unless the toolchain (``MERLIN_EXT_CHIPYARD``) and a spike-timing build
(``MERLIN_EXT_SPIKE_TIMING``: ``spike``, ``libtiming_provider.so``, ``model.json``,
``libgemmini.so``) are found, in the environment or ``.env``. About a second.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from oot_fixtures import make_compiler  # noqa: E402

from merlin.oot import engines  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402


def _available() -> bool:
    try:
        tools = execution.Tools.find()
        engines.engine("spike-timing", "gemmini").files()
    except execution.ToolsMissing:
        return False
    return (tools.bin / "riscv64-unknown-elf-objdump").is_file()


pytestmark = pytest.mark.skipif(not _available(), reason="no toolchain or spike-timing build")


def _compiler(root: Path, cheat: str | None = None) -> Path:
    repo = make_compiler(root, cheat=cheat)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    return repo


def test_a_correct_compiler_gets_estimated_cycles(tmp_path):
    report = execution.run(_compiler(tmp_path / "r"), engine="spike-timing", count=2, seed=5, max_dim=12,
                           out=tmp_path / "out", timeout_s=120)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert verdict["metrics"]["fidelity"] == "cycle-approx"
    for result in report.results:
        profile = result.profile
        assert profile["timing_complete"] and profile["estimated_cycles"] == result.cycles > 0
        assert profile["engine_qualification"] == "not_established"
        assert profile["busy_cycles"]["cpu.issue"] > 0 and profile["instruction_classes"]["cpu.load"] > 0
        assert Path(profile["report"]).is_file()
        # The window is forward() alone, not the whole run.
        assert profile["instructions"] < json.loads(Path(profile["report"]).read_text())["instructions"]


def test_wrong_numbers_fail_on_spike_timing(tmp_path):
    report = execution.run(_compiler(tmp_path / "r", "wrong"), engine="spike-timing", count=1, seed=5, max_dim=12,
                           out=tmp_path / "out", timeout_s=120)  # fmt: skip
    (result,) = report.results
    assert not result.passed and "output elements wrong" in result.detail
