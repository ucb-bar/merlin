"""``merlin oot run --engine firesim`` on a real FPGA: one job of three tiny programs, about five minutes.

Skipped unless ``MERLIN_TEST_FPGA=1``: a job holds the FPGA slot
for minutes, so this never runs by default. It also needs ``fpga-run-elf``, AWS credentials,
the host's results prefix and image id (``MERLIN_EXT_FIRESIM_RESULTS``, ``MERLIN_EXT_GEMMINI_AGFI``)
and the RISC-V toolchain (``MERLIN_EXT_CHIPYARD``).
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from oot_fixtures import make_compiler  # noqa: E402

from merlin.oot.grading import run as execution  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("MERLIN_TEST_FPGA") != "1" or shutil.which("fpga-run-elf") is None,
    reason="FPGA test: set MERLIN_TEST_FPGA=1 on a host with fpga-run-elf on PATH, AWS credentials and the RISC-V toolchain (a job holds the FPGA for minutes)",
)


def test_three_tiny_programs_run_in_one_fpga_job(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_ALLOW_FPGA", "1")
    repo = make_compiler(tmp_path / "r")
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    report = execution.run(repo, engine="firesim", count=3, seed=5, max_dim=8, out=tmp_path / "out", timeout_s=1800)
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert verdict["metrics"]["fidelity"] == "fpga-sim"
    profiles = verdict["metrics"]["profile_by_program"].values()
    assert len({p["s3_prefix"] for p in profiles}) == 1  # one submission
    assert all(p["pinned"] and p["hw_config"] for p in profiles)
