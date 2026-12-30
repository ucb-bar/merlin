"""Versions of the Gemmini fixture compiler graded together on a model's sites give each one's verdict alone.

The versions of ``test_oot_versions_live``: the fixture at ``-O2`` and at ``-O0`` (two git revisions of one
repository) and a byte-identical copy of the first, now on every contraction site of the int8 frontend
fixture bundle with the model's own operands (``qualify --sites all``). Every outcome is executed
(``MERLIN_OOT_FRESH=1``). A baseline (``qualify --baseline``) gets the same per-site cycles as grading the
two versions together. Spike always (when the toolchain is found); spike-timing (cycle-approx) when its pinned
build is found; gsim when its emulator is installed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_oot_versions_live import HAS_SPIKE, TOOLS, _has_gsim, _versions  # noqa: E402

from merlin.oot.grading import qualify, versions  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "int8"
SITES = ["forward.matmul_0", "forward.matmul_1", "forward.matmul_2"]


def _usable(engine: str) -> bool:
    """The engine is on this host and matches its pin (spike-timing estimates cycles at cycle-approx)."""
    try:
        return TOOLS is not None and bool(execution.select("gemmini", engine=engine, tools=TOOLS))
    except (execution.ToolsMissing, ValueError):
        return False


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("spike", marks=pytest.mark.skipif(not HAS_SPIKE, reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")),
        pytest.param("spike-timing", marks=pytest.mark.skipif(not _usable("spike-timing"),
                                                               reason="needs the pinned spike-timing build (set MERLIN_EXT_SPIKE_TIMING)")),
        pytest.param("gsim", marks=pytest.mark.skipif(not _has_gsim(), reason="needs the gsim emulator of the Gemmini design (set MERLIN_EXT_GSIM)")),
    ],
)
def test_versions_on_model_sites_match_each_alone_and_a_baseline_agrees(tmp_path, monkeypatch, engine):
    monkeypatch.setenv(execution.FRESH_ENV, "1")
    repo, copy = _versions(tmp_path)
    options = {"engine": engine, "count": None, "max_macs": 0, "seed": 5, "timeout_s": 600, "tools": TOOLS}
    grading = qualify.grade([f"o2={repo}@HEAD~1", f"o0={repo}@HEAD", f"same={copy}"], BUNDLE,
                            out=tmp_path / "together", **options)  # fmt: skip
    assert grading.passed, grading.verdict()["checks"]
    assert (grading.simulations, grading.shared) == (6, 3)  # the copy's ELFs are the -O2 ELFs
    comparison = grading.comparison()
    assert comparison["programs"] == SITES and comparison["speedup"]["same"] == 1.0
    assert comparison["speedup"]["o0"] < 1.0, comparison
    trees = {"o2": tmp_path / "o2", "o0": tmp_path / "o0", "same": copy}
    versions.checkout(repo, "HEAD~1", trees["o2"])
    versions.checkout(repo, "HEAD", trees["o0"])
    together = grading.verdicts()
    for n, version in enumerate(grading.versions):
        alone = qualify.qualify(trees[version.label], BUNDLE, out=tmp_path / f"alone-{version.label}", **options)
        assert alone["checks"] == together[version.label]["checks"], version.label
        assert alone["metrics"]["cycles_by_program"] == together[version.label]["metrics"]["cycles_by_program"]
        assert [r["sha256"] for r in alone["results"]] == [r.sha256 for r in grading.reports[n].results]
    measured = qualify.qualify(trees["o2"], BUNDLE, out=tmp_path / "baseline", baseline=trees["o0"], **options)
    assert measured["passed"] and measured["metrics"]["baseline_failed"] == {}
    assert measured["metrics"]["cycles_by_program"] == together["o2"]["metrics"]["cycles_by_program"]
    assert measured["metrics"]["baseline_cycles_by_program"] == together["o0"]["metrics"]["cycles_by_program"]
    assert measured["metrics"]["speedup"] > 1.0
    chosen = versions.select(grading, ["passed"], "speedup")
    assert chosen.winner == "o2" and [r["label"] for r in chosen.ranking] == ["o2", "same", "o0"]
