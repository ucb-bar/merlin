"""Versions of the Gemmini fixture compiler graded together, on real engines, give each one's verdict alone.

Three versions: the fixture at ``-O2`` and at ``-O0`` (two git revisions of one repository; the
host loop around the RoCC commands costs different cycles) and a byte-identical copy of the first
as a plain directory, whose ELFs are the first's and are simulated once. Every outcome is executed
(``MERLIN_OOT_FRESH=1``), so the comparison with grading each version alone is a real one. Spike
always (when the toolchain is found); gsim, with tiny programs, when its emulator is installed.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from gemmini_fixture import make_gemmini_compiler

from merlin.oot import engines
from merlin.oot.grading import run as execution
from merlin.oot.grading import versions

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


def _tools():
    try:
        return execution.Tools.find()
    except execution.ToolsMissing:
        return None


def _has_gsim() -> bool:
    try:
        return engines.engine("gsim", "gemmini").emulator().is_file()
    except execution.ToolsMissing:
        return False


TOOLS = _tools()
HAS_SPIKE = TOOLS is not None and (TOOLS.bin / "spike").is_file()


def _versions(root: Path) -> tuple[Path, Path]:
    """The fixture at -O2 (HEAD~1) and -O0 (HEAD) in one repository, and a copy of the -O2 tree."""
    repo = make_gemmini_compiler(root / "repo")
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*GIT, "-C", str(repo), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(repo), "commit", "-qm", "O2"], check=True)
    copy = root / "copy"
    shutil.copytree(repo, copy, ignore=shutil.ignore_patterns(".git"))
    emitter = repo / "conversion" / "isa_to_llvm" / "__init__.py"
    emitter.write_text(emitter.read_text().replace('"-O2"', '"-O0"'))
    subprocess.run([*GIT, "-C", str(repo), "commit", "-qam", "O0"], check=True)
    return repo, copy


@pytest.mark.parametrize(
    ("engine", "count", "max_dim"),
    [
        pytest.param("spike", 3, 32, marks=pytest.mark.skipif(not HAS_SPIKE, reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")),
        pytest.param("gsim", 2, 8, marks=pytest.mark.skipif(not _has_gsim(), reason="needs the gsim emulator of the Gemmini design (set MERLIN_EXT_GSIM)")),
    ],
)
def test_versions_graded_together_match_each_graded_alone(tmp_path, monkeypatch, engine, count, max_dim):
    monkeypatch.setenv(execution.FRESH_ENV, "1")
    repo, copy = _versions(tmp_path)
    options = {"engine": engine, "count": count, "seed": 5, "max_dim": max_dim, "timeout_s": 600, "tools": TOOLS}
    grading = versions.grade([f"o2={repo}@HEAD~1", f"o0={repo}@HEAD", f"same={copy}"], out=tmp_path / "together",
                             **options)  # fmt: skip
    assert grading.passed, grading.verdict()["checks"]
    assert not (tmp_path / "together" / "revisions").exists()  # the scratch trees are gone
    assert (grading.simulations, grading.shared) == (2 * count, count)  # the copy's ELFs are the -O2 ELFs
    comparison = grading.comparison()
    assert comparison["speedup"]["same"] == 1.0 and comparison["speedup"]["o0"] < 1.0, comparison
    trees = {"o2": tmp_path / "o2", "o0": tmp_path / "o0", "same": copy}
    versions.checkout(repo, "HEAD~1", trees["o2"])
    versions.checkout(repo, "HEAD", trees["o0"])
    for version, report in zip(grading.versions, grading.reports, strict=True):
        alone = execution.run(trees[version.label], out=tmp_path / f"alone-{version.label}", **options)
        assert [(r.program, r.passed, r.cycles) for r in report.results] == \
               [(r.program, r.passed, r.cycles) for r in alone.results], version.label  # fmt: skip
        assert [r.sha256 for r in report.results] == [r.sha256 for r in alone.results]  # the same ELFs
        assert execution.verdict(report)["checks"] == execution.verdict(alone)["checks"]
        assert execution.verdict(report)["metrics"]["cycles"] == execution.verdict(alone)["metrics"]["cycles"]
