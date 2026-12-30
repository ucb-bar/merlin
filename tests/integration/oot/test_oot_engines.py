"""``merlin oot run`` on real engines: Spike, and the Verilator and gsim simulations of the Gemmini SoC.

Skipped unless the RISC-V toolchain and riscv-tests are found (``MERLIN_EXT_CHIPYARD``
in the environment or ``.env``). The Verilator test runs one tiny program (about five
seconds) and is skipped when the simulator is missing; the gsim test runs two on both
RTL engines and is skipped unless both are installed.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from oot_fixtures import make_compiler  # noqa: E402

from merlin.oot import cli, engines  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402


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


def _compiler(root: Path, cheat: str | None = None) -> Path:
    repo = make_compiler(root, cheat=cheat)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    return repo


@needs_spike
def test_an_unchanged_compiler_is_not_run_again(tmp_path, monkeypatch):
    """Same compiler tree, programs and pinned engine build: the second run reuses every outcome."""
    from merlin.common import cache

    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv(execution.FRESH_ENV, raising=False)
    repo = _compiler(tmp_path / "r")
    first = execution.run(repo, engine="spike", count=3, seed=5, out=tmp_path / "one")
    if not (first.engine_build or {}).get("pinned"):
        pytest.skip("the installed Spike is not the build examples/designs/gemmini/sims/functional.json declares, so outcomes are not reused")
    second = execution.run(repo, engine="spike", count=3, seed=5, out=tmp_path / "two")
    assert not any(r.reused for r in first.results) and all(r.reused for r in second.results)
    assert [(r.passed, r.cycles) for r in second.results] == [(r.passed, r.cycles) for r in first.results]
    assert not (tmp_path / "two").exists() or not any((tmp_path / "two").iterdir())  # nothing compiled or linked
    (repo / "NOTES").write_text("an edit")  # any change to the compiler's tree runs everything again
    third = execution.run(repo, engine="spike", count=3, seed=5, out=tmp_path / "three")
    assert not any(r.reused for r in third.results)
    monkeypatch.setenv(execution.FRESH_ENV, "1")
    assert not any(r.reused for r in execution.run(repo, engine="spike", count=3, seed=5, out=tmp_path / "4").results)


@needs_spike
def test_a_correct_compiler_passes_on_spike(tmp_path):
    report = execution.run(_compiler(tmp_path / "r"), engine="spike", count=3, seed=5, out=tmp_path / "out",
                           keep=True)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert [p["family"] for p in verdict["programs"]] == ["matmul", "matmul_bias", "matmul"]
    cycles = verdict["metrics"]["cycles_by_program"]
    assert len(cycles) == 3 and all(c > 0 for c in cycles.values()) and verdict["metrics"]["cycles"] > 0
    for artifact in verdict["artifacts"]:
        elf = Path(artifact["path"])
        assert elf.is_absolute() and elf.is_relative_to(tmp_path / "out")
        assert artifact["sha256"] == hashlib.sha256(elf.read_bytes()).hexdigest()
        assert artifact["run"] == f"fpga-run-elf {elf} {elf.stem}"


@pytest.mark.parametrize("cheat", ["wrong", "fixed"])
@needs_spike
def test_wrong_numbers_fail_on_spike(tmp_path, cheat):
    report = execution.run(_compiler(tmp_path / "r", cheat), engine="spike", count=2, seed=5, out=tmp_path / "out")
    verdict = execution.verdict(report)
    assert not verdict["passed"]
    assert all("output elements wrong" in c["detail"] for c in verdict["checks"]), verdict["checks"]


@needs_spike
def test_the_cli_compares_with_a_baseline(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("MERLIN_EVAL_SEED", "8")
    candidate, baseline = _compiler(tmp_path / "a"), _compiler(tmp_path / "b")
    argv = ["run", str(candidate), "--count", "2", "--families", "matmul_bias", "--out", str(tmp_path / "out"),
            "--baseline", str(baseline), "--verdict"]  # fmt: skip
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"] and verdict["seed"] == 8
    assert verdict["metrics"]["speedup"] == pytest.approx(1.0, abs=0.01)  # the same compiler on the same programs
    assert (tmp_path / "out" / "baseline").is_dir() and (tmp_path / "out" / "candidate").is_dir()


@pytest.mark.skipif(not _has_simulator(), reason="needs the Verilator simulator of the Gemmini design (examples/designs/gemmini/sims/cycle-accurate.json)")
def test_a_tiny_program_runs_on_verilator(tmp_path):
    report = execution.run(_compiler(tmp_path / "r"), engine="verilator", count=1, seed=5, max_dim=8,
                           out=tmp_path / "out", timeout_s=300)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert verdict["metrics"]["cycles"] > 0


def _has_gsim() -> bool:
    try:
        return engines.engine("gsim", "gemmini").emulator().is_file()
    except execution.ToolsMissing:
        return False


@pytest.mark.skipif(
    not (_has_simulator() and _has_gsim()), reason="needs the Verilator simulator of the Gemmini design (examples/designs/gemmini/sims/cycle-accurate.json) and the gsim emulator (set MERLIN_EXT_GSIM)"
)
def test_gsim_and_verilator_agree_cycle_for_cycle(tmp_path):
    """The exact RTL engines share the RTL and the memory model, so either can grade: the same ELF, the same cycles."""
    # unpinned: this test is about agreement, and must not fail on a host whose builds differ from the pins
    report = execution.run(_compiler(tmp_path / "r"), engine="verilator", count=2, seed=11, max_dim=8,
                           out=tmp_path / "out", timeout_s=300, unpinned=True, keep=True)  # fmt: skip
    assert report.passed, [r.detail for r in report.results]
    jobs = []
    for r in report.results:  # the very same ELFs, on gsim
        outcome = execution.Outcome(r.program, r.family, r.shape, False)
        jobs.append(engines.Job(Path(r.elf), Path(r.elf).parent, "gemmini", outcome))
    engines.engine("gsim", "gemmini").execute(TOOLS, jobs, 300)
    assert all(j.outcome.passed for j in jobs), [j.outcome.detail for j in jobs]
    assert [j.outcome.cycles for j in jobs] == [r.cycles for r in report.results]


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
@needs_spike
def test_sandboxed_compiles_still_see_the_toolchain(tmp_path):
    report = execution.run(_compiler(tmp_path / "r"), engine="spike", count=1, seed=2, out=tmp_path / "out",
                           sandbox=True)  # fmt: skip
    assert report.passed, [r.detail for r in report.results]
