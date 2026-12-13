"""Scoring and transfer-admission regressions. These tests never launch Verilator."""

import os
from pathlib import Path
from types import SimpleNamespace

import grade
import pytest
import speed

from merlin.contracts.io import write_design
from merlin.oot.engines import Outcome
from merlin.oot.grading.run import RunReport


def report(cycles, *, fidelity="cycle-accurate", seed=1, passed=True):
    row = Outcome(grade.MAPPING, "matmul", {"m": 32, "n": 32, "k": 32}, passed, cycles=cycles)
    row.profile = {"operands_sha256": "same operands", "guarded_golden_sha256": "same golden"}
    return RunReport("verilator-atlas", seed, results=[row], engine_build={"pinned": True}, fidelity=fidelity)


def test_confirm_uses_unrounded_paired_cycles_and_requires_correct_outputs():
    candidate = report(10_000)
    rounded = speed.comparison(candidate, report(10_199), confirm=True)
    assert rounded["metrics"]["speedup"] == 1.02 and not rounded["passed"]
    assert speed.comparison(candidate, report(10_200), confirm=True)["passed"]
    wrong = speed.comparison(report(1, passed=False), report(10_200), confirm=True)
    assert not wrong["passed"] and wrong["metrics"]["speedup"] is None


def test_private_gain_cannot_mask_a_public_regression():
    candidate, baseline = report(101), report(100)
    for run, cycles in ((candidate, 50), (baseline, 100)):
        private = report(cycles).results[0]
        private.program += "/held-out"
        run.results.append(private)
    result = speed.comparison(candidate, baseline, confirm=True)
    assert result["metrics"]["speedup"] > 1.02 and not result["passed"]


def test_confirmation_grades_the_same_image_on_both_inputs(monkeypatch, tmp_path):
    calls = []
    choice = SimpleNamespace(engine=SimpleNamespace(name="verilator-atlas", fidelity="cycle-accurate"),
                             engine_build={"pinned": True}, choice={})

    def compile_image(design, repo):
        calls.append(("compile", repo))
        return b"checked image"

    def measure(design, image, choice, tools, seed, directory):
        calls.append((directory.name, image, seed))
        return report(100).results[0]

    monkeypatch.setattr(grade, "compile_image", compile_image)
    monkeypatch.setattr(grade, "grade_image", lambda design, image, **kwargs: calls.append(("penguin", image)))
    monkeypatch.setattr(speed, "measure", measure)
    checked = speed.evaluate("compiler", None, choice, None, [0, 7], tmp_path / "candidate")
    assert calls == [("compile", "compiler"), ("penguin", b"checked image"),
                     ("public", b"checked image", 0), ("held-out", b"checked image", 7)]
    assert [r.program for r in checked.results] == [grade.MAPPING, f"{grade.MAPPING}/held-out"]


def test_functional_and_unpaired_results_cannot_supply_an_objective():
    for other in (report(100, fidelity="functional"), report(100, seed=2)):
        with pytest.raises(ValueError, match="same inputs and pinned RTL"):
            speed.comparison(report(1), other, confirm=False)
    unpinned = report(100)
    unpinned.engine_build = {"pinned": False}
    with pytest.raises(ValueError, match="same inputs and pinned RTL"):
        speed.comparison(unpinned, unpinned, confirm=True)
    other = report(100)
    other.results[0].profile["operands_sha256"] = "different"
    with pytest.raises(ValueError, match="same inputs and pinned RTL"):
        speed.comparison(report(100), other, confirm=False)
    for cycles in (None, 0):
        with pytest.raises(ValueError, match="positive RTL cycles"):
            speed.comparison(report(cycles), report(100), confirm=True)


def test_qualified_image_traffic_and_incomplete_retirement(monkeypatch, tmp_path):
    if not (os.getenv("MERLIN_ATLAS_MXU0_FIXTURE") and os.getenv("MERLIN_RTL_FACTS")):
        pytest.skip("requires the private qualified image and extracted Atlas RTL facts")
    atlas = Path(__file__).resolve().parents[3]
    design = grade.load_design(atlas / "spec")
    write_design(design, tmp_path / "spec")
    (tmp_path / "cca.json").write_bytes((atlas / "cca.json").read_bytes())
    (tmp_path / "facts").symlink_to(Path(os.environ["MERLIN_RTL_FACTS"]).resolve())
    monkeypatch.setattr(grade, "ROOT", tmp_path)
    fixture = Path(os.environ["MERLIN_ATLAS_MXU0_FIXTURE"])
    actual = speed.write_case(tmp_path, (fixture / "program.bin").read_bytes(), design, 0)
    assert actual["cca"] == {"dma_read_bytes": 2048, "dma_write_bytes": 2048, "dma_waits": 4,
                             "programmed_delay_cycles": 268, "vloads": 2, "vstores": 2}
    text = (fixture / "stages/isa.mlir").read_text()
    before = 'dma_wait_any"(%27) {word_channel = 0'
    assert before in text
    wrong = grade.encode_word_stream(design, text.replace(before, before[:-1] + "1"))
    with pytest.raises(ValueError, match="DMA completion"):
        speed.write_case(tmp_path, wrong, design, 0)
    for offset, reason in ((2016, "aperture"), (2049, "aligned beats")):
        moved = text.replace("word_immediate = 2048 ", f"word_immediate = {offset} ")
        with pytest.raises(ValueError, match=reason):
            speed.write_case(tmp_path, grade.encode_word_stream(design, moved), design, 0)
