"""Whole-phase grading stores each captured byte once and keeps little after grading."""

from types import SimpleNamespace

import numpy as np

from merlin.common import cache
from merlin.oot.grading import phase
from merlin.oot.grading import run as execution


def _harness(tmp_path):
    params = [execution.Param("w", "i8", (1024,)), execution.Param("y", "i32", (64,), True)]
    weights, result = np.arange(1024, dtype=np.int8), np.arange(64, dtype=np.int32)
    return phase.harness(tmp_path, params, [weights], [result]), weights, result


def test_capture_holds_inputs_and_goldens_once_and_outputs_start_inverted_at_run_time(tmp_path):
    (source, assembly), weights, result = _harness(tmp_path)
    assert (tmp_path / "capture.bin").stat().st_size == weights.nbytes + result.nbytes  # no inverted copy
    text = source.read_text()
    assert "static unsigned char merlin_arg1[256]" in text  # an output has no bytes in the ELF
    assert "merlin_arg1[i] = (unsigned char)~merlin_arg1_expected[i]" in text
    assert text.index("merlin_prepare();") < text.index("uint64_t start = cycle();")  # filled before the clock
    assert ".data" not in assembly.read_text()


def test_tidy_drops_the_capture_and_a_passing_phases_elf(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv(execution.KEEP_ENV, raising=False)
    passing, failing, kept = tmp_path / "p", tmp_path / "f", tmp_path / "k"
    for d in (passing, failing, kept):
        d.mkdir()
        _harness(d)
        (d / "forward.elf").write_bytes(b"\x7fELF" + bytes(2 << 20))
        (d / "compile.json").write_text("{}")
    assert phase.tidy(passing, True) is True
    assert sorted(p.name for p in passing.iterdir()) == ["compile.json"]
    assert phase.tidy(failing, False) is False
    assert not (failing / "capture.bin").exists() and (failing / "harness.c").exists()
    elf = failing / "forward.elf"
    assert elf.stat().st_nlink == 2 and cache.object_path(cache.sha256(elf)).exists()  # shared with the cache
    assert phase.tidy(kept, True, keep=True) is False and (kept / "capture.bin").exists()
    monkeypatch.setenv("MERLIN_FINAL", "1")
    assert phase.tidy(kept, True) is False and (kept / "forward.elf").exists()


def test_a_round_that_is_graded_again_gets_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("MERLIN_LOOP_ROUND", "0")
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    (tmp_path / "bundle.json").write_text("{}")
    monkeypatch.setattr(phase, "load_bundle", lambda path: SimpleNamespace(path=tmp_path))
    first = phase._default_out(tmp_path, "spike", None)
    (first / "phase-0").mkdir(parents=True)
    assert phase._default_out(tmp_path, "spike", None).name == f"{first.name}-again1"
    assert phase._default_out(tmp_path, "spike", None, paired=True) == first
