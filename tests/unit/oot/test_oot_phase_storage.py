"""Whole-phase grading stores each captured byte once and keeps little after grading."""

import shutil
import subprocess

import numpy as np
import pytest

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
    assert ".section .bss\n.balign 64\n.globl merlin_arg1_before" in assembly.read_text()  # no bytes in the ELF
    assert "merlin_arg1:\n.zero 256\n" in assembly.read_text()
    assert "merlin_arg1[i] = (unsigned char)~merlin_arg1_expected[i];" in text
    assert text.index("merlin_prepare();") < text.index("uint64_t start = cycle();")  # filled before the clock
    assert ".data" not in assembly.read_text()


@pytest.mark.parametrize("warmup", [False, True])
def test_word_harness_keeps_captures_timing_and_ragged_output_tails(tmp_path, warmup):
    params = [execution.Param("w", "i8", (9,)), execution.Param("x", "i8", (13,), True),
              execution.Param("y", "i32", (5,), True)]
    inputs = [np.arange(9, dtype=np.int8)]
    goldens = [np.arange(13, dtype=np.int8), np.arange(5, dtype=np.int32)]
    (source, assembly) = phase.harness(tmp_path, params, inputs, goldens, warmup=warmup)
    original, capture, asm = source.read_bytes(), (tmp_path / "capture.bin").read_bytes(), assembly.read_bytes()
    phase.harness(tmp_path, params, inputs, goldens, word_poison=True, warmup=warmup)
    wide = source.read_text()
    assert (tmp_path / "capture.bin").read_bytes() == capture
    assert assembly.read_bytes() == asm
    def timed_call(text):
        return text.split("int main(void) {", 1)[1].split("  long bad = 0;", 1)[0]

    assert timed_call(wide) == timed_call(original.decode())
    for name, size in (("merlin_arg1", 13), ("merlin_arg2", 20)):
        prepare = phase._word_prepare(name, size)
        assert prepare in wide
        assert f"i + sizeof(uint64_t) <= {size}" in prepare
        assert f"i < {size}; ++i" in prepare
        assert "word = ~word" in prepare and "(unsigned char)~expected[i]" in prepare


def test_word_poison_complements_every_byte_without_overwriting_guards(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("a host C compiler is required to execute generated poison code")
    source = tmp_path / "poison.c"
    source.write_text(
        "#include <stddef.h>\n#include <stdint.h>\n"
        "static unsigned char a[24] __attribute__((aligned(64)));\n"
        "static unsigned char a_expected[24] __attribute__((aligned(64)));\n"
        "static unsigned char b[8] __attribute__((aligned(64)));\n"
        "static unsigned char b_expected[8] __attribute__((aligned(64)));\n"
        "int main(void) {\n"
        "  for (size_t i = 0; i < sizeof(a); i++) a_expected[i] = i * 17;\n"
        "  for (size_t i = 0; i < sizeof(b); i++) b_expected[i] = i * 31;\n"
        + phase._word_prepare("a", 19)
        + phase._word_prepare("b", 3)
        + "  for (size_t i = 0; i < sizeof(a); i++) if (a[i] != (i < 19 ? (unsigned char)~a_expected[i] : 0)) return 1;\n"
          "  for (size_t i = 0; i < sizeof(b); i++) if (b[i] != (i < 3 ? (unsigned char)~b_expected[i] : 0)) return 2;\n"
          "  return 0;\n"
          "}\n"
    )
    executable = tmp_path / "poison"
    subprocess.run([cc, "-O2", str(source), "-o", str(executable)], check=True, capture_output=True)
    subprocess.run([executable], check=True)


def test_word_harness_keeps_the_declared_float_policy(tmp_path):
    param = execution.Param("y", "f32", (3,), True)
    [source, _] = phase.harness(tmp_path, [param], [], [np.zeros(3, dtype=np.float32)], word_poison=True)
    assert phase.float_check("merlin_arg0", np.zeros(3, dtype=np.float32), phase.FloatPolicy()) in source.read_text()
    assert "reported_exact_mismatch" not in source.read_text()

    phase.harness(tmp_path, [param], [], [np.zeros(3, dtype=np.float32)], word_poison=True, exact_float=True)
    assert phase._word_check("merlin_arg0", 0, 3, 4) in source.read_text()


@pytest.mark.parametrize(
    ("a_changes", "b_changes", "mismatches", "first"),
    [
        ("", "", 0, ""),
        ("a[5] = 255; a[7] = 255; a[19] = 255;", "b[3] = 255;", 3,
         "output 0 element 1 byte 1 expected=05 observed=ff"),
        ("a[19] = 255;", "", 1, "output 0 element 4 byte 3 expected=13 observed=ff"),
        ("", "b[3] = 255;", 1, "output 1 element 1 byte 1 expected=03 observed=ff"),
    ],
)
def test_word_check_detects_exact_mismatches_and_ignores_guards(tmp_path, a_changes, b_changes, mismatches, first):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("a host C compiler is required to execute generated check code")
    source = tmp_path / "check.c"
    source.write_text(
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
        "static unsigned char a[24] __attribute__((aligned(64)));\n"
        "static unsigned char a_expected[24] __attribute__((aligned(64)));\n"
        "static unsigned char b[8] __attribute__((aligned(64)));\n"
        "static unsigned char b_expected[8] __attribute__((aligned(64)));\n"
        "int main(void) {\n"
        "  long bad = 0;\n"
        "  int reported_exact_mismatch = 0;\n"
        "  for (size_t i = 0; i < sizeof(a); ++i) a[i] = a_expected[i] = i;\n"
        "  for (size_t i = 0; i < sizeof(b); ++i) b[i] = b_expected[i] = i;\n"
        "  a[20] = 255; b[6] = 255;\n"
        f"  {a_changes}\n  {b_changes}\n"
        + phase._word_check("a", 0, 5, 4)
        + phase._word_check("b", 1, 3, 2)
        + f"  return bad != {mismatches};\n"
        "}\n"
    )
    executable = tmp_path / "check"
    subprocess.run([cc, "-O2", str(source), "-o", str(executable)], check=True, capture_output=True)
    result = subprocess.run([executable], check=True, capture_output=True, text=True)
    assert result.stdout == (f"merlin-oot-run first mismatch: {first}\n" if first else "")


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


def test_first_and_warm_capture_have_identical_timed_region(tmp_path):
    params = [execution.Param("x", "i8", (4,)), execution.Param("y", "i8", (4,), True)]
    data = [np.arange(4, dtype=np.int8)]
    timed = []
    for warm in (False, True):
        source, _ = phase.harness(tmp_path, params, data, data, warmup=warm, complete=True)
        before, after = source.read_text().split("uint64_t start = cycle();")
        assert before.count("merlin_warm();") == int(warm)
        assert before.count("merlin_prepare();") == 1 + int(warm)
        body, _ = after.split("uint64_t cycles = cycle()")
        assert body.index("forward(") < body.index("fence rw, rw")
        timed.append(body)
    assert timed[0] == timed[1]
