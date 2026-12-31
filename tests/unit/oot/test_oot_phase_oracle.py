"""Whole-phase grading compares float outputs under merlin.verification's float policy, in the harness's C.

The C from :func:`merlin.runtime.output_checks.float_check` is compiled for the host here (skipped without a C
compiler) and must agree with :func:`merlin.verification.numerical.compare` on every case.
"""

import shutil
import subprocess

import numpy as np
import pytest

from merlin.runtime.output_checks import float_check
from merlin.verification.numerical import REWRITTEN, FloatPolicy, compare
from merlin.verification.reference import storage_dtype

CC = shutil.which("cc") or shutil.which("gcc")
pytestmark = pytest.mark.skipif(CC is None, reason="no host C compiler")


def _c_bytes(name: str, value: np.ndarray) -> str:
    data = ", ".join(str(b) for b in value.tobytes())
    return f"static unsigned char {name}[{max(value.nbytes, 1)}] __attribute__((aligned(64))) = {{{data}}};\n"


def _harness_says(actual: np.ndarray, expected: np.ndarray, tmp_path, policy=FloatPolicy()) -> bool:
    source = ("#include <stddef.h>\n#include <stdio.h>\n" + _c_bytes("out", actual) + _c_bytes("out_expected", expected)
              + "int main(void) {\n  long bad = 0;\n" + float_check("out", expected, policy)
              + '  printf("%ld\\n", bad);\n  return 0;\n}\n')  # fmt: skip
    (tmp_path / "check.c").write_text(source)
    subprocess.run([CC, "-O2", "-std=gnu99", str(tmp_path / "check.c"), "-o", str(tmp_path / "check")], check=True)
    return subprocess.run([str(tmp_path / "check")], capture_output=True, text=True, check=True).stdout.strip() == "0"


CASES = {
    "exact": lambda e: e.copy(),
    "one ulp": lambda e: np.nextafter(e, np.inf).astype(e.dtype),
    "summation order": lambda e: (e + e.dtype.type(1e-6) * e).astype(e.dtype),
    "wrong": lambda e: (e * e.dtype.type(1.5)).astype(e.dtype),
    "one element off": lambda e: np.where(np.arange(e.size).reshape(e.shape) == 3, e.dtype.type(40), e).astype(e.dtype),
    "sign flipped": lambda e: -e,
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", CASES)
def test_the_harness_agrees_with_the_verification_policy(case, dtype, tmp_path):
    expected = np.random.default_rng(3).normal(size=(4, 8)).astype(dtype)
    actual = CASES[case](expected)
    assert _harness_says(actual, expected, tmp_path) == compare(actual, expected, FloatPolicy())["ok"]


@pytest.mark.parametrize("element", ["bf16", "f8E4M3FN"])
def test_a_short_float_is_compared_by_its_number(element, tmp_path):
    """The sign of a number near zero changes its word a lot and the tensor hardly at all."""
    expected = np.array([2.0**-6, 1, 2, 3], storage_dtype(element))
    for factors, ok in (([-1, 1, 1, 1], True), ([1, 1, 1, -1], False)):
        assert _harness_says(expected * np.array(factors, expected.dtype), expected, tmp_path, REWRITTEN) is ok


def test_non_finite_values_must_match_in_place(tmp_path):
    expected = np.array([1.0, np.nan, np.inf, -2.0], np.float32)
    assert _harness_says(expected.copy(), expected, tmp_path)
    assert not _harness_says(np.array([1.0, 0.0, np.inf, -2.0], np.float32), expected, tmp_path)
    assert not _harness_says(np.array([1.0, np.nan, -np.inf, -2.0], np.float32), expected, tmp_path)


def test_two_ulp_on_a_small_output_passes_as_the_reference_backend_needs(tmp_path):
    """Outputs of a reference backend can be bit-identical to Merlin's reference and still 1-2 ulp from the capture."""
    golden = np.array([0xBD876410, 0x3D1261E5], np.uint32).view(np.float32)
    produced = np.array([0xBD87640F, 0x3D1261E7], np.uint32).view(np.float32)
    assert _harness_says(produced, golden, tmp_path)
