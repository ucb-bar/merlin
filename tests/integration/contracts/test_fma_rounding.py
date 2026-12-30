"""Compare dynamic single-precision arithmetic with the host math library."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.indexed import Axis, Equation, Tensor, fma
from merlin.contracts.isa.encoding import encode
from merlin.testgen.qualification.indexed import evaluate
from merlin.verification.lane_registers import LaneRegisters

# ISO C has no ties-to-max-magnitude mode. The directed tie tests cover that case.
ORACLE = r"""
#include <fenv.h>
#include <math.h>
#include <stddef.h>
#pragma STDC FENV_ACCESS ON

int reference(unsigned mode, size_t n, const float *a, const float *b,
              const float *c, float *dst) {
    int modes[] = {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD};
    fenv_t saved;
    if (mode >= 4 || fegetenv(&saved)) return -1;
    int status = fesetround(modes[mode]);
    if (!status)
        for (size_t i = 0; i < n; ++i)
            dst[i] = fmaf(a[i], b[i], c[i]);
    return fesetenv(&saved) || status;
}
"""


def test_host_fmaf_across_rounding_modes(tmp_path):
    compiler = shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("requires a host C compiler")
    source = tmp_path / "oracle.c"
    source.write_text(ORACLE)
    library = tmp_path / "oracle.so"
    subprocess.run([compiler, "-std=c11", "-fno-builtin-fmaf", "-frounding-math", "-shared", "-fPIC",
                    source, "-lm", "-o", library], check=True)
    oracle = ctypes.CDLL(str(library)).reference
    arrays = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    oracle.argtypes = [ctypes.c_uint, ctypes.c_size_t, arrays, arrays, arrays, arrays]
    count = 4096
    lane = Axis("lane", count)
    a, b, c, out = (Tensor(name, (count,), "float32") for name in ("a", "b", "c", "out"))
    eq = Equation(out[lane], fma(a[lane], b[lane], c[lane]), "fp32_frm")
    rng = np.random.default_rng(20261228)
    cases = rng.integers(0, 2**32, size=(3, count), dtype=np.uint32).view(np.float32)
    cases[~np.isfinite(cases)] = np.float32(1)
    expected = np.empty(count, np.float32)
    cpu = LaneRegisters(load_design("examples/designs/muon/spec"))
    word = encode(cpu.modes, "FMADD_S_DYN", {"rs1": 1, "rs2": 2, "rs3": 3, "rd": 3})
    width = cpu.warp.width
    for mode in range(4):
        assert oracle(mode, count, *cases, expected) == 0
        with np.errstate(all="ignore"):
            actual = evaluate(eq, tuple(cases), rounding=mode)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        # Decode each instruction and overwrite the addend in place.
        for i in range(0, count, width):
            for j, array in enumerate(cases, start=1):
                cpu.registers["scalar_register", j] = tuple(map(int, array[i:i + width].view(np.uint32)))
            update = cpu.step(word, (1 << width) - 1, rounding=mode)
            assert update.values == tuple(expected[i:i + width].view(np.uint32))
