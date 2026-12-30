import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[3] / "src/merlin/runtime/bf16.c"


@pytest.fixture(scope="module")
def convert(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    work = tmp_path_factory.mktemp("bf16")
    wrapper = work / "wrapper.c"
    wrapper.write_text(f"""#include "{SOURCE}"
#define EACH(NAME, TYPE, FUNCTION) \\
void NAME(const TYPE *in, uint32_t *out, long count) {{ \\
    for (long i = 0; i < count; ++i) {{ \\
        float value = FUNCTION(in[i]); \\
        memcpy(out + i, &value, sizeof(value)); \\
    }} \\
}}
EACH(from_float, float, __truncsfbf2)
EACH(from_double, double, __truncdfbf2)
""")
    subprocess.run([compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", wrapper,
                    "-o", work / "bf16.so"], check=True, capture_output=True)
    library = ctypes.CDLL(str(work / "bf16.so"))

    def run(values):
        out = np.empty(values.size, np.uint32)
        function = library.from_float if values.dtype == np.float32 else library.from_double
        function(values.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(values.size))
        assert np.all(out >> 16 == 0xFFFF)  # NaN-boxed
        return (out & 0xFFFF).astype(np.uint16)

    return run


def test_each_bf16_neighbourhood_rounds_half_to_even(convert):
    low = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], np.uint32)
    bits = (np.arange(1 << 16, dtype=np.uint32)[:, None] << 16 | low).reshape(-1)
    values = bits.view(np.float32)
    above, tie = (bits & 0xFFFF) > 0x8000, (bits & 0xFFFF) == 0x8000
    expected = (bits >> 16) + (above | tie & (bits >> 16 & 1 == 1))
    nan = np.isnan(values)
    np.testing.assert_array_equal(convert(values)[~nan], expected[~nan])
    np.testing.assert_array_equal(convert(values)[nan] & 0x7FFF, 0x7FC0)
    # The same values in f64, moved off a tie by less than one f32 step.
    wide = values[~nan].astype(np.float64)
    np.testing.assert_array_equal(convert(wide), expected[~nan])
    odd = tie[~nan] & np.isfinite(wide)
    np.testing.assert_array_equal(convert(np.nextafter(wide[odd], np.copysign(np.inf, wide[odd]))),
                                  (bits[~nan][odd] >> 16) + 1)
    np.testing.assert_array_equal(convert(np.nextafter(wide[odd], 0)), bits[~nan][odd] >> 16)


def test_f64_overflow_and_underflow(convert):
    values = np.array([1e300, -1e300, 1e-300, -1e-300, np.inf, np.nan])
    assert convert(values).tolist() == [0x7F80, 0xFF80, 0, 0x8000, 0x7F80, 0x7FC0]
