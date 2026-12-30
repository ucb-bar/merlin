"""Compare the 16-lane packing protocol with both public encodings and a floating-point oracle."""

import subprocess

import numpy as np

from merlin.common.digest import sha256_bytes
from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from tests.integration.contracts.test_native_resources import DESIGN, verilate


def test_all_pack_words_and_scales(tmp_path):
    nums = DESIGN.numerics

    def equation(op):
        row, = (r for r in nums["elementwise"].values() if r["operations"] == [op])
        return ScalarEvaluator(nums["functions"][row["function"]])

    pack = equation("exponent_scaled_e4m3_rne")
    coded = equation("scaled_e4m3_rne")
    peak = equation("finite_peak_exponent")
    maximum = nums["policy"]["conversion_contract"]["bf16_pack_exact"]["e8m0_max_finite_code"]
    bias = maximum // 2
    shifts = range(-bias, bias + 1)
    module = verilate(tmp_path, "FP8Pack")
    data = subprocess.check_output([module, *map(str, shifts)], timeout=30)
    assert sha256_bytes(data) == "32210aa282087bcd18c8a3e3a20ea1f0b4e2a31ebffbef4a045cbd17699b31cb"
    rtl = np.frombuffer(data, "u1").reshape(len(shifts), 65536)

    bits = np.arange(65536, dtype=np.uint32)
    values = (bits << 16).view("<f4")
    finite = (bits & 32767) < 0x7f80
    nonzero = (bits & 32767) != 0
    peak_expected = np.where(finite & nonzero, np.frexp(np.abs(values))[1] - 9, -(1 << 31))
    np.testing.assert_array_equal(peak.batch(bits), peak_expected)

    magnitude = np.where(finite & ((bits & 32767) >= 128), np.abs(values), 0).astype(np.float64)
    fraction, exponent = np.frexp(magnitude)
    rounded = np.rint(fraction * 16).astype(np.int32)
    leading = exponent - 1 + (rounded == 16)
    sign = ((bits >> 8) & 128).astype(np.int32)
    for shift, actual in zip(shifts, rtl, strict=True):
        biased = leading - shift + 7
        code = np.minimum(126, 8 * biased + (rounded & 7))
        expected = np.where((biased > 0) & (magnitude != 0), code | sign, 0)
        expected[np.isinf(values)] = (126 | sign)[np.isinf(values)]
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(pack.batch(bits, shift), actual)
        np.testing.assert_array_equal(coded.batch(bits, shift + bias), actual)
    for shift, i in ((-bias - 1, 0), (bias + 1, -1)):
        np.testing.assert_array_equal(pack.batch(bits, shift), rtl[i])
    np.testing.assert_array_equal(coded.batch(bits, 255), rtl[-1])


def test_torchao_pack_matches_the_signed_scale_equation():
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    from merlin.compiler.quantization.anchored import _encode

    nums = DESIGN.numerics
    rule, = (r for r in nums["elementwise"].values() if r["operations"] == ["exponent_scaled_e4m3_rne"])
    pack = ScalarEvaluator(nums["functions"][rule["function"]])
    bits = np.arange(65536, dtype="<u2")
    bits = bits[(bits & 0x7f80) != 0x7f80]
    source = torch.from_numpy(bits).view(torch.bfloat16)
    low, high = DESIGN.reduction_policy("mxu1_matmul")["scale"]["exponent"]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for exponent in range(low, high + 1):
            result = _encode(source, exponent, 0).view(torch.uint8).numpy()
            np.testing.assert_array_equal(result, pack.batch(bits, exponent))
    finally:
        torch.set_num_threads(previous)
