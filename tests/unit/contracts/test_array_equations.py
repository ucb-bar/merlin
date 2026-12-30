"""Cross-check batch execution against the original word interpreter."""

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.arithmetic import ScalarEvaluator, scalar


@pytest.mark.parametrize("expression", [
    "(((x << (y & 63)) ^ y) >> 3) + (x | y)",
    "((x * x * y) >> 37) - y if x < 0 else (x >= y) << 7",
    "min(x, -y) + max(y, x) if x else (y != 4)",
    "7",
])
def test_i64_wrap_signed_shift_and_result_narrowing(expression):
    record = scalar("mixer", [("x", 32, True), ("y", 32, False)], (11, True), expression)
    evaluate = ScalarEvaluator(record)
    record["expression"] = ["const", -8]
    left = np.array([-(1 << 31), -17, -1, 0, 11, (1 << 31) - 1], dtype=np.int32)
    right = np.array([0, 1, 4, 41, 63, 99, (1 << 32) - 1], dtype=np.uint32)
    expected = [[evaluate(int(x), int(y)) for y in right] for x in left]
    np.testing.assert_array_equal(evaluate.batch(left[:, None], right), expected)
    assert evaluate.batch(left[:0], 1).shape == (0,)
    assert int(evaluate.batch(-1, 63)) == evaluate(-1, 63)


def test_inputs_checked_before_narrowing_even_if_a_port_is_dead():
    f = ScalarEvaluator(scalar("pick", [("v", 7, False), ("bias", 5, True)], (3, False), "bias"))
    assert int(f.batch(127, -1)) == 7
    for arg in (-1, 128, 2**64 - 1, 0., True, np.array([1.5])):
        with pytest.raises(ValueError, match="v: operand"):
            f.batch(arg, 0)
    with pytest.raises(ValueError, match="bias"):
        f.batch(1, np.array([-16, 16]))
    with pytest.raises(ValueError, match="number"):
        f.batch(1)


def test_round_before_flush():
    numerics = load_design("examples/designs/atlas/spec").numerics

    def equation(op):
        rule, = (r for r in numerics["elementwise"].values() if r["operations"] == [op])
        return ScalarEvaluator(numerics["functions"][rule["function"]])

    pack = equation("exponent_scaled_e4m3_rne")
    coded = equation("scaled_e4m3_rne")
    # The carry at 31/2048 reaches the first normal. Gradual underflow starts at 30/2048.
    inputs = np.array([0x3C70, 0x3C77, 0x3C78, 0x3C79, 0x3F88, 0x3F98, 0x43F0])
    outputs = np.array([0, 0, 8, 8, 0x38, 0x3A, 0x7E])
    for exponent in (0, -8, -7, 9):
        for sign in (0, 1):
            words = (sign << 15) | (inputs + 128 * exponent)
            expected = outputs | np.where(outputs, sign << 7, 0)
            np.testing.assert_array_equal(pack.batch(words, exponent), expected)
            np.testing.assert_array_equal(coded.batch(words, exponent + 127), expected)
            assert list(expected) == [pack(int(x), exponent) for x in words]
