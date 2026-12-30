import numpy as np
import pytest

from merlin.testgen.quantization.calibrated_exit import _grid


def test_scalar_command_requires_uniform_positive_steps_and_exact_integer_bias():
    scale = np.full(3, 0.032, np.float32)
    bias = np.array([-39, 0, 101], np.float32)
    step, codes = _grid(scale, bias)
    assert step == float(scale[0])
    np.testing.assert_array_equal(codes, bias.astype(np.int32))
    for scales, biases in ((scale + [0, 1, 0], bias), (scale, bias + np.float32(0.25)),
                           (np.zeros_like(scale), bias), (scale, bias * np.float32(2**24)),
                           (scale, bias[:1])):
        with pytest.raises(ValueError):
            _grid(scales.astype(np.float32), biases)
