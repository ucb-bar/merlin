from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import floating_recipe


def test_rounding_witness_tracks_selected_tile_and_requires_three_terms():
    pytest.importorskip("ml_dtypes")
    from merlin.testgen.quantization.floating import _quantized_bytes
    from merlin.testgen.quantization.rounding import rounding_inputs
    from merlin.verification.ordered_fp8 import ordered_bf16_words

    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    sw = deepcopy(design.software)
    mapping = sw["mappings"]["mxu0_matmul"]
    mapping["tile"] = [3, 5, 4]
    recipe = floating_recipe(replace(design, software=sw), "mxu0_matmul")
    a, b = rounding_inputs(recipe)
    assert a.shape == (3, 4) and b.shape == (4, 5)
    np.testing.assert_array_equal(
        a[0, :, None] * b[:, :2], [[256, 256], [1, -256], [-256, 1], [0, 0]]
    )
    assert (a @ b)[0, :2].tolist() == [1, 1]
    words = ordered_bf16_words(
        _quantized_bytes(a, recipe), _quantized_bytes(b.T, recipe)
    )
    # An odd tie rounds up to 1+2/128; the positive and negative even ties stay at ±1.
    assert words[1, 2:5].tolist() == [0x3F82, 0x3F80, 0xBF80]

    mapping["tile"] = [3, 5, 2]
    recipe = floating_recipe(replace(design, software=sw), "mxu0_matmul")
    assert rounding_inputs(recipe) is None
