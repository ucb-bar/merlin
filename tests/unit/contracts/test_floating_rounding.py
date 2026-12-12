from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import floating_recipe


def test_rounding_witness_tracks_selected_tile_and_requires_three_terms():
    pytest.importorskip("ml_dtypes")
    from merlin.testgen.quantization.rounding import rounding_inputs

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

    mapping["tile"] = [3, 5, 2]
    recipe = floating_recipe(replace(design, software=sw), "mxu0_matmul")
    assert rounding_inputs(recipe) is None
