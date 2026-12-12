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


def test_frozen_boundary_rejects_a_final_only_accumulation_golden(tmp_path):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from merlin.testgen.quantization.floating import _quantized_bytes, read_tile_inputs
    from merlin.testgen.quantization.rounding import rounding_inputs

    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    recipe = floating_recipe(design, "mxu0_matmul")
    a, b = rounding_inputs(recipe)
    wrong = (a @ b).astype(ml_dtypes.bfloat16).view(np.uint16)
    path = tmp_path / "rounding.npz"
    np.savez(
        path,
        lhs=a,
        rhs=b.T,
        lhs_fp8=_quantized_bytes(a, recipe),
        rhs_fp8=_quantized_bytes(b.T, recipe),
        result_bf16=wrong,
    )
    with pytest.raises(ValueError, match="independent ordered product"):
        read_tile_inputs(path, recipe)


def test_generated_continuation_uses_prior_bf16_state(tmp_path):
    pytest.importorskip("ml_dtypes")
    from merlin.contracts.dialects.tile_runner import load_tile_dialect
    from merlin.contracts.dialects.virtual import virtual_files
    from merlin.testgen.matmul.floating import _wide_operands
    from merlin.verification.ordered_fp8 import ordered_bf16_words

    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    path = tmp_path / "tile.py"
    path.write_text(virtual_files(design)["dialect/tile/tile.py"])
    tile, _ = load_tile_dialect(path)
    m, n, k = design.software["mappings"]["mxu0_matmul"]["tile"]
    a, w = _wide_operands(m, n, 2 * k, 19, (1, 14))
    previous = tile.tile_product(a[:, :k].tobytes(), w[:, :k].tobytes(), m, n, k, True)
    result = tile.tile_product(
        a[:, k:].tobytes(), w[:, k:].tobytes(), m, n, k, True, previous
    )
    assert result == ordered_bf16_words(a, w).astype("<u2").tobytes()
    assert tile.Tile_mxu0_matmul_acc.name == "atlas_tile.mxu0_matmul_acc"
    assert not hasattr(tile, "Tile_mxu1_matmul_acc")
