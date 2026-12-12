import json
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.testgen import generate_matmul
from merlin.testgen.quantization.section import _isolated_k_extents, read_section_inputs


def test_reduction_tail_needs_an_aligned_parent_and_a_declared_padding_policy():
    tile = (2, 3, 4)
    padding = {"instruction_k": 4, "tail": "positive_zero"}
    assert _isolated_k_extents(padding, tile, (4, 6, 8)) == (
        ("aligned", 4),
        ("k_tail", 7),
    )
    assert not _isolated_k_extents(padding, tile, (4, 6, 7))
    assert not _isolated_k_extents({}, tile, (4, 6, 8))


def test_generated_matrix_and_npz_supply_the_same_logical_operands(tmp_path):
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    )
    record = generate_matmul(design, "partial_tiles")
    lhs, rhs = (
        np.asarray(record["inputs"][name], dtype=np.float32) for name in ("lhs", "rhs")
    )
    np.savez(tmp_path / "source.npz", lhs=lhs, rhs=rhs)
    source = tmp_path / "test.json"
    # Each target supplies its own golden when exercising this input on another mapping.
    del record["expected"]
    source.write_text(json.dumps(record))
    for got, want in zip(
        read_section_inputs(source, design),
        read_section_inputs(tmp_path / "source.npz", design),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want, strict=True)

    record["design_sha256"] = "0" * 64
    source.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selected design"):
        read_section_inputs(source, design)
