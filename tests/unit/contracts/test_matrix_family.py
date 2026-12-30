"""Logical product modes stay distinct from physical engine replication."""

from pathlib import Path

import pytest

from merlin.contracts.hardware.families import Matrix, describe, read_family
from merlin.contracts.io import load_design, write_design
from merlin.contracts.iteration import Contraction
from merlin.testgen.qualification.resources import describe as resources, product_shapes


def test_rectangular_products_use_the_reduction_axis() -> None:
    axes = Contraction.matmul("row", "col", "depth").record()
    expected = {"lhs": [2, 5], "rhs": [5, 3], "out": [2, 3]}
    assert product_shapes({"tile": [2, 3, 5], "indexing": axes}) == expected
    assert product_shapes({"tile": [2, 3, 5]}) == expected
    with pytest.raises(ValueError, match="mapping"):
        product_shapes({"tile": [2, 3, 5], "indexing": dict(axes, rhs=["col", "depth"])})
    with pytest.raises(ValueError, match="positive"):
        product_shapes({"tile": [2, 3, 0]})


def test_matrix_family_does_not_infer_a_physical_width() -> None:
    family = Matrix("outer_product", stationary="out")
    assert read_family(describe(family)) == family
    for extra in ({"organization": "unknown"}, {"stationary": "unknown"}, {"simd_lanes": 8}):
        with pytest.raises(ValueError):
            read_family({"family": "matrix", **extra})


def test_modes_and_parallel_engines(tmp_path: Path) -> None:
    mx = load_design("examples/designs/mx_gemmini/spec")
    arrays = resources(mx)["matrix_engines"]
    assert list(arrays) == ["array"]
    assert len(arrays["array"]["logical_shapes"]) == 3
    assert arrays["array"]["logical_shapes"].keys() == mx.software["mappings"].keys()
    assert arrays["array"]["declaration"] == {"family": "matrix"}
    single = resources(load_design("examples/designs/gemmini/spec"))
    assert single["matrix_engines"]["array"]["declaration"] == describe(Matrix("systolic", "rhs"))
    design = load_design(write_design(load_design("examples/designs/atlas/spec"), tmp_path / "snapshot"))
    report = resources(design)
    assert set(report["matrix_engines"]) == {"systolic", "tree"}
    assert set(report["lane_probes"]) == {"vpu"}
    design.software["dataflow"]["families"]["vpu"] = describe(Matrix())
    with pytest.raises(ValueError, match="product mappings"):
        design.validate()
