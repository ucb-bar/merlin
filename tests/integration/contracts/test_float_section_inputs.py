"""Associate a framework capsule with the caller's logical source operands."""

from pathlib import Path

import pytest
from merlin.testgen.float_quant import capture

from merlin.contracts import load_design


def test_capture_preserves_source_rhs_layout(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    m, n, k = design.software["mappings"][mapping]["tile"]
    a = np.arange(m * k, dtype=np.float32).reshape(m, k) / 128.
    b = np.arange(k * n, dtype=np.float32).reshape(k, n) / 64.
    with pytest.raises(ValueError, match="finite logical"):
        capture(design, mapping, tmp_path / "invalid", logical_inputs=(a[:1], b))
    assert not (tmp_path / "invalid").exists()
    output = tmp_path / "section"
    capture(design, mapping, output, logical_inputs=(a, b))
    with np.load(output / "tensors.npz") as tensors:
        np.testing.assert_array_equal(tensors["lhs"], a, strict=True)
        np.testing.assert_array_equal(tensors["rhs"], b.T, strict=True)


def test_failed_numerical_check_leaves_the_destination_reusable(tmp_path, monkeypatch):
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.testgen.quantization import floating

    def failed_replay(folder):
        assert (folder / "program.pt2").is_file() and (folder / "tensors.npz").is_file()
        raise ValueError("numerical mismatch")

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    destination = tmp_path / "case"
    with monkeypatch.context() as patch:
        patch.setattr(floating, "replay", failed_replay)
        with pytest.raises(ValueError, match="numerical mismatch"):
            capture(design, "mxu0_matmul", destination)
    assert not destination.exists()
    destination.mkdir()
    capture(design, "mxu0_matmul", destination)
    assert (destination / "report.json").is_file()
