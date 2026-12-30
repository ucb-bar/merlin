import numpy as np
import pytest

from tests.assertions import raises

from merlin.contracts.dialects.virtual import VirtualTileSignature
from merlin.testgen.workload.contraction_tiles import CapturedContraction, shared_rhs_inputs


def test_select_shared_weight_panels_with_explicit_offsets():
    lhs = np.arange(6 * 8, dtype=np.float32).reshape(6, 8)
    rhs = np.arange(8 * 7, dtype=np.float32).reshape(8, 7)
    captured = CapturedContraction(lhs, rhs, {"program": "forward"})
    signature = VirtualTileSignature((2, 3, 4), False, "f32", "f32")
    first, second = captured.panels(signature, rows=(1, 4), column=2, reduction=3)

    assert first.intervals == [[1, 3], [2, 5], [3, 7]]
    assert second.intervals == [[4, 6], [2, 5], [3, 7]]
    np.testing.assert_array_equal(first.lhs, lhs[1:3, 3:7])
    np.testing.assert_array_equal(second.lhs, lhs[4:6, 3:7])
    np.testing.assert_array_equal(first.rhs, rhs[3:7, 2:5])
    assert first.rhs is second.rhs
    assert first.compare_float(lhs[1:3, 3:7] @ rhs[3:7, 2:5])["exact"]


def test_select_logical_reduction_and_refuse_out_of_bounds_tiles():
    captured = CapturedContraction(np.zeros((2, 5)), np.zeros((5, 3)), {})
    signature = VirtualTileSignature((2, 3, 8), False, "f32", "f32")
    panel, = captured.panels(signature, full_depth=True)
    assert panel.reduction == (0, 5)
    with raises(ValueError, contains="lacks a complete"):
        captured.panels(signature)
    with raises(ValueError, contains="starts at K=0"):
        captured.panels(signature, reduction=1, full_depth=True)


def test_shared_weight_uses_physical_bytes():
    torch = pytest.importorskip("torch")
    first, second = torch.zeros(1), torch.ones(1)
    weight = torch.tensor([0.0])
    inputs = shared_rhs_inputs(((first, weight), (second, weight.clone())))
    assert all(actual is expected for actual, expected in zip(inputs, (first, second, weight), strict=True))
    with raises(ValueError, contains="changed the shared weight"):
        shared_rhs_inputs(((first, weight), (second, torch.tensor([-0.0]))))
