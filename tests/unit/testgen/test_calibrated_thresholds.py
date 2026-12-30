import numpy as np
import pytest

from merlin.testgen.quantization.thresholds import check_thresholds


def test_all_codes_and_actual_framework_counterexample():
    torch = pytest.importorskip("torch")
    weight = np.array([[1]], dtype=np.int8)
    step, output = 1.1388472557882778e-05, 0.016609614714980125
    # A zero activation selects the bias itself, making this disagreement attainable.
    bias = np.array([149492], dtype=np.int32)
    ratio = float(np.float32(step / output))
    result = check_thresholds(weight, bias, step, output, ratio)
    assert result["first_difference"] == {"post_relu_code": 149492, "torch_qint8": 102, "device_qint8": 103,
                                          "columns_containing_code": [0]}
    code = torch.tensor([[0]], dtype=torch.int32) @ torch.from_numpy(weight.astype(np.int32)) + torch.from_numpy(bias)
    real = code.relu().float() * step
    assert torch.quantize_per_tensor(real, output, 0, torch.qint8).int_repr().item() == 102
    assert (code.relu().float() * ratio).round().item() == 103
    exact = check_thresholds(weight, np.array([0], dtype=np.int32), 1., 1., 1.)
    assert exact["first_difference"] is None and exact["first_code_by_output"]["torch"] == list(range(1,128))
