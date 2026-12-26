"""The input graph has to justify the mixed attention probe."""

import pytest

from merlin.testgen.workload.study_connected import attention_geometry


def test_attention_geometry():
    torch = pytest.importorskip("torch")

    class Attention(torch.nn.Module):
        def __init__(self, axis):
            super().__init__()
            self.axis = axis

        def forward(self, q, k, v):
            scores = torch.ops.aten._int_mm.default(q, k.transpose(-1, -2)).float()
            return torch.softmax(scores * 0.25, self.axis) @ v.float()

    inputs = tuple(
        torch.ones(shape, dtype=torch.int8) for shape in ((7, 16), (9, 16), (9, 5))
    )
    assert attention_geometry(torch.export.export(Attention(-1), inputs)) == (
        (7, 16, 9, 5),
        0.25,
    )
    assert attention_geometry(torch.export.export(Attention(0), inputs)) is None
