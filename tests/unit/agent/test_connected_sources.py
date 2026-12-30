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


@pytest.mark.parametrize("length", [8, 64, 128])
def test_dense_attention_keeps_queries_values_and_exact_weighted_sum(length):
    torch = pytest.importorskip("torch")

    from merlin.testgen.workload.study_connected import dense_softmax_witness
    from merlin.testgen.workload.study_timing import _timing_inputs

    bounds = (-128, 127)
    assert dense_softmax_witness(length, bounds)
    assert not dense_softmax_witness(length - 1, bounds)
    assert not dense_softmax_witness(1 << 18, bounds)
    # Two independent keys, two values and two queries per key.
    shapes = [(length, 16)] * 2 + [(length, 7)] * 2 + [(5, 16)] * 4
    original = _timing_inputs("pair", shapes, bounds)
    dense = _timing_inputs("pair", shapes, bounds, repeated_rows=range(2))
    assert all(torch.equal(x, y) for x, y in zip(original[2:], dense[2:], strict=True))
    assert not torch.equal(dense[0], dense[1])
    for index, query in enumerate(dense[4:]):
        head = index // 2
        key, value = dense[head], dense[head + 2]
        assert torch.equal(key[0], original[head][0])
        score = torch.ops.aten._int_mm.default(query, key.T).float() * 0.25
        prob = torch.softmax(score, -1)
        assert (prob == 1 / length).all()
        mean = value.long().sum(0).float() / length
        assert torch.equal(prob @ value.float(), mean.expand(len(query), -1))
