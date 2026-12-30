"""The input graph has to justify the mixed attention probe."""

import pytest

from merlin.testgen.workload.study_connected import attention_geometry


@pytest.mark.parametrize("grouped", [False, True])
def test_published_module_preserves_attention_and_key_sharing(tmp_path, grouped):
    torch = pytest.importorskip("torch")
    from merlin.testgen.workload.aten_source import load_declaration, write_module
    from merlin.testgen.workload.fixtures import GroupedSignedAttention, SignedAttention

    groups, fanout = (2, 2) if grouped else (1, 1)
    layer = GroupedSignedAttention if grouped else SignedAttention
    config = {"scale": 0.25}
    if grouped:
        config.update(groups=groups, fanout=fanout)
    path = tmp_path / "program.py"
    write_module(layer(**config), path, config)
    public = load_declaration(path)
    assert isinstance(public.softmax, torch.nn.Softmax)

    rng = torch.Generator().manual_seed(23)

    def tensors(count, rows, cols):
        return [torch.randint(-3, 4, (rows, cols), generator=rng, dtype=torch.int8)
                for _ in range(count)]

    keys, values = tensors(groups, 16, 16), tensors(groups, 16, 8)
    queries = tensors(groups * fanout, 2, 16)
    actual = public(*keys, *values, *queries) if grouped else (public(*queries, *keys, *values),)
    for i, (query, output) in enumerate(zip(queries, actual, strict=True)):
        head = i // fanout
        scores = (query.int() @ keys[head].int().T).float() * 0.25
        assert torch.equal(output, torch.softmax(scores, dim=-1) @ values[head].float())


def test_parameter_free_publication_rejects_missing_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from merlin.testgen.workload.aten_source import write_module

    with pytest.raises(ValueError, match="explicit parameter ABI"):
        write_module(torch.nn.Linear(8, 8), tmp_path / "program.py", {})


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


def test_residual_join_requires_a_real_skip_and_relu():
    torch = pytest.importorskip("torch")
    from merlin.testgen.workload.study_residual import residual_sites

    class Block(torch.nn.Module):
        def forward(self, x, weight, skip, activate):
            branch = torch.ops.aten._int_mm.default(x, weight).float() * 0.25
            value = branch + skip
            return torch.relu(value) if activate else value

    x, weight = (torch.ones(s, dtype=torch.int8) for s in ((17, 4), (4, 7)))

    def sites(shape, activate=True):
        inputs = x, weight, torch.ones(shape), activate
        return list(residual_sites(torch.export.export(Block(), inputs)))

    assert sites((17, 7)) == [(17, 4, 7)]
    assert sites((1, 7)) == []
    assert sites((17, 7), False) == []


def test_readout_witnesses_avoid_the_scored_application_and_tile():
    from merlin.testgen.workload.study_timing import _readout_witnesses

    tile = (8, 12, 5)
    anchors = {tile, (16, 12, 5), (7, 12, 5)}
    public = list(_readout_witnesses(tile, anchors))
    assert public == [(24, 12, 5), (15, 12, 5)]
