"""Match source graphs across PyTorch API forms, independent of any target."""

import pytest

torch = pytest.importorskip("torch")

from merlin.testgen.support.expressions import normalize


def _pattern(graph):
    assert not graph.refusals
    position = {n.id: i for i, n in enumerate(graph.nodes)}
    return [(n.op, tuple(position[x] for x in n.inputs), n.shape, n.dtype, n.attrs) for n in graph.nodes]


def test_linear_and_its_decomposition_preserve_sites_and_operand_order():
    layer = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.ReLU())
    exported = torch.export.export(layer, (torch.randn(2, 5),))
    graph = normalize(exported)
    assert _pattern(graph) == _pattern(normalize(exported.run_decompositions()))
    assert len(graph.inputs) == 3
    transpose, product, bias, relu = graph.nodes[-4:]
    assert transpose.op == "permute" and transpose.attrs == {"axes": (1, 0)}
    assert transpose.shape == (5, 3)
    assert product.op == "matmul" and product.inputs == (graph.inputs[2], transpose.id)
    assert bias.op == "add" and bias.inputs == (product.id, graph.inputs[1])
    assert transpose.site == product.site == bias.site
    assert bias.source == "aten.linear.default"
    assert relu.inputs == (bias.id,) and graph.outputs == (relu.id,)


def test_window_geometry_and_groups_survive_functional_decomposition():
    module = torch.nn.Conv2d(4, 6, (3, 5), stride=(2, 1), padding=(1, 2), dilation=(1, 2), groups=2)
    exported = torch.export.export(module, (torch.randn(1, 4, 11, 13),))
    graph = normalize(exported)
    assert _pattern(graph) == _pattern(normalize(exported.run_decompositions()))
    conv = graph.nodes[-1]
    assert conv.op == "conv2d" and conv.shape == (1, 6, 6, 9)
    assert conv.inputs == (graph.inputs[2], *graph.inputs[:2])
    assert conv.attrs == {"stride": (2, 1), "padding": (1, 2, 1, 2), "dilation": (1, 2), "groups": 2}


def test_asymmetric_same_padding():
    layer = torch.nn.Conv2d(2, 4, (2, 3), padding="same", bias=False)
    graph = normalize(torch.export.export(layer, (torch.randn(1, 2, 5, 6),)))
    assert not graph.refusals and len(graph.nodes[-1].inputs) == 2
    assert graph.nodes[-1].attrs["padding"] == (0, 1, 1, 1)


def test_shared_values_negative_axes_and_explicit_widening():
    class Program(torch.nn.Module):
        def forward(self, x, y):
            z = x.int().mm(y.int())
            squared = z * z
            return squared.sum(-1, keepdim=True), (z + z).transpose(-1, -2), x @ y

    graph = normalize(torch.export.export(Program(), (torch.ones(2, 3, dtype=torch.int8),
                                                      torch.ones(3, 4, dtype=torch.int8))))
    assert not graph.refusals
    left, right, product, squared, total, added, transpose, native = graph.nodes[2:]
    assert left.op == right.op == "cast" and product.dtype == "int32"
    assert product.op == native.op == "matmul" and native.dtype == "int8"
    assert squared.op == "mul" and added.op == "add"
    assert squared.inputs == added.inputs == (product.id, product.id)
    assert total.attrs == {"axes": (1,), "keepdim": True} and total.dtype == "int64"
    assert transpose.attrs == {"axes": (1, 0)}
    assert graph.outputs == (total.id, transpose.id, native.id)


def test_unsupported_semantics_block_only_dependent_outputs():
    class Program(torch.nn.Module):
        def forward(self, x, y):
            return torch.relu(torch.add(x, y, alpha=2)), torch.sin(x), x.mean(), x.amax(dim=0)

    graph = normalize(torch.export.export(Program(), (torch.ones(2, 3), torch.zeros(2, 3))))
    assert [n.op for n in graph.nodes] == ["input", "input", "mean", "amax"]
    assert graph.nodes[-2].attrs == {"axes": (0, 1), "keepdim": False}
    assert graph.outputs == tuple(n.id for n in graph.nodes[-2:])
    assert [r.op for r in graph.refusals] == ["aten.add.Tensor", "aten.relu.default", "aten.sin.default"]
    assert "scaled" in graph.refusals[0].reason and "unavailable inputs" in graph.refusals[1].reason


def test_transposed_convolution_and_symbolic_shapes_are_not_forward_windows():
    args = (torch.ones(2, 4, 7, 7),)
    layer = torch.nn.ConvTranspose2d(4, 3, 3)
    graph = normalize(torch.export.export(layer, args))
    assert graph.refusals and not graph.outputs
    dynamic = torch.export.export(torch.nn.ReLU(), args, dynamic_shapes=({0: torch.export.Dim("n")},))
    result = normalize(dynamic)
    assert not result.outputs and "static" in result.refusals[0].reason


def test_aliasing_mutation_refuses_whole_graph():
    class Update(torch.nn.Module):
        def forward(self, x):
            x.add_(2)
            return x, x.relu()

    graph = normalize(torch.export.export(Update(), (torch.ones(3),)))
    assert not graph.nodes and not graph.outputs
    assert graph.refusals[0].reason == "mutable ATen graph"
