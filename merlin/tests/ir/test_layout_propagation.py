"""Pure permutations compose, cancel, sink and are absorbed without moving data."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.semantic_compiler.layout_propagation import (
    permutation_map,
    propagate_layouts,
    verify_layout_propagation,
)
from merlin.semantic_compiler.model import IndexMap, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.semantic_compiler.reference import TensorValue, evaluate_graph

F32 = "raw-bit-pattern"


def _perm(node_id, operand, shape, columns, dtype="f32", policy=F32):
    """out[o] = operand[i] with input dim i read from output dim columns[i]."""
    rank = len(shape)
    read = IndexMap(rank, tuple(tuple(int(j == c) for j in range(rank)) for c in columns), (0,) * rank)
    out_shape = [0] * rank
    for i, c in enumerate(columns):
        out_shape[c] = shape[i]
    return SemanticNode(
        node_id,
        "transpose",
        (operand,),
        TensorType(tuple(out_shape), dtype, policy),
        index_maps=(read, pointwise_identity_maps(rank, 1)[-1]),
    )


def _convert(node_id, operand, shape):
    return SemanticNode(
        node_id,
        "f32_to_bf16",
        (operand,),
        TensorType(shape, "bf16", F32),
        (("numeric_semantics", "f32-to-bf16-rne-v1"),),
        index_maps=pointwise_identity_maps(len(shape), 1),
    )


class Rules:
    """Test target: 'quant' is per-tensor unless attrs say per_axis; 'scale' is invariant; 'mm' absorbs."""

    identity = "test-rules-v1"

    def equivariant(self, node):
        return node.op == "quant" and dict(node.attrs).get("reduce") == "tensor"

    def invariant(self, node):
        return node.op == "scale"

    def absorb(self, node, index, read, operand):
        if node.op != "mm" or index != 1:
            return None
        columns = tuple(row.index(1) for row in read.coefficients)
        inputs = list(node.inputs)
        inputs[index] = operand.id
        return replace(node, inputs=tuple(inputs), attrs=(("rhs_permutation", ",".join(map(str, columns))),))


def _request(nodes, outputs, inputs):
    return KernelRequest(
        tuple(nodes),
        tuple(outputs),
        ("external",) * len(outputs),
        tuple((key, "external") for key in inputs),
        "synthetic",
        lowering_policy="diagnostic",
    )


def _value(node, data):
    return TensorValue(node.type, tuple(int(x) for x in np.asarray(data, dtype="<f4").view("<u4").ravel()))


def test_inverse_pair_cancels_and_non_identity_chain_composes_bit_exactly():
    x = SemanticNode("x", "input", (), TensorType((1, 3, 5, 4), "f32", F32), effect="input")
    a = _perm("a", "x", (1, 3, 5, 4), (0, 1, 3, 2))
    b = _perm("b", "a", (1, 3, 4, 5), (0, 1, 3, 2))
    c = _perm("c", "b", (1, 3, 5, 4), (0, 2, 1, 3))
    y = SemanticNode(
        "y",
        "f32_add",
        ("b", "c"),
        TensorType((1, 3, 5, 4), "f32", F32),
        (("numeric_semantics", "ieee754-f32-add-rne-v1"),),
        index_maps=(),
    )
    source = _request((x, a, b, c), ("b", "c"), ("x",))
    source = replace(source, outputs=("c",), output_storages=("external",))
    rewritten, receipt = propagate_layouts(source)
    assert [node.id for node in rewritten.nodes] == ["x", "c"]
    assert rewritten.node("c").inputs == ("x",) and permutation_map(rewritten.node("c"), x) is not None
    data = np.random.default_rng(3).standard_normal((1, 3, 5, 4)).astype("<f4")
    before = evaluate_graph(source, {"x": _value(x, data)})
    after = evaluate_graph(rewritten, {"x": _value(x, data)})
    assert before == after
    assert verify_layout_propagation(rewritten, receipt).digest() == source.digest()
    with pytest.raises(ValueError):
        verify_layout_propagation(rewritten, dict(receipt, steps=receipt["steps"] + 1))
    del y


def _attention(per_axis=False, extra_consumer=False):
    """v [1,2,7,4] -> transpose -> f32_to_bf16 -> {quant codes, scale} -> mm rhs (NT order)."""
    v = SemanticNode("v", "input", (), TensorType((1, 2, 7, 4), "f32", F32), effect="input")
    p = SemanticNode("p", "input", (), TensorType((1, 2, 3, 7), "i8", "raw-bit-pattern"), effect="input")
    t = _perm("t", "v", (1, 2, 7, 4), (0, 1, 3, 2))
    conv = _convert("conv", "t", (1, 2, 4, 7))
    codes = SemanticNode(
        "codes",
        "quant",
        ("conv",),
        TensorType((1, 2, 4, 7), "i8", "raw-bit-pattern"),
        (("reduce", "axis" if per_axis else "tensor"),),
    )
    scale = SemanticNode("scale", "scale", ("conv",), TensorType((), "i32", "signed-i32"))
    mm = SemanticNode("mm", "mm", ("p", "codes", "scale"), TensorType((1, 2, 3, 4), "f32", F32))
    nodes, outputs = [v, p, t, conv, codes, scale, mm], ["mm"]
    if extra_consumer:
        nodes.append(SemanticNode("other", "copy", ("t",), t.type, index_maps=()))
        outputs.append("other")
    return _request(nodes, outputs, ("v", "p"))


def test_permutation_sinks_through_convert_and_per_tensor_quantizer_into_contraction():
    source = _attention()
    rewritten, receipt = propagate_layouts(source, Rules())
    ops = [node.op for node in rewritten.nodes]
    assert "transpose" not in ops
    mm = rewritten.node("mm")
    assert dict(mm.attrs)["rhs_permutation"] == "0,1,3,2"
    codes = rewritten.node(mm.inputs[1])
    assert codes.op == "quant" and codes.type.shape == (1, 2, 7, 4)
    convert = rewritten.node(codes.inputs[0])
    assert convert.op == "f32_to_bf16" and convert.inputs == ("v",) and convert.type.shape == (1, 2, 7, 4)
    assert rewritten.node(mm.inputs[2]).inputs == (convert.id,)
    assert verify_layout_propagation(rewritten, receipt, Rules()).digest() == source.digest()
    with pytest.raises(ValueError, match="rules"):
        verify_layout_propagation(rewritten, receipt)


def test_per_axis_quantizer_blocks_and_mixed_consumers_materialize_once():
    for source in (_attention(per_axis=True), _attention(extra_consumer=True)):
        rewritten, receipt = propagate_layouts(source, Rules())
        assert rewritten.digest() == source.digest() and not receipt["original_nodes"]
        assert [node.op for node in rewritten.nodes].count("transpose") == 1


def test_offset_or_broadcast_gathers_are_not_permutations():
    x = SemanticNode("x", "input", (), TensorType((4, 6), "f32", F32), effect="input")
    sliced = SemanticNode(
        "s",
        "gather",
        ("x",),
        TensorType((4, 3), "f32", F32),
        index_maps=(IndexMap(2, ((1, 0), (0, 1)), (0, 3)), pointwise_identity_maps(2, 1)[-1]),
    )
    assert permutation_map(sliced, x) is None


def test_unpatchify_flatten_transpose_round_trip_cancels_through_reshapes():
    """[1,4,6] -> reshape [1,2,2,6] -> transpose NCHW [1,6,2,2] -> reshape [1,6,4] -> transpose [1,4,6] == x."""
    x = SemanticNode("x", "input", (), TensorType((1, 4, 6), "f32", F32), effect="input")
    split = SemanticNode("split", "reshape", ("x",), TensorType((1, 2, 2, 6), "f32", F32))
    nchw = _perm("nchw", "split", (1, 2, 2, 6), (0, 2, 3, 1))
    flat = SemanticNode("flat", "reshape", ("nchw",), TensorType((1, 6, 4), "f32", F32))
    back = _perm("back", "flat", (1, 6, 4), (0, 2, 1))
    out = SemanticNode(
        "out",
        "f32_add",
        ("back", "x"),
        TensorType((1, 4, 6), "f32", F32),
        (("numeric_semantics", "ieee754-f32-add-rne-v1"),),
        index_maps=pointwise_identity_maps(3, 2),
    )
    source = _request((x, split, nchw, flat, back, out), ("out",), ("x",))
    rewritten, receipt = propagate_layouts(source)
    assert [node.id for node in rewritten.nodes] == ["x", "out"]
    assert rewritten.node("out").inputs == ("x", "x")
    data = np.random.default_rng(5).standard_normal((1, 4, 6)).astype("<f4")
    assert evaluate_graph(source, {"x": _value(x, data)}) == evaluate_graph(rewritten, {"x": _value(x, data)})
    assert verify_layout_propagation(rewritten, receipt).digest() == source.digest()


def test_non_affine_movement_composition_is_left_alone():
    x = SemanticNode("x", "input", (), TensorType((2, 3), "f32", F32), effect="input")
    t = _perm("t", "x", (2, 3), (1, 0))
    flat = SemanticNode("flat", "reshape", ("t",), TensorType((6,), "f32", F32))
    source = _request((x, t, flat), ("flat",), ("x",))
    rewritten, _ = propagate_layouts(source)
    assert rewritten.digest() == source.digest()


def test_gather_of_gather_composes_into_one_affine_read():
    x = SemanticNode("x", "input", (), TensorType((4, 6), "f32", F32), effect="input")
    first = SemanticNode(
        "g1",
        "gather",
        ("x",),
        TensorType((4, 3), "f32", F32),
        index_maps=(IndexMap(2, ((1, 0), (0, 2)), (0, 0)), pointwise_identity_maps(2, 1)[-1]),
    )
    second = SemanticNode(
        "g2",
        "gather",
        ("g1",),
        TensorType((3, 2), "f32", F32),
        index_maps=(IndexMap(2, ((0, 2), (1, 0)), (0, 0)), pointwise_identity_maps(2, 1)[-1]),
    )
    source = _request((x, first, second), ("g2",), ("x",))
    rewritten, receipt = propagate_layouts(source)
    assert [node.id for node in rewritten.nodes] == ["x", "g2"] and rewritten.node("g2").inputs == ("x",)
    data = np.random.default_rng(7).standard_normal((4, 6)).astype("<f4")
    assert evaluate_graph(source, {"x": _value(x, data)}) == evaluate_graph(rewritten, {"x": _value(x, data)})
    assert verify_layout_propagation(rewritten, receipt).digest() == source.digest()


def test_round_trip_through_full_flatten_cancels_as_a_chain():
    """Pairwise compositions through a 1-D flatten are not affine; the whole chain is the identity."""
    x = SemanticNode("x", "input", (), TensorType((1, 4, 6), "f32", F32), effect="input")
    nchw = SemanticNode(
        "nchw",
        "gather",
        ("x",),
        TensorType((1, 6, 2, 2), "f32", F32),
        index_maps=(
            IndexMap(4, ((1, 0, 0, 0), (0, 0, 2, 1), (0, 1, 0, 0)), (0, 0, 0)),
            pointwise_identity_maps(4, 1)[-1],
        ),
    )
    flat = SemanticNode("flat", "reshape", ("nchw",), TensorType((24,), "f32", F32))
    back = SemanticNode(
        "back",
        "gather",
        ("flat",),
        TensorType((1, 4, 6), "f32", F32),
        index_maps=(IndexMap(3, ((0, 1, 4),), (0,)), pointwise_identity_maps(3, 1)[-1]),
    )
    out = SemanticNode(
        "out",
        "f32_add",
        ("back", "x"),
        TensorType((1, 4, 6), "f32", F32),
        (("numeric_semantics", "ieee754-f32-add-rne-v1"),),
        index_maps=pointwise_identity_maps(3, 2),
    )
    source = _request((x, nchw, flat, back, out), ("out",), ("x",))
    rewritten, receipt = propagate_layouts(source)
    assert [node.id for node in rewritten.nodes] == ["x", "out"]
    data = np.random.default_rng(9).standard_normal((1, 4, 6)).astype("<f4")
    assert evaluate_graph(source, {"x": _value(x, data)}) == evaluate_graph(rewritten, {"x": _value(x, data)})
    assert verify_layout_propagation(rewritten, receipt).digest() == source.digest()
