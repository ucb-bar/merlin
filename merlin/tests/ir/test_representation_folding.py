"""BF16-exact values move as BF16 instead of being widened and re-narrowed."""

from dataclasses import replace

import numpy as np

from merlin.semantic_compiler.model import IndexMap, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.semantic_compiler.representation_folding import fold_representations, verify_representation_folding

RAW = "raw-bit-pattern"


def _t(shape, dtype):
    return TensorType(shape, dtype, RAW)


def _chain(extra_f32_reader=False, producer="widen"):
    x = SemanticNode("x", "input", (), _t((2, 4), "bf16"), effect="input")
    if producer == "widen":
        p = SemanticNode(
            "p",
            "bf16_to_f32",
            ("x",),
            _t((2, 4), "f32"),
            (("numeric_semantics", "bf16-to-f32-exact-v1"),),
            index_maps=pointwise_identity_maps(2, 1),
        )
    else:
        p = SemanticNode("p", "exact_op", ("x",), _t((2, 4), "f32"))
    swap = IndexMap(2, ((0, 1), (1, 0)), (0, 0))
    t = SemanticNode("t", "transpose", ("p",), _t((4, 2), "f32"), index_maps=(swap, pointwise_identity_maps(2, 1)[-1]))
    r = SemanticNode("r", "reshape", ("t",), _t((8,), "f32"))
    n = SemanticNode(
        "n",
        "f32_to_bf16",
        ("r",),
        _t((8,), "bf16"),
        (("numeric_semantics", "f32-to-bf16-rne-v1"),),
        index_maps=pointwise_identity_maps(1, 1),
    )
    o = SemanticNode("o", "copy", ("n",), _t((8,), "bf16"), index_maps=pointwise_identity_maps(1, 1))
    nodes, outputs = [x, p, t, r, n, o], ["o"]
    if extra_f32_reader:
        nodes.append(SemanticNode("f", "copy", ("t",), _t((4, 2), "f32"), index_maps=pointwise_identity_maps(2, 1)))
        outputs.append("f")
    return KernelRequest(
        tuple(nodes),
        tuple(outputs),
        ("external",) * len(outputs),
        (("x", "external"),),
        "synthetic",
        lowering_policy="diagnostic",
    )


class Rules:
    identity = "test-representation-v1"

    def bf16_exact(self, node):
        return node.op == "exact_op"

    def narrow(self, node):
        return replace(node, type=replace(node.type, dtype="bf16"))


def test_widen_move_narrow_becomes_bf16_movement_bit_exactly():
    source = _chain()
    folded, receipt = fold_representations(source)
    assert [node.op for node in folded.nodes] == ["input", "transpose", "reshape", "copy"]
    assert folded.node("t").inputs == ("x",) and folded.node("r").type.dtype == "bf16"
    assert folded.node("o").inputs == ("r",)
    # Bit-exactness: widening is exact and RNE narrowing of a widened value is
    # its original BF16 word, so both graphs are the same byte movement.
    words = np.random.default_rng(1).integers(0, 1 << 16, (2, 4), dtype=np.uint32)
    widened = (words << 16).view("<f4")
    narrowed = (widened.T.reshape(8).view("<u4") >> 16).astype(np.uint16)
    assert np.array_equal(narrowed, words.T.reshape(8).astype(np.uint16))
    assert verify_representation_folding(folded, receipt).digest() == source.digest()


def test_f32_reader_in_the_closure_blocks_folding():
    source = _chain(extra_f32_reader=True)
    folded, receipt = fold_representations(source)
    assert folded.digest() == source.digest() and not receipt["original_nodes"]


def test_target_declared_bf16_exact_producer_is_narrowed():
    source = _chain(producer="exact")
    unchanged, _ = fold_representations(source)
    assert unchanged.digest() == source.digest()
    folded, receipt = fold_representations(source, Rules())
    assert folded.node("p").type.dtype == "bf16" and "f32_to_bf16" not in [n.op for n in folded.nodes]
    assert verify_representation_folding(folded, receipt, Rules()).digest() == source.digest()
