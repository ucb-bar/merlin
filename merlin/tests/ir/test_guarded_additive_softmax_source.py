"""Recognize a guarded floating additive mask without admitting its values."""

from dataclasses import replace
from math import prod

import pytest

from merlin.semantic_compiler.guarded_softmax_source import recognize_guarded_additive_masked_row_softmax
from merlin.semantic_compiler.model import IndexMap, SemanticNode, TensorType, pointwise_identity_maps
from merlin.tests.ir.test_guarded_softmax_source import guarded_graph


def additive_graph(shape=(2, 3, 5), *, shared_maximum=False):
    source = guarded_graph(shape, shared_maximum=shared_maximum)
    rank = len(shape)
    identity = pointwise_identity_maps(rank, 1)[0]
    mask_map = IndexMap(rank, identity.coefficients[-2:], (0, 0))
    mask = SemanticNode("excluded", "input", (), TensorType(shape[-2:], "f32", "raw-bit-pattern"), effect="input")
    masked = SemanticNode(
        "masked",
        "f32_add",
        ("scores", mask.id),
        source.node("scores").type,
        (("numeric_semantics", "ieee754-f32-add-rne-v1"),),
        index_maps=(identity, mask_map, identity),
    )
    removed = {"excluded", "mask_view", "fill", "negative_inf", "masked"}
    return replace(
        source,
        nodes=(
            source.node("scores"),
            mask,
            masked,
            *(node for node in source.nodes if node.id not in removed | {"scores"}),
        ),
        constants=tuple(binding for binding in source.constants if binding.node_id != "negative_inf"),
    )


@pytest.mark.parametrize("shape", [(2, 3, 5), (1, 2, 3, 33)])
@pytest.mark.parametrize("shared", [False, True])
def test_guarded_additive_region_accounts_for_real_mask_and_guard(shape, shared):
    source = additive_graph(shape, shared_maximum=shared)
    region = recognize_guarded_additive_masked_row_softmax(source, "guarded")
    assert region.scores == "scores" and region.mask == "excluded" and region.result == "guarded"
    assert region.matrix_shape == (prod(shape[:-1]), shape[-1])
    assert region.mask_map.apply((0,) * len(shape)) == (0, 0)
    assert set(region.computations) == {node.id for node in source.nodes if node.effect == "pure"}
    assert region.record()["mask_values"] == "unqualified_source_f32_addends"


@pytest.mark.parametrize("fault", ["mask_type", "addition", "map", "guard", "outside_consumer"])
def test_guarded_additive_region_rejects_different_or_escaping_source(fault):
    source = additive_graph()
    if fault == "mask_type":
        wrong = replace(source.node("excluded"), type=TensorType((3, 5), "i1", "boolean"))
    elif fault == "addition":
        wrong = replace(source.node("masked"), attrs=())
    elif fault == "map":
        node = source.node("masked")
        wrong = replace(
            node,
            index_maps=(node.index_maps[0], IndexMap(3, node.index_maps[1].coefficients, (1, 0)), node.index_maps[2]),
        )
    elif fault == "guard":
        wrong = replace(source.node("guard_maximum"), inputs=("scores", "min_seed"))
    else:
        source = replace(
            source,
            nodes=(*source.nodes, SemanticNode("escape", "copy", ("masked",), source.node("masked").type)),
        )
        wrong = None
    if wrong is not None:
        source = replace(source, nodes=tuple(wrong if node.id == wrong.id else node for node in source.nodes))
    with pytest.raises(ValueError):
        recognize_guarded_additive_masked_row_softmax(source, "guarded")
