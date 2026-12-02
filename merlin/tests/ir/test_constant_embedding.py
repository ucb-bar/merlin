"""Constant-index embedding lookups become exact affine row gathers."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.semantic_compiler.constant_embedding import rewrite_constant_embeddings, verify_constant_embeddings
from merlin.semantic_compiler.linalg_constants import read_tensor_bytes
from merlin.semantic_compiler.model import ConstantBinding, KernelRequest, SemanticNode, TensorType
from merlin.semantic_compiler.reference import TensorValue, evaluate_graph
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation


def _request(indices, rows=12, width=3, *, runtime=False):
    indices = np.asarray(indices, dtype="<i8")
    shape = tuple(indices.shape)
    index_type = TensorType(shape, "i64", "signed-i64")
    effect = "input" if runtime else "constant"
    index = SemanticNode("idx", effect, (), index_type, effect=effect)
    table = SemanticNode("table", "input", (), TensorType((rows, width), "f32", "raw-bit-pattern"), effect="input")
    lookup = SemanticNode(
        "out",
        "embedding_lookup",
        ("idx", "table"),
        TensorType((*shape, width), "f32", "raw-bit-pattern"),
        attrs=(
            ("index_domain", "nonnegative-below-table-rows"),
            ("minimum_index_bits", max(2, (rows - 1).bit_length() + 1)),
        ),
    )
    inputs = (("table", "external"),) + ((("idx", "external"),) if runtime else ())
    constants = () if runtime else (ConstantBinding("idx", "i64-le", indices.tobytes().hex()),)
    return KernelRequest(
        (index, table, lookup),
        ("out",),
        ("external",),
        inputs,
        "synthetic",
        lowering_policy="diagnostic",
        constants=constants,
    )


def _run(source, table):
    constants = {
        c.node_id: read_tensor_bytes(source.node(c.node_id).type, bytes.fromhex(c.data_hex))[1]
        for c in source.constants
    }
    value = TensorValue(source.node("table").type, tuple(int(x) for x in table.view("<u4").ravel()))
    return evaluate_graph(source, {"table": value}, constants=constants)


@pytest.mark.parametrize(
    "indices",
    [
        [list(range(12))],  # identity position ids
        [[3, 5, 7, 9], [4, 6, 8, 10]],  # affine in both axes with an offset
        [[2, 2, 2]],  # broadcast row
    ],
)
def test_affine_constant_indices_become_bit_exact_gathers(indices):
    source = _request(indices)
    table = np.random.default_rng(7).standard_normal((12, 3)).astype("<f4")
    rewritten, receipt = rewrite_constant_embeddings(source)
    assert rewritten.node("out").op == "gather" and rewritten.node("out").inputs == ("table",)
    assert len(receipt["rewrites"]) == 1
    assert _run(rewritten, table) == _run(source, table)
    assert verify_constant_embeddings(rewritten, receipt).digest() == source.digest()
    prepared, record = prepare_source(source)
    assert prepared.digest() == rewritten.digest()
    assert verify_source_preparation(prepared, record).digest() == source.digest()


@pytest.mark.parametrize(
    "indices,runtime",
    [
        ([[0, 1, 3]], False),  # not affine
        ([[10, 11, 12]], False),  # out of table bounds
        ([[0, 1, 2]], True),  # runtime indices
    ],
)
def test_non_affine_out_of_range_or_runtime_indices_stay_lookups(indices, runtime):
    source = _request(indices, runtime=runtime)
    rewritten, receipt = rewrite_constant_embeddings(source)
    assert rewritten.digest() == source.digest() and not receipt["rewrites"]


def test_tampered_embedding_receipt_is_rejected():
    source = _request([list(range(12))])
    rewritten, receipt = rewrite_constant_embeddings(source)
    with pytest.raises(ValueError):
        verify_constant_embeddings(rewritten, dict(receipt, max_work=0))
    bad = replace(rewritten, nodes=rewritten.nodes[:2] + (replace(rewritten.node("out"), attrs=(("x", 1),)),))
    with pytest.raises(ValueError):
        verify_constant_embeddings(bad, receipt)
