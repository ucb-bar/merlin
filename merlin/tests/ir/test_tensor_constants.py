"""Compile-time tensor movement and wide scans preserve exact source bits."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.semantic_compiler.constant_folding import fold_source_constants, verify_constant_folding
from merlin.semantic_compiler.linalg_constants import read_tensor_bytes
from merlin.semantic_compiler.model import ConstantBinding, IndexMap, KernelRequest, SemanticNode, TensorType
from merlin.semantic_compiler.reference import evaluate_graph
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation


def _request(raw, dtype="f32", policy="raw-bit-pattern"):
    width = {"i1": 1, "i8": 1, "i32": 4, "i64": 8, "bf16": 2, "f32": 4, "f64": 8, "fp8_e4m3": 1}[dtype]
    count = len(raw) // width
    type_ = TensorType((count,), dtype, policy)
    literal = SemanticNode("literal", "constant", (), type_, effect="constant")
    encoding, _ = read_tensor_bytes(type_, raw)
    return KernelRequest(
        (literal,),
        ("literal",),
        ("external",),
        (),
        "synthetic",
        constants=(ConstantBinding("literal", encoding, raw.hex()),),
    )


def _evaluate(source):
    return evaluate_graph(
        source,
        {},
        constants={
            c.node_id: read_tensor_bytes(
                source.node(c.node_id).type,
                bytes.fromhex(c.data_hex),
            )[1]
            for c in source.constants
        },
    )


@pytest.mark.parametrize(
    "dtype,policy,width",
    [
        ("i1", "boolean", 1),
        ("i8", "signed-i8", 1),
        ("i32", "exact-i32", 4),
        ("i64", "signed-i64", 8),
        ("bf16", "raw-bit-pattern", 2),
        ("f32", "raw-bit-pattern", 4),
        ("f64", "raw-bit-pattern", 8),
        ("fp8_e4m3", "raw-bit-pattern", 1),
    ],
)
def test_movement_preserves_arbitrary_bits_including_nan_payloads(dtype, policy, width):
    codes = [0, 1, (1 << (8 * width)) - 1, 1 << (8 * width - 1), 3, 7]
    if dtype == "i1":
        codes = [0, 1, 1, 0, 1, 0]
    source = _request(b"".join(code.to_bytes(width, "little") for code in codes), dtype, policy)
    matrix = SemanticNode("matrix", "reshape", ("literal",), TensorType((2, 3), dtype, policy))
    gathered = SemanticNode(
        "transpose",
        "gather",
        ("matrix",),
        TensorType((3, 2), dtype, policy),
        index_maps=(IndexMap(2, ((0, 1), (1, 0)), (0, 0)), IndexMap(2, ((1, 0), (0, 1)), (0, 0))),
    )
    identity = SemanticNode("copy", "identity", ("transpose",), gathered.type)
    source = replace(
        source,
        nodes=(*source.nodes, matrix, gathered, identity),
        outputs=("copy", "transpose"),
        output_storages=("external", "external"),
    )
    folded, record = fold_source_constants(source, include_tensor_ops=True)
    assert len(record["folds"]) == 3 and _evaluate(folded) == _evaluate(source)
    assert verify_constant_folding(folded, record).digest() == source.digest()
    old, legacy = fold_source_constants(source)
    assert not legacy["folds"] and verify_constant_folding(old, legacy).digest() == source.digest()


@pytest.mark.parametrize("outer,extent,stride", [(1, 3, 1), (2, 3, 2), (3, 1, 4), (1, 50, 1)])
def test_ordered_scan_rounds_f64_accumulator_then_each_f32_output(outer, extent, stride):
    count = outer * extent * stride
    rng = np.random.default_rng(count)
    values = rng.normal(size=(outer, extent, stride)).astype("<f4")
    if extent == 3:
        values[0, :, 0] = [16777216.0, 1.0, -16777216.0]
    source = _request(values.tobytes())
    node = SemanticNode(
        "prefix",
        "ordered_f32_scan_f64",
        ("literal",),
        source.nodes[0].type,
        attrs=(("stride", stride), ("extent", extent), ("numeric_semantics", "ordered-f32-prefix-f64-rne-v1")),
    )
    source = replace(source, nodes=(*source.nodes, node), outputs=(node.id,))
    prepared, record = prepare_source(source)
    assert record["folds"] and verify_source_preparation(prepared, record).digest() == source.digest()
    expected = np.cumsum(values, axis=1, dtype=np.float64).astype("<f4").tobytes()
    assert bytes.fromhex(prepared.constants[-1].data_hex) == expected
    assert _evaluate(prepared) == _evaluate(source)
    limited, receipt = fold_source_constants(source, include_tensor_ops=True, element_budget=2 * count - 1)
    assert not receipt["folds"] and receipt["deferred"] and limited.digest() == source.digest()


@pytest.mark.parametrize("mutation", ["bounds", "output_map", "numerics", "shape"])
def test_invalid_constant_views_are_deferred(mutation):
    source = _request(np.arange(6, dtype="<f4").tobytes())
    node = SemanticNode(
        "view",
        "gather",
        ("literal",),
        source.nodes[0].type,
        index_maps=(IndexMap(1, ((1,),), (0,)), IndexMap(1, ((1,),), (0,))),
    )
    if mutation == "bounds":
        node = replace(node, index_maps=(IndexMap(1, ((1,),), (1,)), node.index_maps[1]))
    elif mutation == "output_map":
        node = replace(node, index_maps=(node.index_maps[0], IndexMap(1, ((-1,),), (5,))))
    elif mutation == "numerics":
        node = replace(node, type=TensorType((6,), "f32", "unrelated"))
    else:
        node = replace(node, op="reshape", type=TensorType((7,), "f32", "raw-bit-pattern"), index_maps=())
    source = replace(source, nodes=(*source.nodes, node), outputs=(node.id,))
    result, receipt = fold_source_constants(source, include_tensor_ops=True)
    assert not receipt["folds"] and receipt["deferred"] and result.digest() == source.digest()


@pytest.mark.parametrize("bits", [0x7FC00001, 0xFFC00001])
def test_scan_with_unqualified_nan_remains_unfolded(bits):
    source = _request(bits.to_bytes(4, "little"))
    node = SemanticNode(
        "scan",
        "ordered_f32_scan_f64",
        ("literal",),
        source.nodes[0].type,
        attrs=(("stride", 1), ("extent", 1), ("numeric_semantics", "ordered-f32-prefix-f64-rne-v1")),
    )
    source = replace(source, nodes=(*source.nodes, node), outputs=(node.id,))
    result, record = fold_source_constants(source, include_tensor_ops=True)
    assert not record["folds"] and "NaN" in record["deferred"][0]["reason"]
    assert verify_constant_folding(result, record).digest() == source.digest()


def test_scan_signed_zero_subnormal_and_output_overflow():
    codes = [0x80000000, 1, 0x80000001, 0x7F7FFFFF, 0x7F7FFFFF, 0xFF7FFFFF]
    source = _request(b"".join(word.to_bytes(4, "little") for word in codes))
    node = SemanticNode(
        "prefix",
        "ordered_f32_scan_f64",
        ("literal",),
        source.nodes[0].type,
        attrs=(("stride", 1), ("extent", len(codes)), ("numeric_semantics", "ordered-f32-prefix-f64-rne-v1")),
    )
    source = replace(source, nodes=(*source.nodes, node), outputs=(node.id,))
    folded, record = fold_source_constants(source, include_tensor_ops=True)
    assert _evaluate(folded) == _evaluate(source)
    values = _evaluate(folded)[0].elements
    assert values[0] == 0 and values[1] == 1 and values[4] == 0x7F800000 and values[5] == 0x7F7FFFFF
    assert verify_constant_folding(folded, record).digest() == source.digest()


@pytest.mark.parametrize("right", [False, True])
def test_constant_bucketize_folds_to_the_exact_source_boundary_count(right):
    from merlin.tests.runtime.test_bucketize_c import request_for

    boundaries = np.array([-np.inf, -1.0, -0.0, 0.0, 0.25, 0.25, 1.0, np.inf], dtype="<f4")
    bits = np.array(
        [
            0,
            0x80000000,
            0x3E800000,
            0x3F800000,
            0xBF800000,
            0x7F800000,
            0xFF800000,
            0x7FC12345,
            0xFFC00001,
            0x3E7FFFFF,
            0x3E800001,
            0x40000000,
        ],
        dtype="<u4",
    )
    values = bits.view("<f4")
    request = request_for(right, len(boundaries), (len(values),), limits=boundaries)
    value_node = replace(request.nodes[0], op="constant", effect="constant")
    source = replace(
        request,
        nodes=(value_node, *request.nodes[1:]),
        input_storages=(),
        constants=(*request.constants, ConstantBinding("values", "f32-le-raw", values.tobytes().hex())),
    )
    folded, receipt = fold_source_constants(source, include_tensor_ops=True)
    assert [row["original"]["id"] for row in receipt["folds"]] == ["out"]
    with np.errstate(invalid="ignore"):
        expected = np.searchsorted(boundaries, values, side="right" if right else "left").astype("<i8")
    # Unordered predicates count every boundary for a NaN query.
    expected[np.isnan(values)] = len(boundaries)
    out = next(c for c in folded.constants if c.node_id == "out")
    assert bytes.fromhex(out.data_hex) == expected.tobytes()
    assert verify_constant_folding(folded, receipt).digest() == source.digest()
    unchanged, receipt = fold_source_constants(source, include_tensor_ops=False)
    assert unchanged.digest() == source.digest() and not receipt["folds"]


def test_constant_bucketize_with_runtime_values_or_wrong_policy_is_not_folded():
    from merlin.tests.runtime.test_bucketize_c import request_for

    boundaries = np.array([0.0, 1.0], dtype="<f4")
    runtime = request_for(True, 2, (3,), limits=boundaries)
    folded, receipt = fold_source_constants(runtime, include_tensor_ops=True)
    assert folded.digest() == runtime.digest() and not receipt["folds"]
    value_node = replace(runtime.nodes[0], op="constant", effect="constant")
    wrong = replace(runtime.nodes[2], attrs=(("numeric_semantics", "other"), ("right", True), ("boundary_count", 2)))
    source = replace(
        runtime,
        nodes=(value_node, runtime.nodes[1], wrong),
        input_storages=(),
        constants=(*runtime.constants, ConstantBinding("values", "f32-le-raw", bytes(12).hex())),
    )
    folded, receipt = fold_source_constants(source, include_tensor_ops=True)
    assert folded.digest() == source.digest()
    assert receipt["deferred"][0]["node"] == "out"


def test_broadcast_constant_mask_chain_folds_through_concat():
    """Causal-style mask: cmpf(ole) of broadcast constants, andi, then concat with a constant."""
    rows = np.arange(4, dtype="<f4")
    columns = np.array([0, 1, 1, 3], dtype="<f4")
    other = np.array([[1, 0, 1, 1]] * 4, dtype=np.uint8).reshape(1, 4, 4)
    prefix = np.ones((1, 4, 2), dtype=np.uint8)
    f32 = lambda shape: TensorType(shape, "f32", "raw-bit-pattern")  # noqa: E731
    i1 = lambda shape: TensorType(shape, "i1", "boolean")  # noqa: E731
    a = SemanticNode("a", "constant", (), f32((1, 1, 4)), effect="constant")
    b = SemanticNode("b", "constant", (), f32((1, 4, 1)), effect="constant")
    m = SemanticNode("m", "constant", (), i1((1, 4, 4)), effect="constant")
    p = SemanticNode("p", "constant", (), i1((1, 4, 2)), effect="constant")
    compare = SemanticNode(
        "cmp",
        "mask",
        ("a", "b"),
        i1((1, 4, 4)),
        (("operation", "arith.cmpf"), ("predicate", "ole")),
        index_maps=(
            IndexMap(3, ((1, 0, 0), (0, 0, 0), (0, 0, 1)), (0, 0, 0)),
            IndexMap(3, ((1, 0, 0), (0, 1, 0), (0, 0, 0)), (0, 0, 0)),
            IndexMap(3, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0)),
        ),
    )
    both = SemanticNode(
        "and",
        "mask",
        ("cmp", "m"),
        i1((1, 4, 4)),
        (("operation", "arith.andi"), ("predicate", None)),
        index_maps=(IndexMap(3, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0)),) * 3,
    )
    joined = SemanticNode("cat", "concat", ("p", "and"), i1((1, 4, 6)), (("axis", 2),))
    out = SemanticNode("out", "input", (), f32((1,)), effect="input")
    source = KernelRequest(
        (a, b, m, p, compare, both, joined, out),
        ("cat", "out"),
        ("external", "external"),
        (("out", "external"),),
        "synthetic",
        lowering_policy="diagnostic",
        constants=(
            ConstantBinding("a", "f32-le-raw", columns.tobytes().hex()),
            ConstantBinding("b", "f32-le-raw", rows.tobytes().hex()),
            ConstantBinding("m", "i1-raw", other.tobytes().hex()),
            ConstantBinding("p", "i1-raw", prefix.tobytes().hex()),
        ),
    )
    folded, receipt = fold_source_constants(source, include_tensor_ops=True)
    assert [row["original"]["id"] for row in receipt["folds"]] == ["cmp", "and", "cat"]
    expected = np.concatenate((prefix, (columns[None, None, :] <= rows[None, :, None]) & other.astype(bool)), axis=2)
    produced = bytes.fromhex(next(c for c in folded.constants if c.node_id == "cat").data_hex)
    assert produced == expected.astype(np.uint8).tobytes()
    assert verify_constant_folding(folded, receipt).digest() == source.digest()
