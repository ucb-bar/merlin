"""Equal deterministic source values are computed once and fan out to every reader."""

from dataclasses import replace

import pytest

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation
from merlin.semantic_compiler.value_numbering import number_values, verify_value_numbering

RAW = "raw-bit-pattern"
TARGET = "test-target"


class Rules:
    identity = "test.value_rules.v1"

    def mergeable(self, node):
        return node.op in {"f32_to_bf16", "quantize.codes"}


def _quantizer(name, source, exp=-6, fqn="q"):
    return SemanticNode(
        name,
        "quantize.codes",
        (source,),
        TensorType((2, 4), "i8", "signed-i8"),
        (("mode", "static"), ("prov.fqn", fqn), ("static_exp", exp)),
    )


def _convert(name, source):
    return SemanticNode(
        name,
        "f32_to_bf16",
        (source,),
        TensorType((2, 4), "bf16", RAW),
        (("numeric_semantics", "f32-to-bf16-rne-v1"),),
        index_maps=pointwise_identity_maps(2, 1),
    )


def _reader(name, source):
    return SemanticNode(
        name, "copy", (source,), TensorType((2, 4), "i8", "signed-i8"), index_maps=pointwise_identity_maps(2, 1)
    )


def _source(k_exp=-6, v_input="cv"):
    x = SemanticNode("x", "input", (), TensorType((2, 4), "f32", RAW), effect="input")
    nodes = [
        x,
        _convert("cq", "x"),
        _convert("ck", "x"),
        _convert("cv", "x"),
        _quantizer("qq", "cq", fqn="q_proj"),
        _quantizer("qk", "ck", k_exp, fqn="k_proj"),
        _quantizer("qv", v_input, fqn="v_proj"),
        _reader("oq", "qq"),
        _reader("ok", "qk"),
        _reader("ov", "qv"),
    ]
    return KernelRequest(
        tuple(nodes), ("oq", "ok", "ov"), ("external",) * 3, (("x", "external"),), TARGET, "diagnostic"
    )


def test_equal_conversions_and_quantizers_merge_transitively_ignoring_provenance():
    source = _source()
    merged, record = number_values(source, Rules())
    ids = [node.id for node in merged.nodes]
    assert ids == ["x", "cq", "qq", "oq", "ok", "ov"]
    assert {node.id: node.inputs for node in merged.nodes}["ok"] == ("qq",)
    assert record["merged"] == [["ck", "cq"], ["cv", "cq"], ["qk", "qq"], ["qv", "qq"]]
    assert verify_value_numbering(merged, record, Rules()).digest() == source.digest()


def test_different_exponent_or_operand_or_unselected_ops_do_not_merge():
    merged, record = number_values(_source(k_exp=-5), Rules())
    assert ["qk", "qq"] not in record["merged"] and ["qv", "qq"] in record["merged"]
    merged, record = number_values(_source(v_input="x"), Rules())  # wrong operand type: v reads x directly
    assert ["qv", "qq"] not in record["merged"]
    unchanged, record = number_values(_source(), None)
    assert unchanged is not None and record["merged"] == [] and unchanged.digest() == _source().digest()


def test_outputs_are_never_removed():
    source = _source()
    source = replace(source, outputs=("oq", "qk"), output_storages=("external",) * 2)
    merged, record = number_values(source, Rules())
    assert "qk" in {node.id for node in merged.nodes}
    assert ["ck", "cq"] in record["merged"]


def test_receipt_tampering_and_rule_changes_are_refused():
    source = _source()
    merged, record = number_values(source, Rules())
    with pytest.raises(ValueError):
        verify_value_numbering(merged, {**record, "merged": record["merged"][:-1]}, Rules())

    class Other(Rules):
        identity = "test.value_rules.v2"

    with pytest.raises(ValueError):
        verify_value_numbering(merged, record, Other())


def test_source_preparation_wraps_and_replays_value_numbering():
    source = _source()
    prepared, record = prepare_source(source, value_rules=Rules())
    assert record["schema"] == "merlin.source_preparation.v9"
    assert len(prepared.nodes) == 6
    verify_source_preparation(prepared, record, value_rules=Rules())
    with pytest.raises(ValueError):
        verify_source_preparation(prepared, record)
