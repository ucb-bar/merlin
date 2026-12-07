"""Pure elementwise CSE runs on the prepared whole-model source before any device routing sees it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from merlin.llvmlower.tensor_provenance_cse import PURE_ELEMENTWISE_FEATURE, share_before_routing

RECEIPT = "tensor-cse-before-routing.json"


@pytest.fixture(autouse=True)
def _default_selection(monkeypatch):
    monkeypatch.delenv("MERLIN_PASSES", raising=False)
    monkeypatch.delenv("MERLIN_PURE_TENSOR_CSE", raising=False)

_QUANTIZE = """
    %{name}e = tensor.empty() : tensor<8x32xi8>
    %{name} = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                                              affine_map<(d0, d1) -> (d0, d1)>],
                             iterator_types = ["parallel", "parallel"]}}
        ins(%x : tensor<8x32xf32>) outs(%{name}e : tensor<8x32xi8>) {{
    ^bb0(%in: f32, %out: i8):
      %s = arith.constant 3.200000e+01 : f32
      %lo = arith.constant -1.280000e+02 : f32
      %hi = arith.constant 1.270000e+02 : f32
      %m = arith.mulf %in, %s : f32
      %r = math.roundeven %m : f32
      %c0 = arith.maximumf %r, %lo : f32
      %c1 = arith.minimumf %c0, %hi : f32
      %i = arith.fptosi %c1 : f32 to i8
      linalg.yield %i : i8
    }} -> tensor<8x32xi8>"""

_PRODUCT = """
    %{name}e = tensor.empty() : tensor<8x16xi32>
    %{name}f = linalg.fill ins(%z : i32) outs(%{name}e : tensor<8x16xi32>) -> tensor<8x16xi32>
    %{name} = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                              affine_map<(d0, d1, d2) -> (d2, d1)>,
                                              affine_map<(d0, d1, d2) -> (d0, d1)>],
                             iterator_types = ["parallel", "parallel", "reduction"]}}
        ins(%{lhs}, %{rhs} : tensor<8x32xi8>, tensor<32x16xi8>) outs(%{name}f : tensor<8x16xi32>) {{
    ^bb0(%a: i8, %b: i8, %acc: i32):
      %ae = arith.extsi %a : i8 to i32
      %be = arith.extsi %b : i8 to i32
      %p = arith.muli %ae, %be : i32
      %t = arith.addi %acc, %p : i32
      linalg.yield %t : i32
    }} -> tensor<8x16xi32>"""

_MODEL = ("""builtin.module {
  func.func @forward(%x: tensor<8x32xf32>, %w0: tensor<32x16xi8>, %w1: tensor<32x16xi8>)
      -> (tensor<8x16xi32>, tensor<8x16xi32>) {
    %z = arith.constant 0 : i32"""
          + _QUANTIZE.format(name="q0") + _QUANTIZE.format(name="q1")
          + _PRODUCT.format(name="y0", lhs="q0", rhs="w0") + _PRODUCT.format(name="y1", lhs="q1", rhs="w1")
          + """
    func.return %y0, %y1 : tensor<8x16xi32>, tensor<8x16xi32>
  }
}
""")


def _quantizers(text):
    from merlin.frontends.linalg_mlir import parse_mlir_text

    return [op for op in parse_mlir_text(text).walk()
            if op.name == "linalg.generic" and str(op.results[0].type) == "tensor<8x32xi8>"]


@pytest.fixture
def routing_input(monkeypatch):
    """Record the exact source the device-routing stage receives, then route nothing."""
    from merlin.llvmlower import device_preparation

    seen = []

    def observe(device, prepared, work, **_kwargs):
        seen.append(prepared.read_text(encoding="utf-8"))
        return prepared

    monkeypatch.setattr(device_preparation, "prepare_device_route", observe)
    return seen


def _prepare(tmp_path, features):
    from merlin.runtime.backends.zephyr_model import prepare_for_lowering

    source = tmp_path / "model.mlir"
    source.write_text(_MODEL, encoding="utf-8")
    return prepare_for_lowering(source, tmp_path, features=features, blocking=False)


def test_routing_receives_one_quantizer_for_both_products(tmp_path, routing_input):
    _prepare(tmp_path, frozenset({PURE_ELEMENTWISE_FEATURE}))
    (routed,) = routing_input
    assert len(_quantizers(routed)) == 1
    receipt = json.loads((tmp_path / RECEIPT).read_text())
    assert receipt["refusal"] is None
    assert receipt["rewrites"]["linalg.generic"] == 1


def test_a_default_build_shares_before_routing(tmp_path, routing_input):
    _prepare(tmp_path, frozenset())
    (routed,) = routing_input
    assert len(_quantizers(routed)) == 1
    assert json.loads((tmp_path / RECEIPT).read_text())["rewrites"]["linalg.generic"] == 1


@pytest.mark.parametrize("variable, value", [("MERLIN_PASSES", "-pure-tensor-cse"), ("MERLIN_PURE_TENSOR_CSE", "0")])
def test_opting_out_hands_routing_the_original_source(tmp_path, routing_input, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    _prepare(tmp_path, frozenset())
    (routed,) = routing_input
    assert len(_quantizers(routed)) == 2
    assert not (tmp_path / RECEIPT).exists()


def test_an_explicit_selection_runs_when_the_default_is_opted_out(tmp_path, routing_input, monkeypatch):
    monkeypatch.setenv("MERLIN_PURE_TENSOR_CSE", "0")
    _prepare(tmp_path, frozenset({PURE_ELEMENTWISE_FEATURE}))
    (routed,) = routing_input
    assert len(_quantizers(routed)) == 1


def _write(tmp_path):
    source = tmp_path / "prepared.mlir"
    source.write_text(_MODEL, encoding="utf-8")
    return source


def test_unbound_selection_writes_the_shared_source_and_its_receipt(tmp_path):
    source = _write(tmp_path)
    output = share_before_routing(source, tmp_path / "work")
    assert output != source and len(_quantizers(output.read_text())) == 1
    assert source.read_text() == _MODEL
    receipt = json.loads((tmp_path / "work" / RECEIPT).read_text())
    assert receipt["schema"] == "merlin.tensor_cse_before_routing.v1"
    assert receipt["refusal"] is None and receipt["rewrites"]["linalg.generic"] == 1


@pytest.mark.parametrize("device, reason", [
    (SimpleNamespace(exact_selection=object()), "exact_source_selection"),
    (SimpleNamespace(catalog_manifest="catalog.json", catalog_object="catalog.o"), "exact_source_selection"),
    (SimpleNamespace(catalog_builder=lambda prepared, work: None), "exact_source_selection"),
    (SimpleNamespace(offload_selection=object()), "exact_source_selection"),
    (SimpleNamespace(connected_spatial=object()), "exact_source_selection"),
    (SimpleNamespace(quantized_sum=object()), "exact_source_selection"),
    (SimpleNamespace(require_complete_groups=True), "routed_during_preparation"),
    (SimpleNamespace(sibling_source=object()), "routed_during_preparation"),
    (SimpleNamespace(prepared_transform=lambda prepared, work: prepared), "caller_source_transform"),
    (SimpleNamespace(post_offload_transform=lambda prepared, work: prepared), "caller_source_transform"),
])
def test_source_bound_routing_keeps_the_source_and_records_why(tmp_path, device, reason):
    source = _write(tmp_path)
    assert share_before_routing(source, tmp_path / "work", device=device) == source
    receipt = json.loads((tmp_path / "work" / RECEIPT).read_text())
    assert receipt["refusal"] == reason and receipt["rewrites"] == {}


def test_a_shape_selector_alone_does_not_refuse(tmp_path):
    source = _write(tmp_path)
    output = share_before_routing(source, tmp_path / "work", device=SimpleNamespace(select=lambda _shape: True))
    assert len(_quantizers(output.read_text())) == 1


def test_a_caller_model_transform_keeps_the_source_and_records_why(tmp_path):
    source = _write(tmp_path)
    assert share_before_routing(source, tmp_path / "work", caller_transform=True) == source
    assert json.loads((tmp_path / "work" / RECEIPT).read_text())["refusal"] == "caller_source_transform"


_MIXED_MATMUL = """module {
  func.func @forward(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>) -> tensor<16x16xi32> {
    %z = arith.constant 0 : i32
    %e = tensor.empty() : tensor<16x16xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<16x16xi32>) -> tensor<16x16xi32>
    %o = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
                       outs(%f : tensor<16x16xi32>) -> tensor<16x16xi32>
    return %o : tensor<16x16xi32>
  }
}
"""


@pytest.mark.parametrize("text", [_MIXED_MATMUL, _MODEL.replace("%q1, %w1", "%q0, %w1").replace(_QUANTIZE.format(name="q1"), "")],
                         ids=["unreadable", "nothing_to_share"])
def test_the_default_leaves_no_receipt_when_nothing_changes(tmp_path, text):
    source = tmp_path / "prepared.mlir"
    source.write_text(text, encoding="utf-8")
    assert share_before_routing(source, tmp_path / "work", explicit=False) == source
    assert not (tmp_path / "work" / RECEIPT).exists()


def test_a_default_whole_model_build_accepts_a_source_the_parser_cannot_read(tmp_path, routing_input):
    from merlin.runtime.backends.zephyr_model import prepare_for_lowering

    source = tmp_path / "model.mlir"
    source.write_text(_MIXED_MATMUL, encoding="utf-8")
    prepare_for_lowering(source, tmp_path, blocking=False)
    (routed,) = routing_input
    assert "linalg.matmul" in routed and not (tmp_path / RECEIPT).exists()
