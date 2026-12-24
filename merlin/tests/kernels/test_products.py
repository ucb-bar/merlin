"""A replaced contraction keeps its operands, maps and accumulator, so nothing else may be in its body."""

from __future__ import annotations

import pytest
from captured_program import contraction, tensor

from merlin.common import mlir_query as mq
from merlin.kernels import products, shapes
from merlin.system import offload

_SHAPES = ((4, 4), (4, 4), (4, 4))
_PRODUCT = "    %p = arith.muli %lx, %rx : i32\n"
_INEXACT = {
    "input zero point": "    %z = arith.constant 3 : i32\n    %c = arith.subi %lx, %z : i32\n"
    "    %term = arith.muli %c, %rx : i32",
    "doubled product": _PRODUCT + "    %term = arith.addi %p, %p : i32",
    "square of a sum": "    %s = arith.addi %lx, %rx : i32\n    %term = arith.muli %s, %s : i32",
    "square of one input": "    %term = arith.muli %lx, %lx : i32",
    "product that wraps": "    %p = arith.muli %a, %b : i8\n    %term = arith.extsi %p : i8 to i32",
    "scaled product": _PRODUCT + "    %c = arith.constant 2 : i32\n    %term = arith.muli %p, %c : i32",
}


def _contraction(**options):
    text = contraction("%l", "%r", _SHAPES, **options)
    signature = f"%l: {tensor(_SHAPES[0], 'i8')}, %r: {tensor(_SHAPES[1], 'i8')}"
    out = tensor(_SHAPES[2], "i32")
    module = mq.parse(f"module {{ func.func @f({signature}) -> {out} {{\n{text}\n return %y : {out} }} }}")
    return module, next(op for op in module.walk() if op.name == "linalg.generic")


@pytest.mark.parametrize("body", [None, "    %term = arith.muli %rx, %lx : i32"])
def test_a_plain_accumulation_is_a_matrix_product(body):
    _module, op = _contraction(body=body)
    assert products.matrix_product_refusal(op) is None


@pytest.mark.parametrize("body", _INEXACT.values(), ids=_INEXACT)
def test_a_body_that_does_more_than_accumulate_products_is_not_a_contraction(body, monkeypatch):
    module, op = _contraction(body=body)
    with pytest.raises(products.NotAProduct, match="body"):
        products.sum_of_products(op)
    assert not shapes.observe_contractions(module)
    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))
    assert not offload.offloadable_contractions(module, "synthetic")


def test_a_product_formed_in_a_type_that_holds_it_is_exact():
    wide = """    %h = arith.extsi %a : i8 to i16
    %g = arith.extsi %b : i8 to i16
    %p = arith.muli %h, %g : i16
    %term = arith.extsi %p : i16 to i32"""
    _module, op = _contraction(body=wide)
    # The unused i32 widenings of the template compute nothing.
    assert products.matrix_product_refusal(op) is None


@pytest.mark.parametrize("widen", [("extui", "extsi"), ("extsi", "extui"), ("extui", "extui")])
def test_unsigned_operands_are_read_and_are_not_offered_to_a_signed_unit(widen, monkeypatch):
    module, op = _contraction(widen=widen)
    assert products.sum_of_products(op).unsigned == tuple(kind == "extui" for kind in widen)
    assert "unsigned" in products.signed_refusal(op)
    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))
    assert not offload.offloadable_contractions(module, "synthetic")


@pytest.mark.parametrize(
    "maps", [("(k, m)", "(k, n)", "(m, n)"), ("(m, k)", "(n, k)", "(m, n)"), ("(m, k)", "(k, n)", "(n, m)")]
)
def test_a_square_transpose_is_read_from_the_maps(maps, monkeypatch):
    module, op = _contraction(maps=maps)
    assert products.signed_refusal(op) is None
    assert "transpose" in products.matrix_product_refusal(op)
    monkeypatch.setattr(offload, "device_dtype_triples", lambda _device: (("i8", "i8", "i32"),))
    assert not offload.offloadable_contractions(module, "synthetic")
