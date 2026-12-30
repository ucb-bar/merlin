"""Names for whole rows give the same terms as following every number, and one element stands only for its own kind."""

from types import SimpleNamespace

import numpy as np
import pytest

from merlin.oot.grading import families
from merlin.runtime.abi import signature
from merlin.verification import reference, rows
from merlin.verification.source_program import Source
from merlin.verification.terms import Graph
from merlin.verification.whole_program import elements
from tests.unit.verification.test_whole_program import TEXTS

SHAPES = """func.func @forward(%a: tensor<2x3x5x6xi8>, %w: tensor<4x3x3x2xi8>, %b: tensor<4xi32>) -> (tensor<2x4x2x3xi32>, tensor<4x7xi32>, tensor<i32>) {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<2x4x2x3xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<2x4x2x3xi32>) -> tensor<2x4x2x3xi32>
  %c = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%a, %w : tensor<2x3x5x6xi8>, tensor<4x3x3x2xi8>) outs(%f : tensor<2x4x2x3xi32>) -> tensor<2x4x2x3xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(n, c, h, w) -> (n, c, h, w)>, affine_map<(n, c, h, w) -> (c)>, affine_map<(n, c, h, w) -> (n, c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%c, %b : tensor<2x4x2x3xi32>, tensor<4xi32>) outs(%e : tensor<2x4x2x3xi32>) {
  ^bb0(%x: i32, %y: i32, %o: i32):
    %s = arith.addi %x, %y : i32
    linalg.yield %s : i32
  } -> tensor<2x4x2x3xi32>
  %l = tensor.empty() : tensor<4x7xi32>
  %g = linalg.fill ins(%z : i32) outs(%l : tensor<4x7xi32>) -> tensor<4x7xi32>
  %k = tensor.expand_shape %b [[0, 1]] output_shape [4, 1] : tensor<4xi32> into tensor<4x1xi32>
  %i = tensor.insert_slice %k into %g[0, 3] [4, 1] [1, 1] : tensor<4x1xi32> into tensor<4x7xi32>
  %u = arith.constant dense<5> : tensor<i32>
  %t = linalg.generic {indexing_maps = [affine_map<(n) -> (n)>, affine_map<(n) -> ()>], iterator_types = ["reduction"]}
      ins(%b : tensor<4xi32>) outs(%u : tensor<i32>) {
  ^bb0(%x: i32, %o: i32):
    %m = arith.maxsi %x, %o : i32
    linalg.yield %m : i32
  } -> tensor<i32>
  func.return %r, %i, %t : tensor<2x4x2x3xi32>, tensor<4x7xi32>, tensor<i32>
}"""
NOTHING = SimpleNamespace(pointers=[SimpleNamespace(area=n) for n in range(9)], areas=[0] * 9, byte=lambda key: 0, result=lambda *_: 0)


@pytest.mark.parametrize("name", [*(name for name in TEXTS if name != "chain"), "large conv", "shapes"])
def test_a_tensor_of_names_means_what_its_elements_mean(name, monkeypatch):
    text = {**TEXTS, "shapes": SHAPES, "large conv": families.FAMILIES["conv"].program(dict(c=3, f=2, kernel=1, stride=1, h=3, w=17))}[name]
    monkeypatch.setattr(rows, "runs", lambda *_, **__: [NOTHING])  # a binary that computes 0
    monkeypatch.setattr(rows.Kind, "like", lambda self, lines: np.zeros(len(lines), bool))  # write every element out
    module, graph, parameters = reference.parse(text), Graph(), signature(text)
    single, found, _ = rows.pairs(rows.Tensors(module, elements(parameters)), None, None, parameters, None)
    wanted = [term for terms in Source(module, graph).run()[1] for term in terms.ravel()]
    assert [rows.rebuild(single, term, None, graph) for _, _, _, term in found] == wanted


def test_an_element_is_of_a_kind_when_every_name_has_one_other_name():
    byte, word = 8 << rows.BITS, 32 << rows.BITS
    kind = rows.Kind(np.array([byte + 1, byte + 2, byte + 1, rows.ZERO + 7]))
    like = lambda *line: bool(kind.like(np.array([line]))[0])  # noqa: E731
    assert like(byte + 5, byte + 6, byte + 5, rows.ZERO + 7)
    assert like(byte + 5, byte + 5, byte + 5, rows.ZERO + 7)  # what holds for any two numbers holds for equal ones
    assert not like(byte + 5, byte + 6, byte + 6, rows.ZERO + 7)
    assert not like(byte + 5, byte + 6, byte + 5, rows.ZERO + 8)
    assert not like(byte + 5, word + 6, byte + 5, rows.ZERO + 7)
    assert not like(byte + 5, rows.ZERO, byte + 5, rows.ZERO + 7)
