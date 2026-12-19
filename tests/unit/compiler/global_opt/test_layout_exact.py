"""Layout passes leave every value unchanged, every contraction recognizable, and add no permutation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.global_opt.layout import propagation
from merlin.compiler.normalize import normalize
from merlin.compiler.normalize.check import _arguments
from merlin.compiler.normalize.fusion import live_contractions
from merlin.verification import reference

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "frontend"


def _permutations(module):
    """How many operations only reorder a tensor, and the bytes they write."""
    found = [op for op in module.walk() if propagation._permutation(op) is not None]
    return len(found), sum(map(propagation._bytes_moved, found))


def _propagate(module, pointwise_only):
    return propagation.rewrite_module(module, pointwise_only=pointwise_only).requested


@pytest.mark.parametrize("name", ["fp32", "attention-int8"])
@pytest.mark.parametrize("pointwise_only", [False, True])
def test_layout_rewrites_are_exact(name, pointwise_only):
    bundle = open_bundle(FIXTURES / name)
    for program in prepare(bundle):
        normalized = normalize(program)
        arguments = normalized.bind(_arguments(bundle.path, program.name))
        module = ir.parse(normalized.text)
        assert _propagate(module, pointwise_only) > 0
        module.verify()
        assert live_contractions(ir.entry_function(module)) == live_contractions(ir.entry_function(normalized.module))
        # A rewrite is kept only where a permutation disappears, so neither their number nor their bytes grow.
        assert all(after <= before for after, before in zip(_permutations(module), _permutations(normalized.module)))
        before = reference.evaluate(reference.parse(normalized.text), arguments)
        after = reference.evaluate(reference.parse(ir.print_generic(module)), arguments)
        assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


# An i8 x i8 -> i32 product whose result is transposed.
TRANSPOSED_PRODUCT = """\
func.func @forward(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>) -> tensor<6x4xi32> {
  %zero = arith.constant 0 : i32
  %init = tensor.splat %zero : tensor<4x6xi32>
  %m = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>,
                                        affine_map<(d0, d1, d2) -> (d0, d1)>],
                       iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<4x8xi8>, tensor<8x6xi8>) outs(%init : tensor<4x6xi32>) {
  ^bb0(%l: i8, %r: i8, %acc: i32):
    %le = arith.extsi %l : i8 to i32
    %re = arith.extsi %r : i8 to i32
    %p = arith.muli %le, %re : i32
    %s = arith.addi %acc, %p : i32
    linalg.yield %s : i32
  } -> tensor<4x6xi32>
  %t_init = tensor.empty() : tensor<6x4xi32>
  %t = linalg.transpose ins(%m : tensor<4x6xi32>) outs(%t_init : tensor<6x4xi32>) permutation = [1, 0]
  func.return %t : tensor<6x4xi32>
}"""


def test_a_permutation_beside_a_contraction_is_not_folded_into_it():
    # The rule and its cost heuristic: merlin.compiler.normalize.fusion.contraction.
    module = ir.parse(TRANSPOSED_PRODUCT)
    assert live_contractions(ir.entry_function(module)) == {None: 1}
    _propagate(module, False)
    module.verify()
    assert live_contractions(ir.entry_function(module)) == {None: 1}
