import numpy as np
import pytest

from merlin.verification import reference

_REDUCTION = """
builtin.module {
  func.func @forward(%x: tensor<2xi32>, %a: tensor<i32>, %b: tensor<i32>) -> (tensor<i32>, tensor<i32>) {
    %first, %second = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>],
      iterator_types = ["reduction"]
    } ins(%x : tensor<2xi32>) outs(%a, %b : tensor<i32>, tensor<i32>) {
    ^bb0(%value: i32, %peak: i32, %lagged: i32):
      %next = arith.maxsi %value, %peak : i32
      BODY
      %other = arith.maxsi %lagged, %read : i32
      linalg.yield %next, %other : i32, i32
    } -> tensor<i32>, tensor<i32>
    func.return %first, %second : tensor<i32>, tensor<i32>
  }
}"""

_LOOP = """%zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %read = scf.for %i = %zero to %one step %one iter_args(%kept = %value) -> (i32) {
        scf.yield %peak : i32
      }"""


_OPERAND = """%none = arith.constant 0 : i32
      %read = arith.addi %peak, %none : i32"""


@pytest.mark.parametrize("body", [_OPERAND, _LOOP], ids=["operand", "nested"])
def test_reduction_that_reads_another_accumulator_runs_in_source_order(body):
    module = reference.parse(_REDUCTION.replace("BODY", body))
    zero = np.zeros((), np.int32)
    first, second = reference.evaluate(module, [np.array([2, 2], np.int32), zero, zero])
    # The second accumulator reads the first one step late, so it ends at 2 and not at its initial 0.
    assert (first.tolist(), second.tolist()) == (2, 2)


def test_truncation_to_i1_keeps_the_low_bit():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%x: tensor<4xi32>) -> tensor<4xi32> {
        %out = tensor.empty() : tensor<4xi32>
        %r = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        } ins(%x : tensor<4xi32>) outs(%out : tensor<4xi32>) {
        ^bb0(%value: i32, %unused: i32):
          %bit = arith.trunci %value : i32 to i1
          %wide = arith.extui %bit : i1 to i32
          linalg.yield %wide : i32
        } -> tensor<4xi32>
        func.return %r : tensor<4xi32>
      }
    }""")
    result, = reference.evaluate(module, [np.array([0, 1, 2, -1], np.int32)])
    assert result.tolist() == [0, 1, 0, 1]


def test_output_map_with_a_constant_result_keeps_an_axis_of_extent_one():
    source = """
    builtin.module {
      func.func @forward(%x: tensor<2x3xi32>, %sum: tensor<2xEXTENTxi32>) -> tensor<2xEXTENTxi32> {
        %r = linalg.generic {
          indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, 0)>],
          iterator_types = ["parallel", "reduction"]
        } ins(%x : tensor<2x3xi32>) outs(%sum : tensor<2xEXTENTxi32>) {
        ^bb0(%value: i32, %total: i32):
          %next = arith.addi %value, %total : i32
          linalg.yield %next : i32
        } -> tensor<2xEXTENTxi32>
        func.return %r : tensor<2xEXTENTxi32>
      }
    }"""
    x = np.arange(6, dtype=np.int32).reshape(2, 3)
    result, = reference.evaluate(reference.parse(source.replace("EXTENT", "1")), [x, np.array([[10], [20]], np.int32)])
    assert result.tolist() == [[13], [32]]
    with pytest.raises(reference.ReferenceError, match="needs an axis of extent one"):
        reference.evaluate(reference.parse(source.replace("EXTENT", "2")), [x, np.zeros((2, 2), np.int32)])
    # A constant other than zero names a cell that the axis does not have.
    for constant in ("1", "-1"):
        other = source.replace("EXTENT", "1").replace("(d0, 0)", f"(d0, {constant})")
        with pytest.raises(reference.ReferenceError, match="past its tensor"):
            reference.evaluate(reference.parse(other), [x, np.array([[10], [20]], np.int32)])
