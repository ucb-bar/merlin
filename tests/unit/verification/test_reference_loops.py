import numpy as np

from merlin.verification import reference


def test_parallel_body_loop_uses_enclosing_tensor_and_returns_multiple_values():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
        %out = tensor.empty() : tensor<2xf32>
        %sum, %sum2 = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        } outs(%out, %out : tensor<2xf32>, tensor<2xf32>) {
        ^bb0(%unused: f32, %unused2: f32):
          %row = linalg.index 0 : index
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %end = arith.constant 3 : index
          %init = arith.constant 0.0 : f32
          %s, %s2 = scf.for %col = %zero to %end step %one
              iter_args(%total = %init, %square = %init) -> (f32, f32) {
            %value = tensor.extract %a[%row, %col] : tensor<2x3xf32>
            %product = arith.mulf %value, %value : f32
            %next = arith.addf %total, %value : f32
            %next2 = arith.addf %square, %product : f32
            scf.yield %next, %next2 : f32, f32
          }
          linalg.yield %s, %s2 : f32, f32
        } -> tensor<2xf32>, tensor<2xf32>
        func.return %sum, %sum2 : tensor<2xf32>, tensor<2xf32>
      }
    }""")
    values = np.array([[1, 2, 3], [-4, 0, 5]], dtype=np.float32)

    total, squared = reference.evaluate(module, [values])

    np.testing.assert_array_equal(total, [6, 1])
    np.testing.assert_array_equal(squared, [14, 41])


def test_a_named_product_is_as_wide_as_its_result():
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<2x3xi8>, %b: tensor<3x2xi8>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
        %r = linalg.matmul ins(%a, %b : tensor<2x3xi8>, tensor<3x2xi8>) outs(%c : tensor<2x2xi32>) -> tensor<2x2xi32>
        func.return %r : tensor<2x2xi32>
      }
    }""")
    a, b, c = np.full((2, 3), -128, np.int8), np.full((3, 2), 127, np.int8), np.full((2, 2), 5, np.int32)
    assert np.array_equal(reference.evaluate(module, [a, b, c])[0], np.full((2, 2), 3 * -128 * 127 + 5))


def test_repeated_element_names_match_each_type_and_give_the_same_words(monkeypatch):
    from xdsl.dialects import builtin as b

    make = [lambda: b.IntegerType(8), lambda: b.IntegerType(32), lambda: b.IntegerType(32, b.Signedness.SIGNED),
            lambda: b.IntegerType(32, b.Signedness.UNSIGNED), b.IndexType, b.BFloat16Type, b.Float32Type]
    for _ in range(2):
        assert [reference._elem(new()) for new in make] == ["i8", "i32", "si32", "ui32", "index", "bf16", "f32"]
        assert [reference._elem(b.TensorType(new(), [2])) for new in make[:2]] == ["i8", "i32"]

    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<4xi32>) -> tensor<4xf32> {
        %out = tensor.empty() : tensor<4xf32>
        %r = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]
        } ins(%a : tensor<4xi32>) outs(%out : tensor<4xf32>) {
        ^bb0(%x: i32, %unused: f32):
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %end = arith.constant 3 : index
          %s = scf.for %i = %zero to %end step %one iter_args(%total = %x) -> (i32) {
            %step = arith.index_cast %i : index to i32
            %big = arith.constant 1000000007 : i32
            %product = arith.muli %total, %big : i32
            %narrow = arith.trunci %product : i32 to i8
            %wide = arith.extui %narrow : i8 to i32
            %next = arith.addi %wide, %step : i32
            scf.yield %next : i32
          }
          %f = arith.sitofp %s : i32 to f32
          linalg.yield %f : f32
        } -> tensor<4xf32>
        func.return %r : tensor<4xf32>
      }
    }""")
    values = np.array([-1, 0, 7, 2**31 - 1], dtype=np.int32)
    repeated, = reference.evaluate(module, [values])
    monkeypatch.setattr(reference, "_element_name", str)
    printed, = reference.evaluate(module, [values])
    assert repeated.dtype == printed.dtype and repeated.tobytes() == printed.tobytes()
    assert len(set(repeated.tolist())) > 1


def test_an_unsigned_comparison_reads_negative_numbers_as_large_ones():
    module = reference.parse("""func.func @forward(%x: tensor<3xi32>) -> tensor<3xi1> {
      %zero = arith.constant dense<0> : tensor<3xi32>
      %r = arith.cmpi ugt, %x, %zero : tensor<3xi32>
      return %r : tensor<3xi1> }""")
    result, = reference.evaluate(module, [np.array([-5, 0, 5], np.int32)])
    assert result.tolist() == [True, False, True]
