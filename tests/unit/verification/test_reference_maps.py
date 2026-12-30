import numpy as np
import pytest

from merlin.verification.reference import evaluate, parse


@pytest.mark.parametrize("shape,access,iterators,result,expected", [
    ((4, 4), "(d0, d0)", '"parallel"', "4", lambda x: np.diagonal(x)),
    ((4, 3, 4), "(d1, d0, d1)", '"parallel", "parallel"', "3x4", lambda x: np.diagonal(x, axis1=0, axis2=2)),
], ids=["diagonal", "batched"])
def test_an_input_map_may_name_one_dimension_twice(shape, access, iterators, result, expected):
    rank = iterators.count("parallel")
    dims = ", ".join(f"d{axis}" for axis in range(rank))
    source = "x".join(map(str, shape))
    module = parse(f"""func.func @forward(%x: tensor<{source}xi8>) -> tensor<{result}xi8> {{
      %e = tensor.empty() : tensor<{result}xi8>
      %r = linalg.generic {{indexing_maps = [affine_map<({dims}) -> {access}>, affine_map<({dims}) -> ({dims})>],
          iterator_types = [{iterators}]}} ins(%x : tensor<{source}xi8>) outs(%e : tensor<{result}xi8>) {{
      ^bb0(%a: i8, %o: i8):
        linalg.yield %a : i8
      }} -> tensor<{result}xi8>
      return %r : tensor<{result}xi8>
    }}""")
    x = np.arange(np.prod(shape), dtype=np.int8).reshape(shape)
    np.testing.assert_array_equal(evaluate(module, [x])[0], expected(x))
