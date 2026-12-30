from merlin.compiler.discovery.matrix_views import matrix_key
from merlin.compiler.frontend import ir


def test_repeated_quantized_views_require_equal_scale_and_kv_coordinates():
    module = ir.parse("""
module {
  func.func @forward(%kv: tensor<2x1x2x2xf32>, %scale: tensor<2x2xf32>) ->
      (tensor<2x2xi8>, tensor<2x2xi8>, tensor<2x2xi8>, tensor<2x2xi8>) {
    %init = tensor.empty() : tensor<2x2x2x2xi8>
    %quant = linalg.generic {
        indexing_maps = [affine_map<(g,h,k,n)->(g,0,k,n)>,
                         affine_map<(g,h,k,n)->(g,h)>,
                         affine_map<(g,h,k,n)->(g,h,k,n)>],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%kv, %scale : tensor<2x1x2x2xf32>, tensor<2x2xf32>)
        outs(%init : tensor<2x2x2x2xi8>) {
      ^bb0(%x: f32, %s: f32, %out: i8):
        %scaled = arith.mulf %x, %s : f32
        %rounded = math.roundeven %scaled : f32
        %code = arith.fptosi %rounded : f32 to i8
        linalg.yield %code : i8
      } -> tensor<2x2x2x2xi8>
    %s0 = tensor.extract_slice %quant[0,0,0,0][1,1,2,2][1,1,1,1] : tensor<2x2x2x2xi8> to tensor<1x1x2x2xi8>
    %s1 = tensor.extract_slice %quant[0,1,0,0][1,1,2,2][1,1,1,1] : tensor<2x2x2x2xi8> to tensor<1x1x2x2xi8>
    %s2 = tensor.extract_slice %quant[1,0,0,0][1,1,2,2][1,1,1,1] : tensor<2x2x2x2xi8> to tensor<1x1x2x2xi8>
    %s3 = tensor.extract_slice %quant[1,1,0,0][1,1,2,2][1,1,1,1] : tensor<2x2x2x2xi8> to tensor<1x1x2x2xi8>
    %a = tensor.collapse_shape %s0 [[0,1,2],[3]] : tensor<1x1x2x2xi8> into tensor<2x2xi8>
    %b = tensor.collapse_shape %s1 [[0,1,2],[3]] : tensor<1x1x2x2xi8> into tensor<2x2xi8>
    %c = tensor.collapse_shape %s2 [[0,1,2],[3]] : tensor<1x1x2x2xi8> into tensor<2x2xi8>
    %d = tensor.collapse_shape %s3 [[0,1,2],[3]] : tensor<1x1x2x2xi8> into tensor<2x2xi8>
    return %a, %b, %c, %d : tensor<2x2xi8>, tensor<2x2xi8>, tensor<2x2xi8>, tensor<2x2xi8>
  }
}
""")
    block = ir.entry_function(module).body.block
    module.verify()
    a, b, c, d = block.last_op.operands
    assert len({matrix_key(value) for value in (a, b, c, d)}) == 4

    # Change just the scale map, keeping the same scale array and arithmetic.
    text = ir.print_generic(module).replace("affine_map<(d0, d1, d2, d3) -> (d0, d1)>",
                                              "affine_map<(d0, d1, d2, d3) -> (d0, 0)>")
    shared = ir.parse(text)
    shared.verify()
    a, b, c, d = ir.entry_function(shared).body.block.last_op.operands
    assert matrix_key(a) == matrix_key(b)
    assert matrix_key(c) == matrix_key(d)
    assert matrix_key(a) != matrix_key(c)
