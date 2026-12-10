#lhs = affine_map<(m, n, k) -> (m, k)>
#rhs = affine_map<(m, n, k) -> (k, n)>
#out = affine_map<(m, n, k) -> (m, n)>
func.func @main(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %x: tensor<16x16xi8>, %y: tensor<16x16xi8>) -> (tensor<16x16xf32>, tensor<16x16xi32>) {
  %zf = arith.constant 0.0 : f32
  %ef = tensor.empty() : tensor<16x16xf32>
  %ff = linalg.fill ins(%zf : f32) outs(%ef : tensor<16x16xf32>) -> tensor<16x16xf32>
  %rf = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%ff : tensor<16x16xf32>) -> tensor<16x16xf32>
  %zi = arith.constant 0 : i32
  %ei = tensor.empty() : tensor<16x16xi32>
  %fi = linalg.fill ins(%zi : i32) outs(%ei : tensor<16x16xi32>) -> tensor<16x16xi32>
  %ri = linalg.generic {indexing_maps = [#lhs, #rhs, #out], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x, %y : tensor<16x16xi8>, tensor<16x16xi8>) outs(%fi : tensor<16x16xi32>) {
  ^bb0(%p: i8, %q: i8, %acc: i32):
    %pe = arith.extsi %p : i8 to i32
    %qe = arith.extsi %q : i8 to i32
    %pm = arith.muli %pe, %qe : i32
    %s = arith.addi %acc, %pm : i32
    linalg.yield %s : i32
  } -> tensor<16x16xi32>
  return %rf, %ri : tensor<16x16xf32>, tensor<16x16xi32>
}
