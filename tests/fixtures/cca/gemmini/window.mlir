builtin.module attributes {prov.level = "linalg-on-tensors"} {
  func.func @forward(%0: tensor<1x14x14x16xi8> {prov.arg_name = "inputs_0", prov.arg_kind = "input"}, %1: tensor<144x16xi8> {prov.arg_name = "inputs_1", prov.arg_kind = "input"}) -> tensor<196x16xi8> {
    %2 = func.call @__merlin_dispatch_1(%0, %1) : (tensor<1x14x14x16xi8>, tensor<144x16xi8>) -> tensor<196x16xi8>
    func.return %2 : tensor<196x16xi8>
  }
  func.func private @__merlin_dispatch_1(%0: tensor<1x14x14x16xi8>, %1: tensor<144x16xi8>) -> tensor<196x16xi8> attributes {merlin.placement = {unit = "gemmini", mapping = "matmul", sites = ["conv_1"], resident = array<i64>, resident_results = array<i64>, prov.original_sites = ["clamp", "conv2d", "permute_2", "reshape_1", "to_2"], schedule = "direct_convolution", window = {kernel = array<i64: 3, 3>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>, padding = array<i64: 1, 1, 1, 1>, output_layout = "positions_filters"}}} {
    %2 = arith.constant 0 : i8
    %3 = tensor.splat %2 : tensor<1x16x16x16xi8>
    %4 = tensor.insert_slice %0 into %3[0, 1, 1, 0] [1, 14, 14, 16] [1, 1, 1, 1] : tensor<1x14x14x16xi8> into tensor<1x16x16x16xi8>
    %5 = tensor.expand_shape %1 [[0 : i64, 1 : i64, 2 : i64], [3 : i64]] output_shape [3, 3, 16, 16] : tensor<144x16xi8> into tensor<3x3x16x16xi8>
    %6 = arith.constant 0 : i32
    %7 = tensor.splat %6 : tensor<1x14x14x16xi32>
    %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, (d1 + d4), (d2 + d5), d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%4, %5 : tensor<1x16x16x16xi8>, tensor<3x3x16x16xi8>) outs(%7 : tensor<1x14x14x16xi32>) {
    ^bb0(%9: i8, %10: i8, %11: i32):
      %12 = arith.extsi %9 : i8 to i32
      %13 = arith.extsi %10 : i8 to i32
      %14 = arith.muli %12, %13 : i32
      %15 = arith.addi %14, %11 : i32
      linalg.yield %15 : i32
    } -> tensor<1x14x14x16xi32>
    %16 = tensor.collapse_shape %8 [[0 : i64, 1 : i64, 2 : i64], [3 : i64]] : tensor<1x14x14x16xi32> into tensor<196x16xi32>
    %17 = tensor.empty() : tensor<196x16xi8>
    %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<196x16xi32>) outs(%17 : tensor<196x16xi8>) {
    ^bb0(%19: i32, %20: i8):
      %21 = arith.constant 1.000000e+00 : f32
      %22 = arith.constant -1.280000e+02 : f32
      %23 = arith.constant 1.270000e+02 : f32
      %24 = arith.sitofp %19 : i32 to f32
      %25 = arith.mulf %24, %21 : f32
      %26 = math.roundeven %25 : f32
      %27 = arith.maximumf %26, %22 : f32
      %28 = arith.minimumf %27, %23 : f32
      %29 = arith.fptosi %28 : f32 to i8
      linalg.yield %29 : i8
    } -> tensor<196x16xi8>
    func.return %18 : tensor<196x16xi8>
  }
}
