"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<4x3x3x3xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<2x4xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<i64>, tensor<1x3x6x6xf32>, tensor<1x16xi1>) -> tensor<1x2xf32>}> ({
  ^bb0(%0: tensor<4x3x3x3xf32>, %1: tensor<4xf32>, %2: tensor<4xf32>, %3: tensor<4xf32>, %4: tensor<4xf32>, %5: tensor<4xf32>, %6: tensor<4x4xf32>, %7: tensor<4xf32>, %8: tensor<2x4xf32>, %9: tensor<2xf32>, %10: tensor<4xf32>, %11: tensor<4xf32>, %12: tensor<i64>, %13: tensor<1x3x6x6xf32>, %14: tensor<1x16xi1>):
    %15 = "tensor.empty"() {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : () -> tensor<3x3x3x1x4x4xf32>
    %16 = "linalg.generic"(%13, %15) <{indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d3, d0, (d4 + d1), (d5 + d2))>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%17: f32, %18: f32):
      "linalg.yield"(%17) : (f32) -> ()
    }) {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<1x3x6x6xf32>, tensor<3x3x3x1x4x4xf32>) -> tensor<3x3x3x1x4x4xf32>
    %19 = "tensor.collapse_shape"(%16) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64, 4 : i64, 5 : i64]]}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<3x3x3x1x4x4xf32>) -> tensor<432xf32>
    %20 = "tensor.expand_shape"(%19) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 27, 16>}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<432xf32>) -> tensor<27x16xf32>
    %21 = "tensor.collapse_shape"(%0) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<4x3x3x3xf32>) -> tensor<108xf32>
    %22 = "tensor.expand_shape"(%21) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 4, 27>}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<108xf32>) -> tensor<4x27xf32>
    %23 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : () -> f32
    %24 = "tensor.splat"(%23) {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (f32) -> tensor<4x16xf32>
    %25 = "linalg.matmul"(%22, %20, %24) <{operandSegmentSizes = array<i32: 2, 1>, indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]}> ({
    ^bb0(%26: f32, %27: f32, %28: f32):
      %29 = "arith.mulf"(%26, %27) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %30 = "arith.addf"(%29, %28) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%30) : (f32) -> ()
    }) {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<4x27xf32>, tensor<27x16xf32>, tensor<4x16xf32>) -> tensor<4x16xf32>
    %31 = "tensor.collapse_shape"(%25) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<4x16xf32>) -> tensor<64xf32>
    %32 = "tensor.expand_shape"(%31) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 4, 1, 4, 4>}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<64xf32>) -> tensor<4x1x4x4xf32>
    %33 = "tensor.collapse_shape"(%32) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<4x1x4x4xf32>) -> tensor<64xf32>
    %34 = "tensor.expand_shape"(%33) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 4, 4, 4>}> {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<64xf32>) -> tensor<1x4x4x4xf32>
    %35 = "tensor.empty"() {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : () -> tensor<1x4x4x4xf32>
    %36 = "linalg.generic"(%34, %1, %35) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%37: f32, %38: f32, %39: f32):
      %40 = "arith.addf"(%37, %38) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%40) : (f32) -> ()
    }) {prov.region_id = "conv_0", prov.family = "contraction", prov.conv_path = "im2col_matmul", prov._pattern_hint = "convolution_im2col_matmul", prov.op = "convolution_im2col_matmul", prov.aten = "aten.convolution.default", prov.orig_dtype = "float32", prov.module = "conv", prov.fqn = "conv"} : (tensor<1x4x4x4xf32>, tensor<4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %41 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<1x4x4x4xf32>
    %42 = "linalg.generic"(%36, %10, %41) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%43: f32, %44: f32, %45: f32):
      %46 = "arith.subf"(%43, %44) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%46) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<1x4x4x4xf32>, tensor<4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %47 = "arith.constant"() <{value = 1.000000e-05 : f32}> {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> f32
    %48 = "tensor.splat"(%47) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (f32) -> tensor<4xf32>
    %49 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<4xf32>
    %50 = "linalg.generic"(%11, %48, %49) <{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%51: f32, %52: f32, %53: f32):
      %54 = "arith.addf"(%51, %52) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%54) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %55 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<4xf32>
    %56 = "linalg.generic"(%50, %55) <{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%57: f32, %58: f32):
      %59 = "math.rsqrt"(%57) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%59) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %60 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<1x4x4x4xf32>
    %61 = "linalg.generic"(%42, %56, %60) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%62: f32, %63: f32, %64: f32):
      %65 = "arith.mulf"(%62, %63) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%65) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<1x4x4x4xf32>, tensor<4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %66 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<1x4x4x4xf32>
    %67 = "linalg.generic"(%61, %2, %66) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%68: f32, %69: f32, %70: f32):
      %71 = "arith.mulf"(%68, %69) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%71) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<1x4x4x4xf32>, tensor<4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %72 = "tensor.empty"() {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : () -> tensor<1x4x4x4xf32>
    %73 = "linalg.generic"(%67, %3, %72) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%74: f32, %75: f32, %76: f32):
      %77 = "arith.addf"(%74, %75) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%77) : (f32) -> ()
    }) {prov.region_id = "batch_norm_0", prov.family = "normalization", prov._pattern_hint = "batch_norm", prov.op = "batch_norm", prov.aten = "aten._native_batch_norm_legit_no_training.default", prov.orig_dtype = "float32", prov.module = "bn", prov.fqn = "bn"} : (tensor<1x4x4x4xf32>, tensor<4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %78 = "tensor.empty"() {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : () -> tensor<1x4x4x4xf32>
    %79 = "linalg.generic"(%73, %78) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%80: f32, %81: f32):
      %82 = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %83 = "arith.cmpf"(%80, %82) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %84 = "arith.select"(%83, %82, %80) : (i1, f32, f32) -> f32
      "linalg.yield"(%84) : (f32) -> ()
    }) {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %85 = "tensor.collapse_shape"(%79) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>) -> tensor<64xf32>
    %86 = "tensor.expand_shape"(%85) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 4, 16>}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<64xf32>) -> tensor<1x4x16xf32>
    %87 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %88 = "linalg.transpose"(%86, %87) <{permutation = array<i64: 0, 2, 1>}> ({
    ^bb0(%89: f32, %90: f32):
      "linalg.yield"(%89) : (f32) -> ()
    }) {prov.region_id = "permute_0", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x4x16xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %91 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %92 = "tensor.splat"(%91) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %93 = "linalg.reduce"(%88, %92) <{dimensions = array<i64: 2>}> ({
    ^bb0(%94: f32, %95: f32):
      %96 = "arith.addf"(%94, %95) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%96) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %97 = "arith.constant"() <{value = 4.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %98 = "tensor.splat"(%97) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %99 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16xf32>
    %100 = "linalg.generic"(%93, %98, %99) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%101: f32, %102: f32, %103: f32):
      %104 = "arith.divf"(%101, %102) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%104) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %105 = "tensor.collapse_shape"(%100) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>) -> tensor<16xf32>
    %106 = "tensor.expand_shape"(%105) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<16xf32>) -> tensor<1x16x1xf32>
    %107 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %108 = "linalg.generic"(%88, %106, %107) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%109: f32, %110: f32, %111: f32):
      %112 = "arith.subf"(%109, %110) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%112) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x1xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %113 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %114 = "linalg.generic"(%108, %108, %113) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%115: f32, %116: f32, %117: f32):
      %118 = "arith.mulf"(%115, %116) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%118) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %119 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %120 = "tensor.splat"(%119) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %121 = "linalg.reduce"(%114, %120) <{dimensions = array<i64: 2>}> ({
    ^bb0(%122: f32, %123: f32):
      %124 = "arith.addf"(%122, %123) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%124) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %125 = "arith.constant"() <{value = 4.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %126 = "tensor.splat"(%125) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %127 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16xf32>
    %128 = "linalg.generic"(%121, %126, %127) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%129: f32, %130: f32, %131: f32):
      %132 = "arith.divf"(%129, %130) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%132) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %133 = "tensor.collapse_shape"(%128) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>) -> tensor<16xf32>
    %134 = "tensor.expand_shape"(%133) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<16xf32>) -> tensor<1x16x1xf32>
    %135 = "arith.constant"() <{value = 1.000000e-05 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %136 = "tensor.splat"(%135) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16x1xf32>
    %137 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x1xf32>
    %138 = "linalg.generic"(%134, %136, %137) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%139: f32, %140: f32, %141: f32):
      %142 = "arith.addf"(%139, %140) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%142) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x1xf32>, tensor<1x16x1xf32>, tensor<1x16x1xf32>) -> tensor<1x16x1xf32>
    %143 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x1xf32>
    %144 = "linalg.generic"(%138, %143) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%145: f32, %146: f32):
      %147 = "math.rsqrt"(%145) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%147) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x1xf32>, tensor<1x16x1xf32>) -> tensor<1x16x1xf32>
    %148 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %149 = "linalg.generic"(%108, %144, %148) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%150: f32, %151: f32, %152: f32):
      %153 = "arith.mulf"(%150, %151) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%153) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x1xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %154 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %155 = "linalg.generic"(%149, %4, %154) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%156: f32, %157: f32, %158: f32):
      %159 = "arith.mulf"(%156, %157) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%159) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %160 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %161 = "linalg.generic"(%155, %5, %160) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%162: f32, %163: f32, %164: f32):
      %165 = "arith.addf"(%162, %163) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%165) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %166 = "tensor.collapse_shape"(%14) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "unsqueeze_0", prov._pattern_hint = "unsqueeze", prov.op = "unsqueeze", prov.family = "layout", prov.aten = "aten.unsqueeze.default", prov.orig_dtype = "bool"} : (tensor<1x16xi1>) -> tensor<16xi1>
    %167 = "tensor.expand_shape"(%166) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "unsqueeze_0", prov._pattern_hint = "unsqueeze", prov.op = "unsqueeze", prov.family = "layout", prov.aten = "aten.unsqueeze.default", prov.orig_dtype = "bool"} : (tensor<16xi1>) -> tensor<1x16x1xi1>
    %168 = "tensor.collapse_shape"(%161) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<1x16x4xf32>) -> tensor<64xf32>
    %169 = "tensor.expand_shape"(%168) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 4>}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<64xf32>) -> tensor<16x4xf32>
    %170 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : () -> tensor<4x4xf32>
    %171 = "linalg.transpose"(%6, %170) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%172: f32, %173: f32):
      "linalg.yield"(%172) : (f32) -> ()
    }) {prov.region_id = "permute_1", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %174 = "tensor.empty"() {prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : () -> tensor<16x4xf32>
    %175 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.module = "fc"} : () -> f32
    %176 = "linalg.fill"(%175, %174) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%177: f32, %178: f32):
      "linalg.yield"(%177) : (f32) -> ()
    }) {prov.op = "fill", prov.family = "fill", prov.module = "fc"} : (f32, tensor<16x4xf32>) -> tensor<16x4xf32>
    %179 = "linalg.matmul"(%169, %171, %176) <{operandSegmentSizes = array<i32: 2, 1>, indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]}> ({
    ^bb0(%180: f32, %181: f32, %182: f32):
      %183 = "arith.mulf"(%180, %181) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %184 = "arith.addf"(%183, %182) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%184) : (f32) -> ()
    }) {prov.region_id = "matmul_0", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<16x4xf32>, tensor<4x4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %185 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : () -> tensor<16x4xf32>
    %186 = "linalg.generic"(%179, %7, %185) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%187: f32, %188: f32, %189: f32):
      %190 = "arith.addf"(%187, %188) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%190) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<16x4xf32>, tensor<4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %191 = "tensor.collapse_shape"(%186) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<16x4xf32>) -> tensor<64xf32>
    %192 = "tensor.expand_shape"(%191) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 4>}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "fc", prov.fqn = "fc"} : (tensor<64xf32>) -> tensor<1x16x4xf32>
    %193 = "tensor.empty"() {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %194 = "linalg.generic"(%167, %192, %161, %193) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%195: i1, %196: f32, %197: f32, %198: f32):
      %199 = "arith.select"(%195, %196, %197) : (i1, f32, f32) -> f32
      "linalg.yield"(%199) : (f32) -> ()
    }) {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : (tensor<1x16x1xi1>, tensor<1x16x4xf32>, tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %200 = "tensor.empty"() {prov.region_id = "gelu_0", prov._pattern_hint = "gelu", prov.op = "gelu", prov.family = "elementwise", prov.aten = "aten.gelu.default", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %201 = "linalg.generic"(%194, %200) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%202: f32, %203: f32):
      %204 = "arith.constant"() <{value = 5.000000e-01 : f32}> : () -> f32
      %205 = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %206 = "arith.constant"() <{value = 0.707106769 : f32}> : () -> f32
      %207 = "arith.mulf"(%202, %206) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %208 = "math.erf"(%207) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %209 = "arith.addf"(%205, %208) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %210 = "arith.mulf"(%204, %202) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %211 = "arith.mulf"(%210, %209) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%211) : (f32) -> ()
    }) {prov.region_id = "gelu_0", prov._pattern_hint = "gelu", prov.op = "gelu", prov.family = "elementwise", prov.aten = "aten.gelu.default", prov.orig_dtype = "float32"} : (tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %212 = "tensor.collapse_shape"(%201) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<1x16x4xf32>) -> tensor<64xf32>
    %213 = "tensor.expand_shape"(%212) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 4>}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<64xf32>) -> tensor<16x4xf32>
    %214 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : () -> tensor<4x2xf32>
    %215 = "linalg.transpose"(%8, %214) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%216: f32, %217: f32):
      "linalg.yield"(%216) : (f32) -> ()
    }) {prov.region_id = "permute_2", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
    %218 = "tensor.empty"() {prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : () -> tensor<16x2xf32>
    %219 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.module = "head"} : () -> f32
    %220 = "linalg.fill"(%219, %218) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%221: f32, %222: f32):
      "linalg.yield"(%221) : (f32) -> ()
    }) {prov.op = "fill", prov.family = "fill", prov.module = "head"} : (f32, tensor<16x2xf32>) -> tensor<16x2xf32>
    %223 = "linalg.matmul"(%213, %215, %220) <{operandSegmentSizes = array<i32: 2, 1>, indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]}> ({
    ^bb0(%224: f32, %225: f32, %226: f32):
      %227 = "arith.mulf"(%224, %225) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %228 = "arith.addf"(%227, %226) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%228) : (f32) -> ()
    }) {prov.region_id = "matmul_1", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<16x4xf32>, tensor<4x2xf32>, tensor<16x2xf32>) -> tensor<16x2xf32>
    %229 = "tensor.empty"() {prov.region_id = "add_1", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : () -> tensor<16x2xf32>
    %230 = "linalg.generic"(%223, %9, %229) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%231: f32, %232: f32, %233: f32):
      %234 = "arith.addf"(%231, %232) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%234) : (f32) -> ()
    }) {prov.region_id = "add_1", prov._pattern_hint = "addmm", prov.op = "addmm", prov.family = "contraction", prov.aten = "aten.addmm.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<16x2xf32>, tensor<2xf32>, tensor<16x2xf32>) -> tensor<16x2xf32>
    %235 = "tensor.collapse_shape"(%230) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<16x2xf32>) -> tensor<32xf32>
    %236 = "tensor.expand_shape"(%235) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 2>}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32", prov.module = "head", prov.fqn = "head"} : (tensor<32xf32>) -> tensor<1x16x2xf32>
    %237 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> f32
    %238 = "tensor.splat"(%237) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2xf32>
    %239 = "linalg.reduce"(%236, %238) <{dimensions = array<i64: 1>}> ({
    ^bb0(%240: f32, %241: f32):
      %242 = "arith.addf"(%240, %241) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%242) : (f32) -> ()
    }) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (tensor<1x16x2xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
    %243 = "arith.constant"() <{value = 1.600000e+01 : f32}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> f32
    %244 = "tensor.splat"(%243) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2xf32>
    %245 = "tensor.empty"() {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> tensor<1x2xf32>
    %246 = "linalg.generic"(%239, %244, %245) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%247: f32, %248: f32, %249: f32):
      %250 = "arith.divf"(%247, %248) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%250) : (f32) -> ()
    }) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
    "func.return"(%246) : (tensor<1x2xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()