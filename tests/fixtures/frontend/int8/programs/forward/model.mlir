"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<2xf32>, tensor<4x3x3x3xi8>, tensor<4x4xi8>, tensor<2x4xi8>, tensor<1x3x6x6xf32>, tensor<1x16xi1>) -> tensor<1x2xf32>}> ({
  ^bb0(%0: tensor<4xf32>, %1: tensor<4xf32>, %2: tensor<4xf32>, %3: tensor<4xf32>, %4: tensor<2xf32>, %5: tensor<4xf32>, %6: tensor<4xf32>, %7: tensor<2xf32>, %8: tensor<4x3x3x3xi8>, %9: tensor<4x4xi8>, %10: tensor<2x4xi8>, %11: tensor<1x3x6x6xf32>, %12: tensor<1x16xi1>):
    %13 = "arith.constant"() <{value = 0.0247041825 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %14 = "tensor.splat"(%13) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %15 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %16 = "tensor.splat"(%15) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %17 = "quant_ext.quantize_per_tensor"(%11, %14, %16) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_0", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 0 : i64} : (tensor<1x3x6x6xf32>, tensor<f32>, tensor<i64>) -> tensor<1x3x6x6xi8>
    %18 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_0", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %19 = "tensor.extract_slice"(%18) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_1", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %20 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %21 = "linalg.transpose"(%19, %20) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%22: i8, %23: i8):
      "linalg.yield"(%22) : (i8) -> ()
    }) {prov.region_id = "permute_0", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %24 = "tensor.collapse_shape"(%21) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %25 = "tensor.expand_shape"(%24) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %26 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_2", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %27 = "tensor.extract_slice"(%26) <{static_offsets = array<i64: 0, 0, 0, 1>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_3", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %28 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %29 = "linalg.transpose"(%27, %28) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%30: i8, %31: i8):
      "linalg.yield"(%30) : (i8) -> ()
    }) {prov.region_id = "permute_1", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %32 = "tensor.collapse_shape"(%29) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %33 = "tensor.expand_shape"(%32) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %34 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_4", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %35 = "tensor.extract_slice"(%34) <{static_offsets = array<i64: 0, 0, 0, 2>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_5", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %36 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %37 = "linalg.transpose"(%35, %36) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%38: i8, %39: i8):
      "linalg.yield"(%38) : (i8) -> ()
    }) {prov.region_id = "permute_2", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %40 = "tensor.collapse_shape"(%37) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %41 = "tensor.expand_shape"(%40) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %42 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 1, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_6", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %43 = "tensor.extract_slice"(%42) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_7", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %44 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %45 = "linalg.transpose"(%43, %44) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%46: i8, %47: i8):
      "linalg.yield"(%46) : (i8) -> ()
    }) {prov.region_id = "permute_3", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %48 = "tensor.collapse_shape"(%45) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %49 = "tensor.expand_shape"(%48) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %50 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 1, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_8", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %51 = "tensor.extract_slice"(%50) <{static_offsets = array<i64: 0, 0, 0, 1>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_9", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %52 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %53 = "linalg.transpose"(%51, %52) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%54: i8, %55: i8):
      "linalg.yield"(%54) : (i8) -> ()
    }) {prov.region_id = "permute_4", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %56 = "tensor.collapse_shape"(%53) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %57 = "tensor.expand_shape"(%56) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %58 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 1, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_10", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %59 = "tensor.extract_slice"(%58) <{static_offsets = array<i64: 0, 0, 0, 2>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_11", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %60 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %61 = "linalg.transpose"(%59, %60) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%62: i8, %63: i8):
      "linalg.yield"(%62) : (i8) -> ()
    }) {prov.region_id = "permute_5", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %64 = "tensor.collapse_shape"(%61) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_5", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %65 = "tensor.expand_shape"(%64) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_5", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %66 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 2, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_12", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %67 = "tensor.extract_slice"(%66) <{static_offsets = array<i64: 0, 0, 0, 0>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_13", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %68 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %69 = "linalg.transpose"(%67, %68) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%70: i8, %71: i8):
      "linalg.yield"(%70) : (i8) -> ()
    }) {prov.region_id = "permute_6", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %72 = "tensor.collapse_shape"(%69) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_6", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %73 = "tensor.expand_shape"(%72) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_6", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %74 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 2, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_14", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %75 = "tensor.extract_slice"(%74) <{static_offsets = array<i64: 0, 0, 0, 1>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_15", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %76 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %77 = "linalg.transpose"(%75, %76) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%78: i8, %79: i8):
      "linalg.yield"(%78) : (i8) -> ()
    }) {prov.region_id = "permute_7", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %80 = "tensor.collapse_shape"(%77) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_7", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %81 = "tensor.expand_shape"(%80) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_7", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %82 = "tensor.extract_slice"(%17) <{static_offsets = array<i64: 0, 0, 2, 0>, static_sizes = array<i64: 1, 3, 4, 6>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_16", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x6x6xi8>) -> tensor<1x3x4x6xi8>
    %83 = "tensor.extract_slice"(%82) <{static_offsets = array<i64: 0, 0, 0, 2>, static_sizes = array<i64: 1, 3, 4, 4>, static_strides = array<i64: 1, 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_17", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.aten = "aten.slice.Tensor", prov.orig_dtype = "int8"} : (tensor<1x3x4x6xi8>) -> tensor<1x3x4x4xi8>
    %84 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<1x4x4x3xi8>
    %85 = "linalg.transpose"(%83, %84) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%86: i8, %87: i8):
      "linalg.yield"(%86) : (i8) -> ()
    }) {prov.region_id = "permute_8", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<1x3x4x4xi8>, tensor<1x4x4x3xi8>) -> tensor<1x4x4x3xi8>
    %88 = "tensor.collapse_shape"(%85) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_8", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x4x4x3xi8>) -> tensor<48xi8>
    %89 = "tensor.expand_shape"(%88) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 3>}> {prov.region_id = "view_8", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<48xi8>) -> tensor<16x3xi8>
    %90 = "tensor.concat"(%25, %33, %41, %49, %57, %65, %73, %81, %89) <{dim = 1 : i64}> {prov.region_id = "cat_0", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int8"} : (tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>, tensor<16x3xi8>) -> tensor<16x27xi8>
    %91 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<4x3x3x3xi8>
    %92 = "linalg.transpose"(%8, %91) <{permutation = array<i64: 0, 2, 3, 1>}> ({
    ^bb0(%93: i8, %94: i8):
      "linalg.yield"(%93) : (i8) -> ()
    }) {prov.region_id = "permute_9", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<4x3x3x3xi8>, tensor<4x3x3x3xi8>) -> tensor<4x3x3x3xi8>
    %95 = "tensor.collapse_shape"(%92) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_9", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<4x3x3x3xi8>) -> tensor<108xi8>
    %96 = "tensor.expand_shape"(%95) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 4, 27>}> {prov.region_id = "view_9", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<108xi8>) -> tensor<4x27xi8>
    %97 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<27x4xi8>
    %98 = "linalg.transpose"(%96, %97) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%99: i8, %100: i8):
      "linalg.yield"(%99) : (i8) -> ()
    }) {prov.region_id = "permute_10", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<4x27xi8>, tensor<27x4xi8>) -> tensor<27x4xi8>
    %101 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %102 = "tensor.splat"(%101) {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<16x4xi32>
    %103 = "linalg.generic"(%90, %98, %102) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%104: i8, %105: i8, %106: i32):
      %107 = "arith.extsi"(%104) : (i8) -> i32
      %108 = "arith.extsi"(%105) : (i8) -> i32
      %109 = "arith.muli"(%107, %108) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %110 = "arith.addi"(%106, %109) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%110) : (i32) -> ()
    }) {prov.region_id = "matmul_0", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<16x27xi8>, tensor<27x4xi8>, tensor<16x4xi32>) -> tensor<16x4xi32>
    %111 = "tensor.empty"() {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %112 = "linalg.generic"(%103, %111) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%113: i32, %114: f32):
      %115 = "arith.sitofp"(%113) : (i32) -> f32
      "linalg.yield"(%115) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<16x4xi32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %116 = "arith.constant"() <{value = 0.0247041825 : f32}> {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %117 = "tensor.splat"(%116) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<16x4xf32>
    %118 = "tensor.empty"() {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %119 = "linalg.generic"(%112, %117, %118) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%120: f32, %121: f32, %122: f32):
      %123 = "arith.mulf"(%120, %121) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%123) : (f32) -> ()
    }) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x4xf32>, tensor<16x4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %124 = "tensor.empty"() {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %125 = "linalg.generic"(%119, %5, %124) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%126: f32, %127: f32, %128: f32):
      %129 = "arith.mulf"(%126, %127) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%129) : (f32) -> ()
    }) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x4xf32>, tensor<4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %130 = "tensor.collapse_shape"(%125) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_10", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<16x4xf32>) -> tensor<64xf32>
    %131 = "tensor.expand_shape"(%130) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 4, 4, 4>}> {prov.region_id = "view_10", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<64xf32>) -> tensor<1x4x4x4xf32>
    %132 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x4x4x4xf32>
    %133 = "linalg.transpose"(%131, %132) <{permutation = array<i64: 0, 3, 1, 2>}> ({
    ^bb0(%134: f32, %135: f32):
      "linalg.yield"(%134) : (f32) -> ()
    }) {prov.region_id = "permute_11", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %136 = "tensor.expand_shape"(%0) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 4, 1, 1>}> {prov.region_id = "view_11", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<4xf32>) -> tensor<1x4x1x1xf32>
    %137 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x4x4x4xf32>
    %138 = "linalg.generic"(%133, %136, %137) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%139: f32, %140: f32, %141: f32):
      %142 = "arith.addf"(%139, %140) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%142) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>, tensor<1x4x1x1xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %143 = "tensor.empty"() {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : () -> tensor<1x4x4x4xf32>
    %144 = "linalg.generic"(%138, %143) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%145: f32, %146: f32):
      %147 = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %148 = "arith.cmpf"(%145, %147) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %149 = "arith.select"(%148, %147, %145) : (i1, f32, f32) -> f32
      "linalg.yield"(%149) : (f32) -> ()
    }) {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
    %150 = "tensor.collapse_shape"(%144) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_12", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x4x4x4xf32>) -> tensor<64xf32>
    %151 = "tensor.expand_shape"(%150) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 4, 16>}> {prov.region_id = "view_12", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<64xf32>) -> tensor<1x4x16xf32>
    %152 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %153 = "linalg.transpose"(%151, %152) <{permutation = array<i64: 0, 2, 1>}> ({
    ^bb0(%154: f32, %155: f32):
      "linalg.yield"(%154) : (f32) -> ()
    }) {prov.region_id = "permute_12", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x4x16xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %156 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %157 = "tensor.splat"(%156) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %158 = "linalg.reduce"(%153, %157) <{dimensions = array<i64: 2>}> ({
    ^bb0(%159: f32, %160: f32):
      %161 = "arith.addf"(%159, %160) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%161) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %162 = "arith.constant"() <{value = 4.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %163 = "tensor.splat"(%162) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %164 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16xf32>
    %165 = "linalg.generic"(%158, %163, %164) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%166: f32, %167: f32, %168: f32):
      %169 = "arith.divf"(%166, %167) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%169) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %170 = "tensor.collapse_shape"(%165) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>) -> tensor<16xf32>
    %171 = "tensor.expand_shape"(%170) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<16xf32>) -> tensor<1x16x1xf32>
    %172 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %173 = "linalg.generic"(%153, %171, %172) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%174: f32, %175: f32, %176: f32):
      %177 = "arith.subf"(%174, %175) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%177) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x1xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %178 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %179 = "linalg.generic"(%173, %173, %178) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%180: f32, %181: f32, %182: f32):
      %183 = "arith.mulf"(%180, %181) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%183) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %184 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %185 = "tensor.splat"(%184) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %186 = "linalg.reduce"(%179, %185) <{dimensions = array<i64: 2>}> ({
    ^bb0(%187: f32, %188: f32):
      %189 = "arith.addf"(%187, %188) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%189) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %190 = "arith.constant"() <{value = 4.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %191 = "tensor.splat"(%190) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16xf32>
    %192 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16xf32>
    %193 = "linalg.generic"(%186, %191, %192) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%194: f32, %195: f32, %196: f32):
      %197 = "arith.divf"(%194, %195) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%197) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>) -> tensor<1x16xf32>
    %198 = "tensor.collapse_shape"(%193) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16xf32>) -> tensor<16xf32>
    %199 = "tensor.expand_shape"(%198) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<16xf32>) -> tensor<1x16x1xf32>
    %200 = "arith.constant"() <{value = 1.000000e-05 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %201 = "tensor.splat"(%200) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x16x1xf32>
    %202 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x1xf32>
    %203 = "linalg.generic"(%199, %201, %202) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%204: f32, %205: f32, %206: f32):
      %207 = "arith.addf"(%204, %205) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%207) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x1xf32>, tensor<1x16x1xf32>, tensor<1x16x1xf32>) -> tensor<1x16x1xf32>
    %208 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x1xf32>
    %209 = "linalg.generic"(%203, %208) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%210: f32, %211: f32):
      %212 = "math.rsqrt"(%210) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%212) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x1xf32>, tensor<1x16x1xf32>) -> tensor<1x16x1xf32>
    %213 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %214 = "linalg.generic"(%173, %209, %213) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%215: f32, %216: f32, %217: f32):
      %218 = "arith.mulf"(%215, %216) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%218) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<1x16x1xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %219 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %220 = "linalg.generic"(%214, %1, %219) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%221: f32, %222: f32, %223: f32):
      %224 = "arith.mulf"(%221, %222) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%224) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %225 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x16x4xf32>
    %226 = "linalg.generic"(%220, %2, %225) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%227: f32, %228: f32, %229: f32):
      %230 = "arith.addf"(%227, %228) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%230) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x16x4xf32>, tensor<4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %231 = "arith.constant"() <{value = 0.0135714617 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %232 = "tensor.splat"(%231) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %233 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %234 = "tensor.splat"(%233) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %235 = "quant_ext.quantize_per_tensor"(%226, %232, %234) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_1", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 1 : i64} : (tensor<1x16x4xf32>, tensor<f32>, tensor<i64>) -> tensor<1x16x4xi8>
    %236 = "tensor.collapse_shape"(%12) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "unsqueeze_0", prov._pattern_hint = "unsqueeze", prov.op = "unsqueeze", prov.family = "layout", prov.aten = "aten.unsqueeze.default", prov.orig_dtype = "bool"} : (tensor<1x16xi1>) -> tensor<16xi1>
    %237 = "tensor.expand_shape"(%236) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 1>}> {prov.region_id = "unsqueeze_0", prov._pattern_hint = "unsqueeze", prov.op = "unsqueeze", prov.family = "layout", prov.aten = "aten.unsqueeze.default", prov.orig_dtype = "bool"} : (tensor<16xi1>) -> tensor<1x16x1xi1>
    %238 = "tensor.collapse_shape"(%235) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_13", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x16x4xi8>) -> tensor<64xi8>
    %239 = "tensor.expand_shape"(%238) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 4>}> {prov.region_id = "view_13", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<64xi8>) -> tensor<16x4xi8>
    %240 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<4x4xi8>
    %241 = "linalg.transpose"(%9, %240) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%242: i8, %243: i8):
      "linalg.yield"(%242) : (i8) -> ()
    }) {prov.region_id = "permute_13", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<4x4xi8>, tensor<4x4xi8>) -> tensor<4x4xi8>
    %244 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_1", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %245 = "tensor.splat"(%244) {prov.region_id = "matmul_1", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<16x4xi32>
    %246 = "linalg.generic"(%239, %241, %245) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%247: i8, %248: i8, %249: i32):
      %250 = "arith.extsi"(%247) : (i8) -> i32
      %251 = "arith.extsi"(%248) : (i8) -> i32
      %252 = "arith.muli"(%250, %251) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %253 = "arith.addi"(%249, %252) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%253) : (i32) -> ()
    }) {prov.region_id = "matmul_1", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<16x4xi8>, tensor<4x4xi8>, tensor<16x4xi32>) -> tensor<16x4xi32>
    %254 = "tensor.empty"() {prov.region_id = "dtype_cast_1", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %255 = "linalg.generic"(%246, %254) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%256: i32, %257: f32):
      %258 = "arith.sitofp"(%256) : (i32) -> f32
      "linalg.yield"(%258) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_1", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<16x4xi32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %259 = "arith.constant"() <{value = 0.0135714617 : f32}> {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %260 = "tensor.splat"(%259) {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<16x4xf32>
    %261 = "tensor.empty"() {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %262 = "linalg.generic"(%255, %260, %261) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%263: f32, %264: f32, %265: f32):
      %266 = "arith.mulf"(%263, %264) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%266) : (f32) -> ()
    }) {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x4xf32>, tensor<16x4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %267 = "tensor.empty"() {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x4xf32>
    %268 = "linalg.generic"(%262, %6, %267) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%269: f32, %270: f32, %271: f32):
      %272 = "arith.mulf"(%269, %270) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%272) : (f32) -> ()
    }) {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x4xf32>, tensor<4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    %273 = "tensor.collapse_shape"(%268) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_14", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<16x4xf32>) -> tensor<64xf32>
    %274 = "tensor.expand_shape"(%273) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 4>}> {prov.region_id = "view_14", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<64xf32>) -> tensor<1x16x4xf32>
    %275 = "tensor.empty"() {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %276 = "linalg.generic"(%274, %3, %275) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%277: f32, %278: f32, %279: f32):
      %280 = "arith.addf"(%277, %278) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%280) : (f32) -> ()
    }) {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x16x4xf32>, tensor<4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %281 = "tensor.empty"() {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %282 = "linalg.generic"(%237, %276, %226, %281) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%283: i1, %284: f32, %285: f32, %286: f32):
      %287 = "arith.select"(%283, %284, %285) : (i1, f32, f32) -> f32
      "linalg.yield"(%287) : (f32) -> ()
    }) {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : (tensor<1x16x1xi1>, tensor<1x16x4xf32>, tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %288 = "tensor.empty"() {prov.region_id = "gelu_0", prov._pattern_hint = "gelu", prov.op = "gelu", prov.family = "elementwise", prov.aten = "aten.gelu.default", prov.orig_dtype = "float32"} : () -> tensor<1x16x4xf32>
    %289 = "linalg.generic"(%282, %288) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%290: f32, %291: f32):
      %292 = "arith.constant"() <{value = 5.000000e-01 : f32}> : () -> f32
      %293 = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %294 = "arith.constant"() <{value = 0.707106769 : f32}> : () -> f32
      %295 = "arith.mulf"(%290, %294) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %296 = "math.erf"(%295) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %297 = "arith.addf"(%293, %296) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %298 = "arith.mulf"(%292, %290) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %299 = "arith.mulf"(%298, %297) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%299) : (f32) -> ()
    }) {prov.region_id = "gelu_0", prov._pattern_hint = "gelu", prov.op = "gelu", prov.family = "elementwise", prov.aten = "aten.gelu.default", prov.orig_dtype = "float32"} : (tensor<1x16x4xf32>, tensor<1x16x4xf32>) -> tensor<1x16x4xf32>
    %300 = "arith.constant"() <{value = 0.0130119342 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %301 = "tensor.splat"(%300) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %302 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %303 = "tensor.splat"(%302) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %304 = "quant_ext.quantize_per_tensor"(%289, %301, %303) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_2", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 2 : i64} : (tensor<1x16x4xf32>, tensor<f32>, tensor<i64>) -> tensor<1x16x4xi8>
    %305 = "tensor.collapse_shape"(%304) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_15", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x16x4xi8>) -> tensor<64xi8>
    %306 = "tensor.expand_shape"(%305) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 16, 4>}> {prov.region_id = "view_15", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<64xi8>) -> tensor<16x4xi8>
    %307 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<4x2xi8>
    %308 = "linalg.transpose"(%10, %307) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%309: i8, %310: i8):
      "linalg.yield"(%309) : (i8) -> ()
    }) {prov.region_id = "permute_14", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<2x4xi8>, tensor<4x2xi8>) -> tensor<4x2xi8>
    %311 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_2", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %312 = "tensor.splat"(%311) {prov.region_id = "matmul_2", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<16x2xi32>
    %313 = "linalg.generic"(%306, %308, %312) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%314: i8, %315: i8, %316: i32):
      %317 = "arith.extsi"(%314) : (i8) -> i32
      %318 = "arith.extsi"(%315) : (i8) -> i32
      %319 = "arith.muli"(%317, %318) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %320 = "arith.addi"(%316, %319) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%320) : (i32) -> ()
    }) {prov.region_id = "matmul_2", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<16x4xi8>, tensor<4x2xi8>, tensor<16x2xi32>) -> tensor<16x2xi32>
    %321 = "tensor.empty"() {prov.region_id = "dtype_cast_2", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<16x2xf32>
    %322 = "linalg.generic"(%313, %321) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%323: i32, %324: f32):
      %325 = "arith.sitofp"(%323) : (i32) -> f32
      "linalg.yield"(%325) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_2", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<16x2xi32>, tensor<16x2xf32>) -> tensor<16x2xf32>
    %326 = "arith.constant"() <{value = 0.0130119342 : f32}> {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %327 = "tensor.splat"(%326) {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<16x2xf32>
    %328 = "tensor.empty"() {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x2xf32>
    %329 = "linalg.generic"(%322, %327, %328) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%330: f32, %331: f32, %332: f32):
      %333 = "arith.mulf"(%330, %331) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%333) : (f32) -> ()
    }) {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x2xf32>, tensor<16x2xf32>, tensor<16x2xf32>) -> tensor<16x2xf32>
    %334 = "tensor.empty"() {prov.region_id = "mul_5", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<16x2xf32>
    %335 = "linalg.generic"(%329, %7, %334) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%336: f32, %337: f32, %338: f32):
      %339 = "arith.mulf"(%336, %337) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%339) : (f32) -> ()
    }) {prov.region_id = "mul_5", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<16x2xf32>, tensor<2xf32>, tensor<16x2xf32>) -> tensor<16x2xf32>
    %340 = "tensor.collapse_shape"(%335) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_16", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<16x2xf32>) -> tensor<32xf32>
    %341 = "tensor.expand_shape"(%340) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 16, 2>}> {prov.region_id = "view_16", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<32xf32>) -> tensor<1x16x2xf32>
    %342 = "tensor.empty"() {prov.region_id = "add_2", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x16x2xf32>
    %343 = "linalg.generic"(%341, %4, %342) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%344: f32, %345: f32, %346: f32):
      %347 = "arith.addf"(%344, %345) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%347) : (f32) -> ()
    }) {prov.region_id = "add_2", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x16x2xf32>, tensor<2xf32>, tensor<1x16x2xf32>) -> tensor<1x16x2xf32>
    %348 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> f32
    %349 = "tensor.splat"(%348) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2xf32>
    %350 = "linalg.reduce"(%343, %349) <{dimensions = array<i64: 1>}> ({
    ^bb0(%351: f32, %352: f32):
      %353 = "arith.addf"(%351, %352) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%353) : (f32) -> ()
    }) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (tensor<1x16x2xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
    %354 = "arith.constant"() <{value = 1.600000e+01 : f32}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> f32
    %355 = "tensor.splat"(%354) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2xf32>
    %356 = "tensor.empty"() {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : () -> tensor<1x2xf32>
    %357 = "linalg.generic"(%350, %355, %356) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%358: f32, %359: f32, %360: f32):
      %361 = "arith.divf"(%358, %359) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%361) : (f32) -> ()
    }) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce_mean", prov.op = "reduce_mean", prov.aten = "aten.mean.dim", prov.orig_dtype = "float32"} : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
    "func.return"(%357) : (tensor<1x2xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()