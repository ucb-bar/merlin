"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<64xf32>, tensor<64xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<64x64xi8>, tensor<64x64xi8>, tensor<64x64xi8>, tensor<64x64xi8>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>}> ({
  ^bb0(%0: tensor<64xf32>, %1: tensor<64xf32>, %2: tensor<1x2x1x1xf32>, %3: tensor<1x2x1x1xf32>, %4: tensor<1x2x1x1xf32>, %5: tensor<1x2x1x1xf32>, %6: tensor<1x2x1x1xf32>, %7: tensor<1x2x1x1xf32>, %8: tensor<1x2x1x1xf32>, %9: tensor<1x2x1x1xf32>, %10: tensor<64x64xi8>, %11: tensor<64x64xi8>, %12: tensor<64x64xi8>, %13: tensor<64x64xi8>, %14: tensor<64xf32>, %15: tensor<64xf32>, %16: tensor<64xf32>, %17: tensor<64xf32>, %18: tensor<64xf32>, %19: tensor<64xf32>, %20: tensor<64xf32>, %21: tensor<64xf32>, %22: tensor<1x24x64xf32>):
    %23 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %24 = "tensor.splat"(%23) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x24xf32>
    %25 = "linalg.reduce"(%22, %24) <{dimensions = array<i64: 2>}> ({
    ^bb0(%26: f32, %27: f32):
      %28 = "arith.addf"(%26, %27) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%28) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<1x24xf32>) -> tensor<1x24xf32>
    %29 = "arith.constant"() <{value = 6.400000e+01 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %30 = "tensor.splat"(%29) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x24xf32>
    %31 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24xf32>
    %32 = "linalg.generic"(%25, %30, %31) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%33: f32, %34: f32, %35: f32):
      %36 = "arith.divf"(%33, %34) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%36) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24xf32>, tensor<1x24xf32>, tensor<1x24xf32>) -> tensor<1x24xf32>
    %37 = "tensor.collapse_shape"(%32) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24xf32>) -> tensor<24xf32>
    %38 = "tensor.expand_shape"(%37) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<24xf32>) -> tensor<1x24x1xf32>
    %39 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x64xf32>
    %40 = "linalg.generic"(%22, %38, %39) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%41: f32, %42: f32, %43: f32):
      %44 = "arith.subf"(%41, %42) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%44) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<1x24x1xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %45 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x64xf32>
    %46 = "linalg.generic"(%40, %40, %45) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%47: f32, %48: f32, %49: f32):
      %50 = "arith.mulf"(%47, %48) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%50) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<1x24x64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %51 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %52 = "tensor.splat"(%51) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x24xf32>
    %53 = "linalg.reduce"(%46, %52) <{dimensions = array<i64: 2>}> ({
    ^bb0(%54: f32, %55: f32):
      %56 = "arith.addf"(%54, %55) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%56) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<1x24xf32>) -> tensor<1x24xf32>
    %57 = "arith.constant"() <{value = 6.400000e+01 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %58 = "tensor.splat"(%57) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x24xf32>
    %59 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24xf32>
    %60 = "linalg.generic"(%53, %58, %59) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%61: f32, %62: f32, %63: f32):
      %64 = "arith.divf"(%61, %62) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%64) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24xf32>, tensor<1x24xf32>, tensor<1x24xf32>) -> tensor<1x24xf32>
    %65 = "tensor.collapse_shape"(%60) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24xf32>) -> tensor<24xf32>
    %66 = "tensor.expand_shape"(%65) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 1>}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<24xf32>) -> tensor<1x24x1xf32>
    %67 = "arith.constant"() <{value = 1.000000e-05 : f32}> {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> f32
    %68 = "tensor.splat"(%67) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (f32) -> tensor<1x24x1xf32>
    %69 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x1xf32>
    %70 = "linalg.generic"(%66, %68, %69) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%71: f32, %72: f32, %73: f32):
      %74 = "arith.addf"(%71, %72) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%74) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x1xf32>, tensor<1x24x1xf32>, tensor<1x24x1xf32>) -> tensor<1x24x1xf32>
    %75 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x1xf32>
    %76 = "linalg.generic"(%70, %75) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%77: f32, %78: f32):
      %79 = "math.rsqrt"(%77) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%79) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x1xf32>, tensor<1x24x1xf32>) -> tensor<1x24x1xf32>
    %80 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x64xf32>
    %81 = "linalg.generic"(%40, %76, %80) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, 0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%82: f32, %83: f32, %84: f32):
      %85 = "arith.mulf"(%82, %83) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%85) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<1x24x1xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %86 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x64xf32>
    %87 = "linalg.generic"(%81, %0, %86) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%88: f32, %89: f32, %90: f32):
      %91 = "arith.mulf"(%88, %89) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%91) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %92 = "tensor.empty"() {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : () -> tensor<1x24x64xf32>
    %93 = "linalg.generic"(%87, %1, %92) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%94: f32, %95: f32, %96: f32):
      %97 = "arith.addf"(%94, %95) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%97) : (f32) -> ()
    }) {prov.region_id = "layer_norm_0", prov.family = "normalization", prov._pattern_hint = "layer_norm", prov.op = "layer_norm", prov.aten = "aten.native_layer_norm.default", prov.orig_dtype = "float32", prov.module = "norm", prov.fqn = "norm"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %98 = "arith.constant"() <{value = 0.0306131933 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %99 = "tensor.splat"(%98) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %100 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %101 = "tensor.splat"(%100) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %102 = "quant_ext.quantize_per_tensor"(%93, %99, %101) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_0", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 0 : i64} : (tensor<1x24x64xf32>, tensor<f32>, tensor<i64>) -> tensor<1x24x64xi8>
    %103 = "tensor.collapse_shape"(%102) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x24x64xi8>) -> tensor<1536xi8>
    %104 = "tensor.expand_shape"(%103) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 64>}> {prov.region_id = "view_0", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<24x64xi8>
    %105 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<64x64xi8>
    %106 = "linalg.transpose"(%10, %105) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%107: i8, %108: i8):
      "linalg.yield"(%107) : (i8) -> ()
    }) {prov.region_id = "permute_0", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<64x64xi8>, tensor<64x64xi8>) -> tensor<64x64xi8>
    %109 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %110 = "tensor.splat"(%109) {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x64xi32>
    %111 = "linalg.generic"(%104, %106, %110) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%112: i8, %113: i8, %114: i32):
      %115 = "arith.extsi"(%112) : (i8) -> i32
      %116 = "arith.extsi"(%113) : (i8) -> i32
      %117 = "arith.muli"(%115, %116) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %118 = "arith.addi"(%114, %117) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%118) : (i32) -> ()
    }) {prov.region_id = "matmul_0", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x64xi8>, tensor<64x64xi8>, tensor<24x64xi32>) -> tensor<24x64xi32>
    %119 = "tensor.empty"() {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %120 = "linalg.generic"(%111, %119) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%121: i32, %122: f32):
      %123 = "arith.sitofp"(%121) : (i32) -> f32
      "linalg.yield"(%123) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<24x64xi32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %124 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %125 = "tensor.splat"(%124) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %126 = "tensor.empty"() {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %127 = "linalg.generic"(%120, %125, %126) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%128: f32, %129: f32, %130: f32):
      %131 = "arith.mulf"(%128, %129) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%131) : (f32) -> ()
    }) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %132 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %133 = "tensor.splat"(%132) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %134 = "tensor.empty"() {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %135 = "linalg.generic"(%127, %133, %134) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%136: f32, %137: f32, %138: f32):
      %139 = "arith.mulf"(%136, %137) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%139) : (f32) -> ()
    }) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %140 = "tensor.collapse_shape"(%135) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<24x64xf32>) -> tensor<1536xf32>
    %141 = "tensor.expand_shape"(%140) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 64>}> {prov.region_id = "view_1", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x64xf32>
    %142 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %143 = "linalg.generic"(%141, %14, %142) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%144: f32, %145: f32, %146: f32):
      %147 = "arith.addf"(%144, %145) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%147) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %148 = "tensor.empty"() {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "q", prov.fqn = "q"} : () -> tensor<1x24x64xf32>
    %149 = "linalg.generic"(%143, %15, %148) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%150: f32, %151: f32, %152: f32):
      %153 = "arith.mulf"(%150, %151) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%153) : (f32) -> ()
    }) {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "q", prov.fqn = "q"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %154 = "tensor.collapse_shape"(%149) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>) -> tensor<1536xf32>
    %155 = "tensor.expand_shape"(%154) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 24, 2, 32>}> {prov.region_id = "view_2", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x2x32xf32>
    %156 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %157 = "linalg.transpose"(%155, %156) <{permutation = array<i64: 0, 2, 1, 3>}> ({
    ^bb0(%158: f32, %159: f32):
      "linalg.yield"(%158) : (f32) -> ()
    }) {prov.region_id = "permute_1", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x24x2x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %160 = "tensor.collapse_shape"(%102) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x24x64xi8>) -> tensor<1536xi8>
    %161 = "tensor.expand_shape"(%160) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 64>}> {prov.region_id = "view_3", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<24x64xi8>
    %162 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<64x64xi8>
    %163 = "linalg.transpose"(%11, %162) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%164: i8, %165: i8):
      "linalg.yield"(%164) : (i8) -> ()
    }) {prov.region_id = "permute_2", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<64x64xi8>, tensor<64x64xi8>) -> tensor<64x64xi8>
    %166 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_1", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %167 = "tensor.splat"(%166) {prov.region_id = "matmul_1", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x64xi32>
    %168 = "linalg.generic"(%161, %163, %167) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%169: i8, %170: i8, %171: i32):
      %172 = "arith.extsi"(%169) : (i8) -> i32
      %173 = "arith.extsi"(%170) : (i8) -> i32
      %174 = "arith.muli"(%172, %173) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %175 = "arith.addi"(%171, %174) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%175) : (i32) -> ()
    }) {prov.region_id = "matmul_1", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x64xi8>, tensor<64x64xi8>, tensor<24x64xi32>) -> tensor<24x64xi32>
    %176 = "tensor.empty"() {prov.region_id = "dtype_cast_1", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %177 = "linalg.generic"(%168, %176) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%178: i32, %179: f32):
      %180 = "arith.sitofp"(%178) : (i32) -> f32
      "linalg.yield"(%180) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_1", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<24x64xi32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %181 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %182 = "tensor.splat"(%181) {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %183 = "tensor.empty"() {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %184 = "linalg.generic"(%177, %182, %183) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%185: f32, %186: f32, %187: f32):
      %188 = "arith.mulf"(%185, %186) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%188) : (f32) -> ()
    }) {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %189 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %190 = "tensor.splat"(%189) {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %191 = "tensor.empty"() {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %192 = "linalg.generic"(%184, %190, %191) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%193: f32, %194: f32, %195: f32):
      %196 = "arith.mulf"(%193, %194) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%196) : (f32) -> ()
    }) {prov.region_id = "mul_4", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %197 = "tensor.collapse_shape"(%192) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<24x64xf32>) -> tensor<1536xf32>
    %198 = "tensor.expand_shape"(%197) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 64>}> {prov.region_id = "view_4", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x64xf32>
    %199 = "tensor.empty"() {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %200 = "linalg.generic"(%198, %16, %199) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%201: f32, %202: f32, %203: f32):
      %204 = "arith.addf"(%201, %202) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%204) : (f32) -> ()
    }) {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %205 = "tensor.empty"() {prov.region_id = "mul_5", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "k", prov.fqn = "k"} : () -> tensor<1x24x64xf32>
    %206 = "linalg.generic"(%200, %17, %205) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%207: f32, %208: f32, %209: f32):
      %210 = "arith.mulf"(%207, %208) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%210) : (f32) -> ()
    }) {prov.region_id = "mul_5", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "k", prov.fqn = "k"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %211 = "tensor.collapse_shape"(%206) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_5", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>) -> tensor<1536xf32>
    %212 = "tensor.expand_shape"(%211) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 24, 2, 32>}> {prov.region_id = "view_5", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x2x32xf32>
    %213 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %214 = "linalg.transpose"(%212, %213) <{permutation = array<i64: 0, 2, 1, 3>}> ({
    ^bb0(%215: f32, %216: f32):
      "linalg.yield"(%215) : (f32) -> ()
    }) {prov.region_id = "permute_3", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x24x2x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %217 = "tensor.collapse_shape"(%102) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_6", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x24x64xi8>) -> tensor<1536xi8>
    %218 = "tensor.expand_shape"(%217) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 64>}> {prov.region_id = "view_6", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<24x64xi8>
    %219 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<64x64xi8>
    %220 = "linalg.transpose"(%12, %219) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%221: i8, %222: i8):
      "linalg.yield"(%221) : (i8) -> ()
    }) {prov.region_id = "permute_4", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<64x64xi8>, tensor<64x64xi8>) -> tensor<64x64xi8>
    %223 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_2", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %224 = "tensor.splat"(%223) {prov.region_id = "matmul_2", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x64xi32>
    %225 = "linalg.generic"(%218, %220, %224) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%226: i8, %227: i8, %228: i32):
      %229 = "arith.extsi"(%226) : (i8) -> i32
      %230 = "arith.extsi"(%227) : (i8) -> i32
      %231 = "arith.muli"(%229, %230) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %232 = "arith.addi"(%228, %231) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%232) : (i32) -> ()
    }) {prov.region_id = "matmul_2", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x64xi8>, tensor<64x64xi8>, tensor<24x64xi32>) -> tensor<24x64xi32>
    %233 = "tensor.empty"() {prov.region_id = "dtype_cast_2", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %234 = "linalg.generic"(%225, %233) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%235: i32, %236: f32):
      %237 = "arith.sitofp"(%235) : (i32) -> f32
      "linalg.yield"(%237) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_2", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<24x64xi32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %238 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_6", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %239 = "tensor.splat"(%238) {prov.region_id = "mul_6", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %240 = "tensor.empty"() {prov.region_id = "mul_6", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %241 = "linalg.generic"(%234, %239, %240) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%242: f32, %243: f32, %244: f32):
      %245 = "arith.mulf"(%242, %243) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%245) : (f32) -> ()
    }) {prov.region_id = "mul_6", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %246 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_7", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %247 = "tensor.splat"(%246) {prov.region_id = "mul_7", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %248 = "tensor.empty"() {prov.region_id = "mul_7", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %249 = "linalg.generic"(%241, %247, %248) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%250: f32, %251: f32, %252: f32):
      %253 = "arith.mulf"(%250, %251) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%253) : (f32) -> ()
    }) {prov.region_id = "mul_7", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %254 = "tensor.collapse_shape"(%249) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_7", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<24x64xf32>) -> tensor<1536xf32>
    %255 = "tensor.expand_shape"(%254) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 64>}> {prov.region_id = "view_7", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x64xf32>
    %256 = "tensor.empty"() {prov.region_id = "add_2", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %257 = "linalg.generic"(%255, %18, %256) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%258: f32, %259: f32, %260: f32):
      %261 = "arith.addf"(%258, %259) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%261) : (f32) -> ()
    }) {prov.region_id = "add_2", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %262 = "tensor.empty"() {prov.region_id = "mul_8", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "v", prov.fqn = "v"} : () -> tensor<1x24x64xf32>
    %263 = "linalg.generic"(%257, %19, %262) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%264: f32, %265: f32, %266: f32):
      %267 = "arith.mulf"(%264, %265) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%267) : (f32) -> ()
    }) {prov.region_id = "mul_8", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "v", prov.fqn = "v"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %268 = "tensor.collapse_shape"(%263) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_8", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>) -> tensor<1536xf32>
    %269 = "tensor.expand_shape"(%268) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 24, 2, 32>}> {prov.region_id = "view_8", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x2x32xf32>
    %270 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %271 = "linalg.transpose"(%269, %270) <{permutation = array<i64: 0, 2, 1, 3>}> ({
    ^bb0(%272: f32, %273: f32):
      "linalg.yield"(%272) : (f32) -> ()
    }) {prov.region_id = "permute_5", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x24x2x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %274 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x32x24xf32>
    %275 = "linalg.transpose"(%214, %274) <{permutation = array<i64: 0, 1, 3, 2>}> ({
    ^bb0(%276: f32, %277: f32):
      "linalg.yield"(%276) : (f32) -> ()
    }) {prov.region_id = "permute_6", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x32x24xf32>) -> tensor<1x2x32x24xf32>
    %278 = "tensor.empty"() {prov.region_id = "div_0", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x32x24xf32>
    %279 = "linalg.generic"(%275, %2, %278) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%280: f32, %281: f32, %282: f32):
      %283 = "arith.divf"(%280, %281) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%283) : (f32) -> ()
    }) {prov.region_id = "div_0", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x32x24xf32>, tensor<1x2x1x1xf32>, tensor<1x2x32x24xf32>) -> tensor<1x2x32x24xf32>
    %284 = "tensor.empty"() {prov.region_id = "round_0", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x32x24xf32>
    %285 = "linalg.generic"(%279, %284) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%286: f32, %287: f32):
      %288 = "math.roundeven"(%286) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%288) : (f32) -> ()
    }) {prov.region_id = "round_0", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x32x24xf32>, tensor<1x2x32x24xf32>) -> tensor<1x2x32x24xf32>
    %289 = "tensor.empty"() {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x32x24xf32>
    %290 = "linalg.generic"(%285, %289) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%291: f32, %292: f32):
      %293 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %294 = "arith.cmpf"(%291, %293) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %295 = "arith.select"(%294, %293, %291) : (i1, f32, f32) -> f32
      %296 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %297 = "arith.cmpf"(%295, %296) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %298 = "arith.select"(%297, %296, %295) : (i1, f32, f32) -> f32
      "linalg.yield"(%298) : (f32) -> ()
    }) {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x32x24xf32>, tensor<1x2x32x24xf32>) -> tensor<1x2x32x24xf32>
    %299 = "tensor.empty"() {prov.region_id = "dtype_cast_3", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x32x24xi8>
    %300 = "linalg.generic"(%290, %299) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%301: f32, %302: i8):
      %303 = "arith.fptosi"(%301) : (f32) -> i8
      "linalg.yield"(%303) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_3", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 1 : i64} : (tensor<1x2x32x24xf32>, tensor<1x2x32x24xi8>) -> tensor<1x2x32x24xi8>
    %304 = "tensor.empty"() {prov.region_id = "div_1", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %305 = "linalg.generic"(%157, %3, %304) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%306: f32, %307: f32, %308: f32):
      %309 = "arith.divf"(%306, %307) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%309) : (f32) -> ()
    }) {prov.region_id = "div_1", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %310 = "tensor.empty"() {prov.region_id = "round_1", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %311 = "linalg.generic"(%305, %310) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%312: f32, %313: f32):
      %314 = "math.roundeven"(%312) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%314) : (f32) -> ()
    }) {prov.region_id = "round_1", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %315 = "tensor.empty"() {prov.region_id = "minmax_1", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %316 = "linalg.generic"(%311, %315) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%317: f32, %318: f32):
      %319 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %320 = "arith.cmpf"(%317, %319) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %321 = "arith.select"(%320, %319, %317) : (i1, f32, f32) -> f32
      %322 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %323 = "arith.cmpf"(%321, %322) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %324 = "arith.select"(%323, %322, %321) : (i1, f32, f32) -> f32
      "linalg.yield"(%324) : (f32) -> ()
    }) {prov.region_id = "minmax_1", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %325 = "tensor.empty"() {prov.region_id = "dtype_cast_4", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x24x32xi8>
    %326 = "linalg.generic"(%316, %325) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%327: f32, %328: i8):
      %329 = "arith.fptosi"(%327) : (f32) -> i8
      "linalg.yield"(%329) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_4", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 2 : i64} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xi8>) -> tensor<1x2x24x32xi8>
    %330 = "tensor.collapse_shape"(%326) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_9", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x32xi8>) -> tensor<1536xi8>
    %331 = "tensor.expand_shape"(%330) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_9", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x24x32xi8>
    %332 = "tensor.collapse_shape"(%300) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_10", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x32x24xi8>) -> tensor<1536xi8>
    %333 = "tensor.expand_shape"(%332) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 32, 24>}> {prov.region_id = "view_10", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x32x24xi8>
    %334 = "tensor.extract_slice"(%331) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %335 = "tensor.collapse_shape"(%334) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %336 = "tensor.expand_shape"(%335) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_0", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %337 = "tensor.extract_slice"(%333) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 32, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_1", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x32x24xi8>) -> tensor<1x32x24xi8>
    %338 = "tensor.collapse_shape"(%337) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_1", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x32x24xi8>) -> tensor<768xi8>
    %339 = "tensor.expand_shape"(%338) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 32, 24>}> {prov.region_id = "select_1", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<32x24xi8>
    %340 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_3", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %341 = "tensor.splat"(%340) {prov.region_id = "matmul_3", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x24xi32>
    %342 = "linalg.generic"(%336, %339, %341) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%343: i8, %344: i8, %345: i32):
      %346 = "arith.extsi"(%343) : (i8) -> i32
      %347 = "arith.extsi"(%344) : (i8) -> i32
      %348 = "arith.muli"(%346, %347) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %349 = "arith.addi"(%345, %348) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%349) : (i32) -> ()
    }) {prov.region_id = "matmul_3", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x32xi8>, tensor<32x24xi8>, tensor<24x24xi32>) -> tensor<24x24xi32>
    %350 = "tensor.extract_slice"(%331) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_2", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %351 = "tensor.collapse_shape"(%350) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_2", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %352 = "tensor.expand_shape"(%351) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_2", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %353 = "tensor.extract_slice"(%333) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 32, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_3", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x32x24xi8>) -> tensor<1x32x24xi8>
    %354 = "tensor.collapse_shape"(%353) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_3", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x32x24xi8>) -> tensor<768xi8>
    %355 = "tensor.expand_shape"(%354) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 32, 24>}> {prov.region_id = "select_3", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<32x24xi8>
    %356 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_4", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %357 = "tensor.splat"(%356) {prov.region_id = "matmul_4", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x24xi32>
    %358 = "linalg.generic"(%352, %355, %357) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%359: i8, %360: i8, %361: i32):
      %362 = "arith.extsi"(%359) : (i8) -> i32
      %363 = "arith.extsi"(%360) : (i8) -> i32
      %364 = "arith.muli"(%362, %363) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %365 = "arith.addi"(%361, %364) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%365) : (i32) -> ()
    }) {prov.region_id = "matmul_4", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x32xi8>, tensor<32x24xi8>, tensor<24x24xi32>) -> tensor<24x24xi32>
    %366 = "tensor.concat"(%342, %358) <{dim = 0 : i64}> {prov.region_id = "cat_0", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int32"} : (tensor<24x24xi32>, tensor<24x24xi32>) -> tensor<48x24xi32>
    %367 = "tensor.collapse_shape"(%366) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_11", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<48x24xi32>) -> tensor<1152xi32>
    %368 = "tensor.expand_shape"(%367) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 24>}> {prov.region_id = "view_11", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1152xi32>) -> tensor<2x24x24xi32>
    %369 = "tensor.collapse_shape"(%368) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_12", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<2x24x24xi32>) -> tensor<1152xi32>
    %370 = "tensor.expand_shape"(%369) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 24>}> {prov.region_id = "view_12", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1152xi32>) -> tensor<1x2x24x24xi32>
    %371 = "tensor.empty"() {prov.region_id = "dtype_cast_5", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %372 = "linalg.generic"(%370, %371) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%373: i32, %374: f32):
      %375 = "arith.sitofp"(%373) : (i32) -> f32
      "linalg.yield"(%375) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_5", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xi32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %376 = "tensor.empty"() {prov.region_id = "mul_9", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %377 = "linalg.generic"(%372, %4, %376) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%378: f32, %379: f32, %380: f32):
      %381 = "arith.mulf"(%378, %379) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%381) : (f32) -> ()
    }) {prov.region_id = "mul_9", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %382 = "arith.constant"() <{value = 0.176776692 : f32}> {prov.region_id = "mul_10", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %383 = "tensor.splat"(%382) {prov.region_id = "mul_10", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24x24xf32>
    %384 = "tensor.empty"() {prov.region_id = "mul_10", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %385 = "linalg.generic"(%377, %383, %384) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%386: f32, %387: f32, %388: f32):
      %389 = "arith.mulf"(%386, %387) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%389) : (f32) -> ()
    }) {prov.region_id = "mul_10", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %390 = "tensor.empty"() {prov.region_id = "div_2", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %391 = "linalg.generic"(%271, %5, %390) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%392: f32, %393: f32, %394: f32):
      %395 = "arith.divf"(%392, %393) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%395) : (f32) -> ()
    }) {prov.region_id = "div_2", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %396 = "tensor.empty"() {prov.region_id = "round_2", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %397 = "linalg.generic"(%391, %396) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%398: f32, %399: f32):
      %400 = "math.roundeven"(%398) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%400) : (f32) -> ()
    }) {prov.region_id = "round_2", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %401 = "tensor.empty"() {prov.region_id = "minmax_2", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %402 = "linalg.generic"(%397, %401) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%403: f32, %404: f32):
      %405 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %406 = "arith.cmpf"(%403, %405) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %407 = "arith.select"(%406, %405, %403) : (i1, f32, f32) -> f32
      %408 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %409 = "arith.cmpf"(%407, %408) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %410 = "arith.select"(%409, %408, %407) : (i1, f32, f32) -> f32
      "linalg.yield"(%410) : (f32) -> ()
    }) {prov.region_id = "minmax_2", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %411 = "tensor.empty"() {prov.region_id = "dtype_cast_6", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x24x32xi8>
    %412 = "linalg.generic"(%402, %411) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%413: f32, %414: i8):
      %415 = "arith.fptosi"(%413) : (f32) -> i8
      "linalg.yield"(%415) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_6", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 3 : i64} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xi8>) -> tensor<1x2x24x32xi8>
    %416 = "tensor.empty"() {prov.region_id = "mul_11", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %417 = "linalg.generic"(%402, %5, %416) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%418: f32, %419: f32, %420: f32):
      %421 = "arith.mulf"(%418, %419) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%421) : (f32) -> ()
    }) {prov.region_id = "mul_11", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %422 = "tensor.empty"() {prov.region_id = "sub_0", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %423 = "linalg.generic"(%271, %417, %422) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%424: f32, %425: f32, %426: f32):
      %427 = "arith.subf"(%424, %425) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%427) : (f32) -> ()
    }) {prov.region_id = "sub_0", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %428 = "arith.constant"() <{value = 7.812500e-03 : f32}> {prov.region_id = "mul_12", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %429 = "tensor.splat"(%428) {prov.region_id = "mul_12", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x1x1xf32>
    %430 = "tensor.empty"() {prov.region_id = "mul_12", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x1x1xf32>
    %431 = "linalg.generic"(%5, %429, %430) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%432: f32, %433: f32, %434: f32):
      %435 = "arith.mulf"(%432, %433) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%435) : (f32) -> ()
    }) {prov.region_id = "mul_12", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
    %436 = "tensor.empty"() {prov.region_id = "div_3", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %437 = "linalg.generic"(%423, %431, %436) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%438: f32, %439: f32, %440: f32):
      %441 = "arith.divf"(%438, %439) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%441) : (f32) -> ()
    }) {prov.region_id = "div_3", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %442 = "tensor.empty"() {prov.region_id = "round_3", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %443 = "linalg.generic"(%437, %442) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%444: f32, %445: f32):
      %446 = "math.roundeven"(%444) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%446) : (f32) -> ()
    }) {prov.region_id = "round_3", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %447 = "tensor.empty"() {prov.region_id = "minmax_3", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %448 = "linalg.generic"(%443, %447) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%449: f32, %450: f32):
      %451 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %452 = "arith.cmpf"(%449, %451) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %453 = "arith.select"(%452, %451, %449) : (i1, f32, f32) -> f32
      %454 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %455 = "arith.cmpf"(%453, %454) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %456 = "arith.select"(%455, %454, %453) : (i1, f32, f32) -> f32
      "linalg.yield"(%456) : (f32) -> ()
    }) {prov.region_id = "minmax_3", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %457 = "tensor.empty"() {prov.region_id = "dtype_cast_7", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x24x32xi8>
    %458 = "linalg.generic"(%448, %457) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%459: f32, %460: i8):
      %461 = "arith.fptosi"(%459) : (f32) -> i8
      "linalg.yield"(%461) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_7", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 4 : i64} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xi8>) -> tensor<1x2x24x32xi8>
    %462 = "arith.constant"() <{value = 0xff800000 : f32}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce", prov.op = "reduce", prov.aten = "aten.amax.default", prov.orig_dtype = "float32"} : () -> f32
    %463 = "tensor.splat"(%462) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce", prov.op = "reduce", prov.aten = "aten.amax.default", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24xf32>
    %464 = "linalg.reduce"(%385, %463) <{dimensions = array<i64: 3>}> ({
    ^bb0(%465: f32, %466: f32):
      %467 = "arith.maximumf"(%465, %466) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%467) : (f32) -> ()
    }) {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce", prov.op = "reduce", prov.aten = "aten.amax.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24xf32>) -> tensor<1x2x24xf32>
    %468 = "tensor.collapse_shape"(%464) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce", prov.op = "reduce", prov.aten = "aten.amax.default", prov.orig_dtype = "float32"} : (tensor<1x2x24xf32>) -> tensor<48xf32>
    %469 = "tensor.expand_shape"(%468) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 1>}> {prov.region_id = "reduce_0", prov.family = "reduce", prov._pattern_hint = "reduce", prov.op = "reduce", prov.aten = "aten.amax.default", prov.orig_dtype = "float32"} : (tensor<48xf32>) -> tensor<1x2x24x1xf32>
    %470 = "arith.constant"() <{value = 0xff800000 : f32}> {prov._pattern_hint = "compare", prov.op = "compare", prov.family = "compare", prov.aten = "aten.eq.Scalar", prov.orig_dtype = "bool"} : () -> f32
    %471 = "tensor.splat"(%470) {prov._pattern_hint = "compare", prov.op = "compare", prov.family = "compare", prov.aten = "aten.eq.Scalar", prov.orig_dtype = "bool"} : (f32) -> tensor<1x2x24x1xf32>
    %472 = "tensor.empty"() {prov.region_id = "compare_0", prov.family = "compare", prov._pattern_hint = "compare", prov.op = "compare", prov.aten = "aten.eq.Scalar", prov.orig_dtype = "bool"} : () -> tensor<1x2x24x1xi1>
    %473 = "linalg.generic"(%469, %471, %472) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%474: f32, %475: f32, %476: i1):
      %477 = "arith.cmpf"(%474, %475) <{predicate = 1 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      "linalg.yield"(%477) : (i1) -> ()
    }) {prov.region_id = "compare_0", prov.family = "compare", prov._pattern_hint = "compare", prov.op = "compare", prov.aten = "aten.eq.Scalar", prov.orig_dtype = "bool"} : (tensor<1x2x24x1xf32>, tensor<1x2x24x1xf32>, tensor<1x2x24x1xi1>) -> tensor<1x2x24x1xi1>
    %478 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "fill_0", prov.family = "fill", prov._pattern_hint = "fill", prov.op = "fill", prov.aten = "aten.scalar_tensor.default", prov.orig_dtype = "float32"} : () -> f32
    %479 = "tensor.splat"(%478) {prov.region_id = "fill_0", prov.family = "fill", prov._pattern_hint = "fill", prov.op = "fill", prov.aten = "aten.scalar_tensor.default", prov.orig_dtype = "float32"} : (f32) -> tensor<f32>
    %480 = "tensor.empty"() {prov.region_id = "select_4", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x1xf32>
    %481 = "linalg.generic"(%473, %479, %469, %480) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> ()>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%482: i1, %483: f32, %484: f32, %485: f32):
      %486 = "arith.select"(%482, %483, %484) : (i1, f32, f32) -> f32
      "linalg.yield"(%486) : (f32) -> ()
    }) {prov.region_id = "select_4", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.where.self", prov.orig_dtype = "float32"} : (tensor<1x2x24x1xi1>, tensor<f32>, tensor<1x2x24x1xf32>, tensor<1x2x24x1xf32>) -> tensor<1x2x24x1xf32>
    %487 = "tensor.empty"() {prov.region_id = "sub_1", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %488 = "linalg.generic"(%385, %481, %487) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%489: f32, %490: f32, %491: f32):
      %492 = "arith.subf"(%489, %490) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%492) : (f32) -> ()
    }) {prov.region_id = "sub_1", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x1xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %493 = "tensor.empty"() {prov.region_id = "exp_0", prov._pattern_hint = "exp", prov.op = "exp", prov.family = "elementwise", prov.aten = "aten.exp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %494 = "linalg.generic"(%488, %493) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%495: f32, %496: f32):
      %497 = "math.exp"(%495) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%497) : (f32) -> ()
    }) {prov.region_id = "exp_0", prov._pattern_hint = "exp", prov.op = "exp", prov.family = "elementwise", prov.aten = "aten.exp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %498 = "arith.constant"() <{value = 0.000000e+00 : f32}> {prov.region_id = "reduce_1", prov.family = "reduce", prov._pattern_hint = "reduce_sum", prov.op = "reduce_sum", prov.aten = "aten.sum.dim_IntList", prov.orig_dtype = "float32"} : () -> f32
    %499 = "tensor.splat"(%498) {prov.region_id = "reduce_1", prov.family = "reduce", prov._pattern_hint = "reduce_sum", prov.op = "reduce_sum", prov.aten = "aten.sum.dim_IntList", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24xf32>
    %500 = "linalg.reduce"(%494, %499) <{dimensions = array<i64: 3>}> ({
    ^bb0(%501: f32, %502: f32):
      %503 = "arith.addf"(%501, %502) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%503) : (f32) -> ()
    }) {prov.region_id = "reduce_1", prov.family = "reduce", prov._pattern_hint = "reduce_sum", prov.op = "reduce_sum", prov.aten = "aten.sum.dim_IntList", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24xf32>) -> tensor<1x2x24xf32>
    %504 = "tensor.collapse_shape"(%500) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "reduce_1", prov.family = "reduce", prov._pattern_hint = "reduce_sum", prov.op = "reduce_sum", prov.aten = "aten.sum.dim_IntList", prov.orig_dtype = "float32"} : (tensor<1x2x24xf32>) -> tensor<48xf32>
    %505 = "tensor.expand_shape"(%504) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 1>}> {prov.region_id = "reduce_1", prov.family = "reduce", prov._pattern_hint = "reduce_sum", prov.op = "reduce_sum", prov.aten = "aten.sum.dim_IntList", prov.orig_dtype = "float32"} : (tensor<48xf32>) -> tensor<1x2x24x1xf32>
    %506 = "tensor.empty"() {prov.region_id = "minmax_4", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x1xf32>
    %507 = "linalg.generic"(%505, %506) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%508: f32, %509: f32):
      %510 = "arith.constant"() <{value = 1.17549435e-38 : f32}> : () -> f32
      %511 = "arith.cmpf"(%508, %510) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %512 = "arith.select"(%511, %510, %508) : (i1, f32, f32) -> f32
      "linalg.yield"(%512) : (f32) -> ()
    }) {prov.region_id = "minmax_4", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x1xf32>, tensor<1x2x24x1xf32>) -> tensor<1x2x24x1xf32>
    %513 = "arith.constant"() <{value = 1.270000e+02 : f32}> {prov.region_id = "mul_13", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %514 = "tensor.splat"(%513) {prov.region_id = "mul_13", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24x24xf32>
    %515 = "tensor.empty"() {prov.region_id = "mul_13", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %516 = "linalg.generic"(%494, %514, %515) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%517: f32, %518: f32, %519: f32):
      %520 = "arith.mulf"(%517, %518) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%520) : (f32) -> ()
    }) {prov.region_id = "mul_13", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %521 = "tensor.empty"() {prov.region_id = "round_4", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %522 = "linalg.generic"(%516, %521) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%523: f32, %524: f32):
      %525 = "math.roundeven"(%523) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%525) : (f32) -> ()
    }) {prov.region_id = "round_4", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %526 = "tensor.empty"() {prov.region_id = "minmax_5", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %527 = "linalg.generic"(%522, %526) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%528: f32, %529: f32):
      %530 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %531 = "arith.cmpf"(%528, %530) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %532 = "arith.select"(%531, %530, %528) : (i1, f32, f32) -> f32
      %533 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %534 = "arith.cmpf"(%532, %533) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %535 = "arith.select"(%534, %533, %532) : (i1, f32, f32) -> f32
      "linalg.yield"(%535) : (f32) -> ()
    }) {prov.region_id = "minmax_5", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %536 = "tensor.empty"() {prov.region_id = "dtype_cast_8", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x24x24xi8>
    %537 = "linalg.generic"(%527, %536) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%538: f32, %539: i8):
      %540 = "arith.fptosi"(%538) : (f32) -> i8
      "linalg.yield"(%540) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_8", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 5 : i64} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xi8>) -> tensor<1x2x24x24xi8>
    %541 = "arith.constant"() <{value = 1.270000e+02 : f32}> {prov.region_id = "div_4", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %542 = "tensor.splat"(%541) {prov.region_id = "div_4", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24x24xf32>
    %543 = "tensor.empty"() {prov.region_id = "div_4", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %544 = "linalg.generic"(%527, %542, %543) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%545: f32, %546: f32, %547: f32):
      %548 = "arith.divf"(%545, %546) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%548) : (f32) -> ()
    }) {prov.region_id = "div_4", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %549 = "tensor.empty"() {prov.region_id = "sub_2", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %550 = "linalg.generic"(%494, %544, %549) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%551: f32, %552: f32, %553: f32):
      %554 = "arith.subf"(%551, %552) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%554) : (f32) -> ()
    }) {prov.region_id = "sub_2", prov._pattern_hint = "sub", prov.op = "sub", prov.family = "elementwise", prov.aten = "aten.sub.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %555 = "arith.constant"() <{value = 1.625600e+04 : f32}> {prov.region_id = "mul_14", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %556 = "tensor.splat"(%555) {prov.region_id = "mul_14", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<1x2x24x24xf32>
    %557 = "tensor.empty"() {prov.region_id = "mul_14", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %558 = "linalg.generic"(%550, %556, %557) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%559: f32, %560: f32, %561: f32):
      %562 = "arith.mulf"(%559, %560) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%562) : (f32) -> ()
    }) {prov.region_id = "mul_14", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %563 = "tensor.empty"() {prov.region_id = "round_5", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %564 = "linalg.generic"(%558, %563) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%565: f32, %566: f32):
      %567 = "math.roundeven"(%565) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%567) : (f32) -> ()
    }) {prov.region_id = "round_5", prov._pattern_hint = "round", prov.op = "round", prov.family = "elementwise", prov.aten = "aten.round.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %568 = "tensor.empty"() {prov.region_id = "minmax_6", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x24xf32>
    %569 = "linalg.generic"(%564, %568) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%570: f32, %571: f32):
      %572 = "arith.constant"() <{value = -1.270000e+02 : f32}> : () -> f32
      %573 = "arith.cmpf"(%570, %572) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %574 = "arith.select"(%573, %572, %570) : (i1, f32, f32) -> f32
      %575 = "arith.constant"() <{value = 1.270000e+02 : f32}> : () -> f32
      %576 = "arith.cmpf"(%574, %575) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %577 = "arith.select"(%576, %575, %574) : (i1, f32, f32) -> f32
      "linalg.yield"(%577) : (f32) -> ()
    }) {prov.region_id = "minmax_6", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.clamp.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xf32>) -> tensor<1x2x24x24xf32>
    %578 = "tensor.empty"() {prov.region_id = "dtype_cast_9", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8"} : () -> tensor<1x2x24x24xi8>
    %579 = "linalg.generic"(%569, %578) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%580: f32, %581: i8):
      %582 = "arith.fptosi"(%580) : (f32) -> i8
      "linalg.yield"(%582) : (i8) -> ()
    }) {prov.region_id = "dtype_cast_9", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "int8", prov.int8_conversion = 6 : i64} : (tensor<1x2x24x24xf32>, tensor<1x2x24x24xi8>) -> tensor<1x2x24x24xi8>
    %583 = "tensor.collapse_shape"(%537) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_13", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x24xi8>) -> tensor<1152xi8>
    %584 = "tensor.expand_shape"(%583) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 24>}> {prov.region_id = "view_13", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1152xi8>) -> tensor<2x24x24xi8>
    %585 = "tensor.collapse_shape"(%412) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_14", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x32xi8>) -> tensor<1536xi8>
    %586 = "tensor.expand_shape"(%585) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_14", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x24x32xi8>
    %587 = "tensor.extract_slice"(%584) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_5", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %588 = "tensor.collapse_shape"(%587) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_5", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %589 = "tensor.expand_shape"(%588) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_5", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %590 = "tensor.extract_slice"(%586) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_6", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %591 = "tensor.collapse_shape"(%590) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_6", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %592 = "tensor.expand_shape"(%591) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_6", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %593 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_5", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %594 = "tensor.splat"(%593) {prov.region_id = "matmul_5", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %595 = "linalg.generic"(%589, %592, %594) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%596: i8, %597: i8, %598: i32):
      %599 = "arith.extsi"(%596) : (i8) -> i32
      %600 = "arith.extsi"(%597) : (i8) -> i32
      %601 = "arith.muli"(%599, %600) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %602 = "arith.addi"(%598, %601) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%602) : (i32) -> ()
    }) {prov.region_id = "matmul_5", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %603 = "tensor.extract_slice"(%584) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_7", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %604 = "tensor.collapse_shape"(%603) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_7", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %605 = "tensor.expand_shape"(%604) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_7", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %606 = "tensor.extract_slice"(%586) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_8", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %607 = "tensor.collapse_shape"(%606) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_8", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %608 = "tensor.expand_shape"(%607) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_8", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %609 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_6", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %610 = "tensor.splat"(%609) {prov.region_id = "matmul_6", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %611 = "linalg.generic"(%605, %608, %610) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%612: i8, %613: i8, %614: i32):
      %615 = "arith.extsi"(%612) : (i8) -> i32
      %616 = "arith.extsi"(%613) : (i8) -> i32
      %617 = "arith.muli"(%615, %616) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %618 = "arith.addi"(%614, %617) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%618) : (i32) -> ()
    }) {prov.region_id = "matmul_6", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %619 = "tensor.concat"(%595, %611) <{dim = 0 : i64}> {prov.region_id = "cat_1", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int32"} : (tensor<24x32xi32>, tensor<24x32xi32>) -> tensor<48x32xi32>
    %620 = "tensor.collapse_shape"(%619) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_15", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<48x32xi32>) -> tensor<1536xi32>
    %621 = "tensor.expand_shape"(%620) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_15", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<2x24x32xi32>
    %622 = "tensor.collapse_shape"(%621) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_16", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<2x24x32xi32>) -> tensor<1536xi32>
    %623 = "tensor.expand_shape"(%622) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 32>}> {prov.region_id = "view_16", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<1x2x24x32xi32>
    %624 = "tensor.empty"() {prov.region_id = "dtype_cast_10", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %625 = "linalg.generic"(%623, %624) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%626: i32, %627: f32):
      %628 = "arith.sitofp"(%626) : (i32) -> f32
      "linalg.yield"(%628) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_10", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xi32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %629 = "tensor.empty"() {prov.region_id = "mul_15", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %630 = "linalg.generic"(%625, %6, %629) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%631: f32, %632: f32, %633: f32):
      %634 = "arith.mulf"(%631, %632) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%634) : (f32) -> ()
    }) {prov.region_id = "mul_15", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %635 = "tensor.collapse_shape"(%537) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_17", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x24xi8>) -> tensor<1152xi8>
    %636 = "tensor.expand_shape"(%635) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 24>}> {prov.region_id = "view_17", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1152xi8>) -> tensor<2x24x24xi8>
    %637 = "tensor.collapse_shape"(%458) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_18", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x32xi8>) -> tensor<1536xi8>
    %638 = "tensor.expand_shape"(%637) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_18", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x24x32xi8>
    %639 = "tensor.extract_slice"(%636) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_9", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %640 = "tensor.collapse_shape"(%639) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_9", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %641 = "tensor.expand_shape"(%640) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_9", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %642 = "tensor.extract_slice"(%638) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_10", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %643 = "tensor.collapse_shape"(%642) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_10", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %644 = "tensor.expand_shape"(%643) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_10", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %645 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_7", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %646 = "tensor.splat"(%645) {prov.region_id = "matmul_7", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %647 = "linalg.generic"(%641, %644, %646) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%648: i8, %649: i8, %650: i32):
      %651 = "arith.extsi"(%648) : (i8) -> i32
      %652 = "arith.extsi"(%649) : (i8) -> i32
      %653 = "arith.muli"(%651, %652) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %654 = "arith.addi"(%650, %653) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%654) : (i32) -> ()
    }) {prov.region_id = "matmul_7", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %655 = "tensor.extract_slice"(%636) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_11", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %656 = "tensor.collapse_shape"(%655) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_11", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %657 = "tensor.expand_shape"(%656) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_11", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %658 = "tensor.extract_slice"(%638) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_12", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %659 = "tensor.collapse_shape"(%658) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_12", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %660 = "tensor.expand_shape"(%659) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_12", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %661 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_8", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %662 = "tensor.splat"(%661) {prov.region_id = "matmul_8", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %663 = "linalg.generic"(%657, %660, %662) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%664: i8, %665: i8, %666: i32):
      %667 = "arith.extsi"(%664) : (i8) -> i32
      %668 = "arith.extsi"(%665) : (i8) -> i32
      %669 = "arith.muli"(%667, %668) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %670 = "arith.addi"(%666, %669) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%670) : (i32) -> ()
    }) {prov.region_id = "matmul_8", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %671 = "tensor.concat"(%647, %663) <{dim = 0 : i64}> {prov.region_id = "cat_2", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int32"} : (tensor<24x32xi32>, tensor<24x32xi32>) -> tensor<48x32xi32>
    %672 = "tensor.collapse_shape"(%671) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_19", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<48x32xi32>) -> tensor<1536xi32>
    %673 = "tensor.expand_shape"(%672) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_19", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<2x24x32xi32>
    %674 = "tensor.collapse_shape"(%673) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_20", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<2x24x32xi32>) -> tensor<1536xi32>
    %675 = "tensor.expand_shape"(%674) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 32>}> {prov.region_id = "view_20", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<1x2x24x32xi32>
    %676 = "tensor.empty"() {prov.region_id = "dtype_cast_11", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %677 = "linalg.generic"(%675, %676) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%678: i32, %679: f32):
      %680 = "arith.sitofp"(%678) : (i32) -> f32
      "linalg.yield"(%680) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_11", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xi32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %681 = "tensor.empty"() {prov.region_id = "mul_16", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %682 = "linalg.generic"(%677, %7, %681) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%683: f32, %684: f32, %685: f32):
      %686 = "arith.mulf"(%683, %684) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%686) : (f32) -> ()
    }) {prov.region_id = "mul_16", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %687 = "tensor.empty"() {prov.region_id = "add_3", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %688 = "linalg.generic"(%630, %682, %687) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%689: f32, %690: f32, %691: f32):
      %692 = "arith.addf"(%689, %690) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%692) : (f32) -> ()
    }) {prov.region_id = "add_3", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %693 = "tensor.collapse_shape"(%579) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_21", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x24xi8>) -> tensor<1152xi8>
    %694 = "tensor.expand_shape"(%693) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 24>}> {prov.region_id = "view_21", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1152xi8>) -> tensor<2x24x24xi8>
    %695 = "tensor.collapse_shape"(%412) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_22", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x32xi8>) -> tensor<1536xi8>
    %696 = "tensor.expand_shape"(%695) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_22", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x24x32xi8>
    %697 = "tensor.extract_slice"(%694) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_13", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %698 = "tensor.collapse_shape"(%697) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_13", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %699 = "tensor.expand_shape"(%698) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_13", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %700 = "tensor.extract_slice"(%696) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_14", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %701 = "tensor.collapse_shape"(%700) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_14", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %702 = "tensor.expand_shape"(%701) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_14", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %703 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_9", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %704 = "tensor.splat"(%703) {prov.region_id = "matmul_9", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %705 = "linalg.generic"(%699, %702, %704) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%706: i8, %707: i8, %708: i32):
      %709 = "arith.extsi"(%706) : (i8) -> i32
      %710 = "arith.extsi"(%707) : (i8) -> i32
      %711 = "arith.muli"(%709, %710) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %712 = "arith.addi"(%708, %711) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%712) : (i32) -> ()
    }) {prov.region_id = "matmul_9", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %713 = "tensor.extract_slice"(%694) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_15", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %714 = "tensor.collapse_shape"(%713) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_15", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %715 = "tensor.expand_shape"(%714) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_15", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %716 = "tensor.extract_slice"(%696) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_16", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %717 = "tensor.collapse_shape"(%716) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_16", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %718 = "tensor.expand_shape"(%717) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_16", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %719 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_10", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %720 = "tensor.splat"(%719) {prov.region_id = "matmul_10", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %721 = "linalg.generic"(%715, %718, %720) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%722: i8, %723: i8, %724: i32):
      %725 = "arith.extsi"(%722) : (i8) -> i32
      %726 = "arith.extsi"(%723) : (i8) -> i32
      %727 = "arith.muli"(%725, %726) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %728 = "arith.addi"(%724, %727) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%728) : (i32) -> ()
    }) {prov.region_id = "matmul_10", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %729 = "tensor.concat"(%705, %721) <{dim = 0 : i64}> {prov.region_id = "cat_3", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int32"} : (tensor<24x32xi32>, tensor<24x32xi32>) -> tensor<48x32xi32>
    %730 = "tensor.collapse_shape"(%729) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_23", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<48x32xi32>) -> tensor<1536xi32>
    %731 = "tensor.expand_shape"(%730) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_23", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<2x24x32xi32>
    %732 = "tensor.collapse_shape"(%731) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_24", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<2x24x32xi32>) -> tensor<1536xi32>
    %733 = "tensor.expand_shape"(%732) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 32>}> {prov.region_id = "view_24", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<1x2x24x32xi32>
    %734 = "tensor.empty"() {prov.region_id = "dtype_cast_12", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %735 = "linalg.generic"(%733, %734) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%736: i32, %737: f32):
      %738 = "arith.sitofp"(%736) : (i32) -> f32
      "linalg.yield"(%738) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_12", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xi32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %739 = "tensor.empty"() {prov.region_id = "mul_17", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %740 = "linalg.generic"(%735, %8, %739) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%741: f32, %742: f32, %743: f32):
      %744 = "arith.mulf"(%741, %742) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%744) : (f32) -> ()
    }) {prov.region_id = "mul_17", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %745 = "tensor.empty"() {prov.region_id = "add_4", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %746 = "linalg.generic"(%688, %740, %745) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%747: f32, %748: f32, %749: f32):
      %750 = "arith.addf"(%747, %748) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%750) : (f32) -> ()
    }) {prov.region_id = "add_4", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %751 = "tensor.collapse_shape"(%579) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_25", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x24xi8>) -> tensor<1152xi8>
    %752 = "tensor.expand_shape"(%751) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 24>}> {prov.region_id = "view_25", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1152xi8>) -> tensor<2x24x24xi8>
    %753 = "tensor.collapse_shape"(%458) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_26", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x2x24x32xi8>) -> tensor<1536xi8>
    %754 = "tensor.expand_shape"(%753) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_26", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<2x24x32xi8>
    %755 = "tensor.extract_slice"(%752) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_17", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %756 = "tensor.collapse_shape"(%755) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_17", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %757 = "tensor.expand_shape"(%756) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_17", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %758 = "tensor.extract_slice"(%754) <{static_offsets = array<i64: 0, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_18", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %759 = "tensor.collapse_shape"(%758) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_18", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %760 = "tensor.expand_shape"(%759) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_18", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %761 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_11", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %762 = "tensor.splat"(%761) {prov.region_id = "matmul_11", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %763 = "linalg.generic"(%757, %760, %762) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%764: i8, %765: i8, %766: i32):
      %767 = "arith.extsi"(%764) : (i8) -> i32
      %768 = "arith.extsi"(%765) : (i8) -> i32
      %769 = "arith.muli"(%767, %768) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %770 = "arith.addi"(%766, %769) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%770) : (i32) -> ()
    }) {prov.region_id = "matmul_11", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %771 = "tensor.extract_slice"(%752) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 24>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_19", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x24xi8>) -> tensor<1x24x24xi8>
    %772 = "tensor.collapse_shape"(%771) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_19", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x24xi8>) -> tensor<576xi8>
    %773 = "tensor.expand_shape"(%772) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 24>}> {prov.region_id = "select_19", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<576xi8>) -> tensor<24x24xi8>
    %774 = "tensor.extract_slice"(%754) <{static_offsets = array<i64: 1, 0, 0>, static_sizes = array<i64: 1, 24, 32>, static_strides = array<i64: 1, 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "select_20", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<2x24x32xi8>) -> tensor<1x24x32xi8>
    %775 = "tensor.collapse_shape"(%774) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "select_20", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<1x24x32xi8>) -> tensor<768xi8>
    %776 = "tensor.expand_shape"(%775) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 32>}> {prov.region_id = "select_20", prov.family = "layout", prov._pattern_hint = "select", prov.op = "select", prov.aten = "aten.select.int", prov.orig_dtype = "int8"} : (tensor<768xi8>) -> tensor<24x32xi8>
    %777 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_12", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %778 = "tensor.splat"(%777) {prov.region_id = "matmul_12", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x32xi32>
    %779 = "linalg.generic"(%773, %776, %778) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%780: i8, %781: i8, %782: i32):
      %783 = "arith.extsi"(%780) : (i8) -> i32
      %784 = "arith.extsi"(%781) : (i8) -> i32
      %785 = "arith.muli"(%783, %784) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %786 = "arith.addi"(%782, %785) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%786) : (i32) -> ()
    }) {prov.region_id = "matmul_12", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x24xi8>, tensor<24x32xi8>, tensor<24x32xi32>) -> tensor<24x32xi32>
    %787 = "tensor.concat"(%763, %779) <{dim = 0 : i64}> {prov.region_id = "cat_4", prov.family = "concat", prov._pattern_hint = "cat", prov.op = "cat", prov.aten = "aten.cat.default", prov.orig_dtype = "int32"} : (tensor<24x32xi32>, tensor<24x32xi32>) -> tensor<48x32xi32>
    %788 = "tensor.collapse_shape"(%787) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_27", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<48x32xi32>) -> tensor<1536xi32>
    %789 = "tensor.expand_shape"(%788) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 2, 24, 32>}> {prov.region_id = "view_27", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<2x24x32xi32>
    %790 = "tensor.collapse_shape"(%789) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_28", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<2x24x32xi32>) -> tensor<1536xi32>
    %791 = "tensor.expand_shape"(%790) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]], static_output_shape = array<i64: 1, 2, 24, 32>}> {prov.region_id = "view_28", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int32"} : (tensor<1536xi32>) -> tensor<1x2x24x32xi32>
    %792 = "tensor.empty"() {prov.region_id = "dtype_cast_13", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %793 = "linalg.generic"(%791, %792) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%794: i32, %795: f32):
      %796 = "arith.sitofp"(%794) : (i32) -> f32
      "linalg.yield"(%796) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_13", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xi32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %797 = "tensor.empty"() {prov.region_id = "mul_18", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %798 = "linalg.generic"(%793, %9, %797) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%799: f32, %800: f32, %801: f32):
      %802 = "arith.mulf"(%799, %800) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%802) : (f32) -> ()
    }) {prov.region_id = "mul_18", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x1x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %803 = "tensor.empty"() {prov.region_id = "add_5", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %804 = "linalg.generic"(%746, %798, %803) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%805: f32, %806: f32, %807: f32):
      %808 = "arith.addf"(%805, %806) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%808) : (f32) -> ()
    }) {prov.region_id = "add_5", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %809 = "tensor.empty"() {prov.region_id = "div_5", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x2x24x32xf32>
    %810 = "linalg.generic"(%804, %507, %809) <{indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%811: f32, %812: f32, %813: f32):
      %814 = "arith.divf"(%811, %812) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%814) : (f32) -> ()
    }) {prov.region_id = "div_5", prov._pattern_hint = "div", prov.op = "div", prov.family = "elementwise", prov.aten = "aten.div.Tensor", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x2x24x1xf32>, tensor<1x2x24x32xf32>) -> tensor<1x2x24x32xf32>
    %815 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : () -> tensor<1x24x2x32xf32>
    %816 = "linalg.transpose"(%810, %815) <{permutation = array<i64: 0, 2, 1, 3>}> ({
    ^bb0(%817: f32, %818: f32):
      "linalg.yield"(%817) : (f32) -> ()
    }) {prov.region_id = "permute_7", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "float32"} : (tensor<1x2x24x32xf32>, tensor<1x24x2x32xf32>) -> tensor<1x24x2x32xf32>
    %819 = "tensor.collapse_shape"(%816) <{reassociation = [[0 : i64, 1 : i64, 2 : i64, 3 : i64]]}> {prov.region_id = "view_29", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1x24x2x32xf32>) -> tensor<1536xf32>
    %820 = "tensor.expand_shape"(%819) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 64>}> {prov.region_id = "view_29", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x64xf32>
    %821 = "tensor.empty"() {prov.region_id = "minmax_7", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %822 = "linalg.generic"(%820, %821) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%823: f32, %824: f32):
      %825 = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %826 = "arith.cmpf"(%823, %825) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %827 = "arith.select"(%826, %825, %823) : (i1, f32, f32) -> f32
      "linalg.yield"(%827) : (f32) -> ()
    }) {prov.region_id = "minmax_7", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %828 = "arith.constant"() <{value = 0.00413084356 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %829 = "tensor.splat"(%828) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %830 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %831 = "tensor.splat"(%830) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %832 = "quant_ext.quantize_per_tensor"(%822, %829, %831) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_1", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 7 : i64} : (tensor<1x24x64xf32>, tensor<f32>, tensor<i64>) -> tensor<1x24x64xi8>
    %833 = "tensor.collapse_shape"(%832) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]]}> {prov.region_id = "view_30", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1x24x64xi8>) -> tensor<1536xi8>
    %834 = "tensor.expand_shape"(%833) <{reassociation = [[0 : i64, 1 : i64]], static_output_shape = array<i64: 24, 64>}> {prov.region_id = "view_30", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "int8"} : (tensor<1536xi8>) -> tensor<24x64xi8>
    %835 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<64x64xi8>
    %836 = "linalg.transpose"(%13, %835) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%837: i8, %838: i8):
      "linalg.yield"(%837) : (i8) -> ()
    }) {prov.region_id = "permute_8", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<64x64xi8>, tensor<64x64xi8>) -> tensor<64x64xi8>
    %839 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_13", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %840 = "tensor.splat"(%839) {prov.region_id = "matmul_13", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<24x64xi32>
    %841 = "linalg.generic"(%834, %836, %840) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%842: i8, %843: i8, %844: i32):
      %845 = "arith.extsi"(%842) : (i8) -> i32
      %846 = "arith.extsi"(%843) : (i8) -> i32
      %847 = "arith.muli"(%845, %846) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %848 = "arith.addi"(%844, %847) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%848) : (i32) -> ()
    }) {prov.region_id = "matmul_13", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<24x64xi8>, tensor<64x64xi8>, tensor<24x64xi32>) -> tensor<24x64xi32>
    %849 = "tensor.empty"() {prov.region_id = "dtype_cast_14", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %850 = "linalg.generic"(%841, %849) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%851: i32, %852: f32):
      %853 = "arith.sitofp"(%851) : (i32) -> f32
      "linalg.yield"(%853) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_14", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<24x64xi32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %854 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_19", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %855 = "tensor.splat"(%854) {prov.region_id = "mul_19", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %856 = "tensor.empty"() {prov.region_id = "mul_19", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %857 = "linalg.generic"(%850, %855, %856) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%858: f32, %859: f32, %860: f32):
      %861 = "arith.mulf"(%858, %859) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%861) : (f32) -> ()
    }) {prov.region_id = "mul_19", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %862 = "arith.constant"() <{value = 1.000000e+00 : f32}> {prov.region_id = "mul_20", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %863 = "tensor.splat"(%862) {prov.region_id = "mul_20", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<24x64xf32>
    %864 = "tensor.empty"() {prov.region_id = "mul_20", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<24x64xf32>
    %865 = "linalg.generic"(%857, %863, %864) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%866: f32, %867: f32, %868: f32):
      %869 = "arith.mulf"(%866, %867) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%869) : (f32) -> ()
    }) {prov.region_id = "mul_20", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<24x64xf32>, tensor<24x64xf32>, tensor<24x64xf32>) -> tensor<24x64xf32>
    %870 = "tensor.collapse_shape"(%865) <{reassociation = [[0 : i64, 1 : i64]]}> {prov.region_id = "view_31", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<24x64xf32>) -> tensor<1536xf32>
    %871 = "tensor.expand_shape"(%870) <{reassociation = [[0 : i64, 1 : i64, 2 : i64]], static_output_shape = array<i64: 1, 24, 64>}> {prov.region_id = "view_31", prov._pattern_hint = "view", prov.op = "view", prov.family = "layout", prov.aten = "aten.view.default", prov.orig_dtype = "float32"} : (tensor<1536xf32>) -> tensor<1x24x64xf32>
    %872 = "tensor.empty"() {prov.region_id = "add_6", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %873 = "linalg.generic"(%871, %20, %872) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%874: f32, %875: f32, %876: f32):
      %877 = "arith.addf"(%874, %875) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%877) : (f32) -> ()
    }) {prov.region_id = "add_6", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %878 = "tensor.empty"() {prov.region_id = "mul_21", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "o", prov.fqn = "o"} : () -> tensor<1x24x64xf32>
    %879 = "linalg.generic"(%873, %21, %878) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%880: f32, %881: f32, %882: f32):
      %883 = "arith.mulf"(%880, %881) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%883) : (f32) -> ()
    }) {prov.region_id = "mul_21", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32", prov.module = "o", prov.fqn = "o"} : (tensor<1x24x64xf32>, tensor<64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    %884 = "tensor.empty"() {prov.region_id = "add_7", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<1x24x64xf32>
    %885 = "linalg.generic"(%22, %879, %884) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%886: f32, %887: f32, %888: f32):
      %889 = "arith.addf"(%886, %887) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%889) : (f32) -> ()
    }) {prov.region_id = "add_7", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<1x24x64xf32>, tensor<1x24x64xf32>, tensor<1x24x64xf32>) -> tensor<1x24x64xf32>
    "func.return"(%885) : (tensor<1x24x64xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()