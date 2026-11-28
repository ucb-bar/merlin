"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<8xf32>, tensor<8xf32>, tensor<8x8xi8>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>}> ({
  ^bb0(%0: tensor<8xf32>, %1: tensor<8xf32>, %2: tensor<8x8xi8>, %3: tensor<2x8xf32>, %4: tensor<2x8xf32>):
    %5 = "tensor.empty"() {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %6 = "linalg.generic"(%3, %4, %5) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%7: f32, %8: f32, %9: f32):
      %10 = "arith.mulf"(%7, %8) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%10) : (f32) -> ()
    }) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %11 = "arith.constant"() <{value = 0.0129471896 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %12 = "tensor.splat"(%11) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %13 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %14 = "tensor.splat"(%13) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %15 = "quant_ext.quantize_per_tensor"(%6, %12, %14) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_0", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 0 : i64} : (tensor<2x8xf32>, tensor<f32>, tensor<i64>) -> tensor<2x8xi8>
    %16 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.original_sites = ["transpose"], prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<8x8xi8>
    %17 = "linalg.transpose"(%2, %16) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%18: i8, %19: i8):
      "linalg.yield"(%18) : (i8) -> ()
    }) {prov.region_id = "permute_0", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.original_sites = ["transpose"], prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<8x8xi8>, tensor<8x8xi8>) -> tensor<8x8xi8>
    %20 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %21 = "tensor.splat"(%20) {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<2x8xi32>
    %22 = "linalg.generic"(%15, %17, %21) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%23: i8, %24: i8, %25: i32):
      %26 = "arith.extsi"(%23) : (i8) -> i32
      %27 = "arith.extsi"(%24) : (i8) -> i32
      %28 = "arith.muli"(%26, %27) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %29 = "arith.addi"(%25, %28) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%29) : (i32) -> ()
    }) {prov.region_id = "matmul_0", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<2x8xi8>, tensor<8x8xi8>, tensor<2x8xi32>) -> tensor<2x8xi32>
    %30 = "tensor.empty"() {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["_to_copy"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %31 = "linalg.generic"(%22, %30) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%32: i32, %33: f32):
      %34 = "arith.sitofp"(%32) : (i32) -> f32
      "linalg.yield"(%34) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["_to_copy"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<2x8xi32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %35 = "arith.constant"() <{value = 0.0129471896 : f32}> {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %36 = "tensor.splat"(%35) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<2x8xf32>
    %37 = "tensor.empty"() {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %38 = "linalg.generic"(%31, %36, %37) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%39: f32, %40: f32, %41: f32):
      %42 = "arith.mulf"(%39, %40) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%42) : (f32) -> ()
    }) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %43 = "tensor.empty"() {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_2"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %44 = "linalg.generic"(%38, %1, %43) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%45: f32, %46: f32, %47: f32):
      %48 = "arith.mulf"(%45, %46) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%48) : (f32) -> ()
    }) {prov.region_id = "mul_2", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_2"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %49 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %50 = "linalg.generic"(%44, %0, %49) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%51: f32, %52: f32, %53: f32):
      %54 = "arith.addf"(%51, %52) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%54) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %55 = "arith.constant"() <{value = 5.000000e-01 : f32}> {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_3"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %56 = "tensor.splat"(%55) {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_3"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<2x8xf32>
    %57 = "tensor.empty"() {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_3"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %58 = "linalg.generic"(%50, %56, %57) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%59: f32, %60: f32, %61: f32):
      %62 = "arith.mulf"(%59, %60) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%62) : (f32) -> ()
    }) {prov.region_id = "mul_3", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_3"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %63 = "tensor.empty"() {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add_1"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %64 = "linalg.generic"(%4, %58, %63) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%65: f32, %66: f32, %67: f32):
      %68 = "arith.addf"(%65, %66) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%68) : (f32) -> ()
    }) {prov.region_id = "add_1", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add_1"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    "func.return"(%64) : (tensor<2x8xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()