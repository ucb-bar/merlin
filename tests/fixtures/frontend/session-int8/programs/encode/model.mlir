"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<8xf32>, tensor<8xf32>, tensor<8x8xi8>, tensor<2x8xf32>) -> tensor<2x8xf32>}> ({
  ^bb0(%0: tensor<8xf32>, %1: tensor<8xf32>, %2: tensor<8x8xi8>, %3: tensor<2x8xf32>):
    %4 = "arith.constant"() <{value = 0.0205905698 : f32}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> f32
    %5 = "tensor.splat"(%4) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (f32) -> tensor<f32>
    %6 = "arith.constant"() <{value = 0 : i64}> {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : () -> i64
    %7 = "tensor.splat"(%6) {prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8"} : (i64) -> tensor<i64>
    %8 = "quant_ext.quantize_per_tensor"(%3, %5, %7) <{quant_min = -128 : i64, quant_max = 127 : i64, output_dtype = "int8"}> {prov.region_id = "quantize_0", prov._pattern_hint = "quantize_per_tensor", prov.op = "quantize_per_tensor", prov.family = "quantize", prov.aten = "quantized_decomposed.quantize_per_tensor.default", prov.orig_dtype = "int8", prov.int8_conversion = 0 : i64} : (tensor<2x8xf32>, tensor<f32>, tensor<i64>) -> tensor<2x8xi8>
    %9 = "tensor.empty"() {prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.original_sites = ["transpose"], prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : () -> tensor<8x8xi8>
    %10 = "linalg.transpose"(%2, %9) <{permutation = array<i64: 1, 0>}> ({
    ^bb0(%11: i8, %12: i8):
      "linalg.yield"(%11) : (i8) -> ()
    }) {prov.region_id = "permute_0", prov._pattern_hint = "permute", prov.op = "permute", prov.family = "layout", prov.original_sites = ["transpose"], prov.aten = "aten.permute.default", prov.orig_dtype = "int8"} : (tensor<8x8xi8>, tensor<8x8xi8>) -> tensor<8x8xi8>
    %13 = "arith.constant"() <{value = 0 : i32}> {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : () -> i32
    %14 = "tensor.splat"(%13) {prov.region_id = "matmul_0", prov.family = "contraction", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (i32) -> tensor<2x8xi32>
    %15 = "linalg.generic"(%8, %10, %14) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%16: i8, %17: i8, %18: i32):
      %19 = "arith.extsi"(%16) : (i8) -> i32
      %20 = "arith.extsi"(%17) : (i8) -> i32
      %21 = "arith.muli"(%19, %20) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %22 = "arith.addi"(%18, %21) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%22) : (i32) -> ()
    }) {prov.region_id = "matmul_0", prov.family = "contraction", prov.int_mm_lhs_dtype = "int8", prov.int_mm_rhs_dtype = "int8", prov._pattern_hint = "int_matmul", prov.op = "int_matmul", prov.original_sites = ["_int_mm"], prov.aten = "aten._int_mm.default", prov.orig_dtype = "int32"} : (tensor<2x8xi8>, tensor<8x8xi8>, tensor<2x8xi32>) -> tensor<2x8xi32>
    %23 = "tensor.empty"() {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["_to_copy"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %24 = "linalg.generic"(%15, %23) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%25: i32, %26: f32):
      %27 = "arith.sitofp"(%25) : (i32) -> f32
      "linalg.yield"(%27) : (f32) -> ()
    }) {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["_to_copy"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "float32"} : (tensor<2x8xi32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %28 = "arith.constant"() <{value = 0.0205905698 : f32}> {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> f32
    %29 = "tensor.splat"(%28) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (f32) -> tensor<2x8xf32>
    %30 = "tensor.empty"() {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %31 = "linalg.generic"(%24, %29, %30) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%32: f32, %33: f32, %34: f32):
      %35 = "arith.mulf"(%32, %33) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%35) : (f32) -> ()
    }) {prov.region_id = "mul_0", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %36 = "tensor.empty"() {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %37 = "linalg.generic"(%31, %1, %36) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%38: f32, %39: f32, %40: f32):
      %41 = "arith.mulf"(%38, %39) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%41) : (f32) -> ()
    }) {prov.region_id = "mul_1", prov._pattern_hint = "mul", prov.op = "mul", prov.family = "elementwise", prov.original_sites = ["mul_1"], prov.aten = "aten.mul.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %42 = "tensor.empty"() {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %43 = "linalg.generic"(%37, %0, %42) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%44: f32, %45: f32, %46: f32):
      %47 = "arith.addf"(%44, %45) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%47) : (f32) -> ()
    }) {prov.region_id = "add_0", prov._pattern_hint = "add", prov.op = "add", prov.family = "elementwise", prov.original_sites = ["add"], prov.aten = "aten.add.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %48 = "tensor.empty"() {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.original_sites = ["relu"], prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : () -> tensor<2x8xf32>
    %49 = "linalg.generic"(%43, %48) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%50: f32, %51: f32):
      %52 = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %53 = "arith.cmpf"(%50, %52) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
      %54 = "arith.select"(%53, %52, %50) : (i1, f32, f32) -> f32
      "linalg.yield"(%54) : (f32) -> ()
    }) {prov.region_id = "minmax_0", prov.family = "minmax", prov._pattern_hint = "minmax", prov.op = "minmax", prov.original_sites = ["relu"], prov.aten = "aten.relu.default", prov.orig_dtype = "float32"} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    "func.return"(%49) : (tensor<2x8xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()