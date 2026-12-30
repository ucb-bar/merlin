"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2x8xf32>) -> tensor<2x4xf32>}> ({
  ^bb0(%0: tensor<2x8xf32>):
    %1 = "tensor.extract_slice"(%0) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 2, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {prov.region_id = "slice_0", prov.family = "layout", prov._pattern_hint = "slice", prov.op = "slice", prov.original_sites = ["slice_1"], prov.aten = "aten.slice.Tensor", prov.orig_dtype = "float32"} : (tensor<2x8xf32>) -> tensor<2x4xf32>
    "func.return"(%1) : (tensor<2x4xf32>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()