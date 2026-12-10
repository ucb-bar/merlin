"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<6xf8E4M3FN>) -> tensor<6xbf16>, arg_attrs = [{prov.arg_name = "x", prov.arg_kind = "input"}]}> ({
  ^bb0(%0: tensor<6xf8E4M3FN>):
    %1 = "tensor.empty"() {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["to"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "bfloat16"} : () -> tensor<6xbf16>
    %2 = "linalg.generic"(%0, %1) <{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%3: f8E4M3FN, %4: bf16):
      %5 = "arith.extf"(%3) : (f8E4M3FN) -> bf16
      "linalg.yield"(%5) : (bf16) -> ()
    }) {prov.region_id = "dtype_cast_0", prov._pattern_hint = "dtype_cast", prov.op = "dtype_cast", prov.family = "cast", prov.original_sites = ["to"], prov.aten = "aten._to_copy.default", prov.orig_dtype = "bfloat16"} : (tensor<6xf8E4M3FN>, tensor<6xbf16>) -> tensor<6xbf16>
    "func.return"(%2) : (tensor<6xbf16>) -> ()
  }) : () -> ()
}) {prov.level = "linalg-on-tensors"} : () -> ()