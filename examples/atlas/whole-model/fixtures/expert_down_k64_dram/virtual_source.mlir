// Pretrained down M32/N32/K64; dram virtual boundary.
// Source fixture sha256 c801514021d1db8749f9e842f4e27486fa1ffdb20ff6632ad7edaac56abe7ceb
module {
  func.func @expert_down_k64() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2416181248 : i64} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %s1, %a0 = "atlas.virtual_input_bf16"(%s0) {index = 0 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %w0 = "atlas.virtual_input_fp8"(%s1) {index = 1 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %weight0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %packed0, %weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %a1 = "atlas.virtual_input_bf16"(%s4) {index = 2 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s6, %w1 = "atlas.virtual_input_fp8"(%s5) {index = 3 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s7, %weight1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %packed1, %weight1, %acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %dot = "atlas.virtual_mxu_readout_bf16"(%s8, %acc1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %factor = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %y = "atlas.virtual_vpu_binary"(%dot, %factor) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s10 = "atlas.virtual_output_bf16"(%s9, %y) {index = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s10 : !atlas.virtual_state
  }
}
