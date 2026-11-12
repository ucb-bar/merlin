// Ordered K64 down reduction from two on-device SiLU x up BF16 tiles.
module {
  func.func @expert_connected_down_k64() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160512 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162048 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %y_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158976 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s1, %a0 = "atlas.virtual_restore"(%s0, %a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %w0 = "atlas.virtual_restore"(%s1, %w0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %m0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %p0, %m0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %a1 = "atlas.virtual_restore"(%s4, %a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %w1 = "atlas.virtual_restore"(%s5, %w1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %m1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %p1, %m1, %acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %dot = "atlas.virtual_mxu_readout_bf16"(%s8, %acc1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scaled = "atlas.virtual_vpu_binary"(%dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s10 = "atlas.virtual_save"(%s9, %y_slot, %scaled) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s10 : !atlas.virtual_state
  }
}
