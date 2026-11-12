// Ordered down K128 from 4 on-device BF16 SiLU x up tiles.
// Down weight fixture sha256 c801514021d1db8749f9e842f4e27486fa1ffdb20ff6632ad7edaac56abe7ceb
module {
  func.func @expert_down_k128() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160512 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161024 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161536 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162048 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %y_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158976 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s1, %a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %w0 = "atlas.virtual_restore"(%s1, %w_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %m0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %p0, %m0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %a1 = "atlas.virtual_restore"(%s4, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %w1 = "atlas.virtual_restore"(%s5, %w_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %m1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %p1, %m1, %acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %a2 = "atlas.virtual_restore"(%s8, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p2 = "atlas.virtual_pack_fp8"(%a2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10, %w2 = "atlas.virtual_restore"(%s9, %w_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s11, %m2 = "atlas.virtual_mxu_load_weight"(%s10, %w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %acc2 = "atlas.virtual_mxu_accumulate"(%s11, %p2, %m2, %acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %a3 = "atlas.virtual_restore"(%s12, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p3 = "atlas.virtual_pack_fp8"(%a3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %w3 = "atlas.virtual_restore"(%s13, %w_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %m3 = "atlas.virtual_mxu_load_weight"(%s14, %w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %acc3 = "atlas.virtual_mxu_accumulate"(%s15, %p3, %m3, %acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %dot = "atlas.virtual_mxu_readout_bf16"(%s16, %acc3) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scaled = "atlas.virtual_vpu_binary"(%dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s18 = "atlas.virtual_save"(%s17, %y_slot, %scaled) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s18 : !atlas.virtual_state
  }
}
