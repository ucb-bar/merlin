// Quantized-chain source panel 0, repeated 8 times on two M streams; diagnostic only.
module {
  func.func @smolvla_chain_mxu0_repeat() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %activation_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %raw_result_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135936 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %raw_result_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136448 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %activation_0 = "atlas.virtual_restore"(%s0, %activation_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s2, %activation_1 = "atlas.virtual_restore"(%s1, %activation_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %weight_0 = "atlas.virtual_restore"(%s2, %weight_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s4, %weight_handle = "atlas.virtual_mxu_load_weight"(%s3, %weight_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s5, %acc_0_0 = "atlas.virtual_mxu_reset"(%s4, %activation_0, %weight_handle) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s6, %acc_1_0 = "atlas.virtual_mxu_reset"(%s5, %activation_1, %weight_handle) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s7, %acc_0_1 = "atlas.virtual_mxu_accumulate"(%s6, %activation_0, %weight_handle, %acc_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s8, %acc_1_1 = "atlas.virtual_mxu_accumulate"(%s7, %activation_1, %weight_handle, %acc_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %acc_0_2 = "atlas.virtual_mxu_accumulate"(%s8, %activation_0, %weight_handle, %acc_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s10, %acc_1_2 = "atlas.virtual_mxu_accumulate"(%s9, %activation_1, %weight_handle, %acc_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s11, %acc_0_3 = "atlas.virtual_mxu_accumulate"(%s10, %activation_0, %weight_handle, %acc_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s12, %acc_1_3 = "atlas.virtual_mxu_accumulate"(%s11, %activation_1, %weight_handle, %acc_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %acc_0_4 = "atlas.virtual_mxu_accumulate"(%s12, %activation_0, %weight_handle, %acc_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s14, %acc_1_4 = "atlas.virtual_mxu_accumulate"(%s13, %activation_1, %weight_handle, %acc_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s15, %acc_0_5 = "atlas.virtual_mxu_accumulate"(%s14, %activation_0, %weight_handle, %acc_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s16, %acc_1_5 = "atlas.virtual_mxu_accumulate"(%s15, %activation_1, %weight_handle, %acc_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %acc_0_6 = "atlas.virtual_mxu_accumulate"(%s16, %activation_0, %weight_handle, %acc_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s18, %acc_1_6 = "atlas.virtual_mxu_accumulate"(%s17, %activation_1, %weight_handle, %acc_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s19, %acc_0_7 = "atlas.virtual_mxu_accumulate"(%s18, %activation_0, %weight_handle, %acc_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s20, %acc_1_7 = "atlas.virtual_mxu_accumulate"(%s19, %activation_1, %weight_handle, %acc_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %raw_result_0 = "atlas.virtual_mxu_readout_bf16"(%s20, %acc_0_7) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s22 = "atlas.virtual_save"(%s21, %raw_result_0_slot, %raw_result_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s23, %raw_result_1 = "atlas.virtual_mxu_readout_bf16"(%s22, %acc_1_7) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s24 = "atlas.virtual_save"(%s23, %raw_result_1_slot, %raw_result_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s24 : !atlas.virtual_state
  }
}
