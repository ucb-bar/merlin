// Quantized-chain source panel 0, repeated 1 times on two M streams; diagnostic only.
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
    %s7, %raw_result_0 = "atlas.virtual_mxu_readout_bf16"(%s6, %acc_0_0) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s8 = "atlas.virtual_save"(%s7, %raw_result_0_slot, %raw_result_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s9, %raw_result_1 = "atlas.virtual_mxu_readout_bf16"(%s8, %acc_1_0) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s10 = "atlas.virtual_save"(%s9, %raw_result_1_slot, %raw_result_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s10 : !atlas.virtual_state
  }
}
