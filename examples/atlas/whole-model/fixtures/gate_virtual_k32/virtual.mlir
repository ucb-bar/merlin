// Source-derived SmolVLA gate. Logical SSA and pinned resident VMEM; no machine ops.
module {
  func.func @smolvla_gate() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %activation_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135936 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %activation_0 = "atlas.virtual_restore"(%s0, %activation_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %weight_0 = "atlas.virtual_restore"(%s1, %weight_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_0 = "atlas.virtual_pack_fp8"(%activation_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %weight_handle_0 = "atlas.virtual_mxu_load_weight"(%s2, %weight_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc_0 = "atlas.virtual_mxu_reset"(%s3, %packed_0, %weight_handle_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %raw_result = "atlas.virtual_mxu_readout_bf16"(%s4, %acc_0) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %gate_output = "atlas.virtual_vpu_binary"(%raw_result, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s6 = "atlas.virtual_save"(%s5, %gate_output_slot, %gate_output) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s6 : !atlas.virtual_state
  }
}
