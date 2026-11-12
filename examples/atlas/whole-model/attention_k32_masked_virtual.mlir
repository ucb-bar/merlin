// Source-derived SmolVLA head 0, query rows 0:32, reduction 0:32,
// keys 96:128, value columns 0:32. This is a partial contraction.
// Q is BF16 and packed on Atlas; K^T, V and the real prefix mask are staged
// in resident VMEM. All QK, softmax and PV numerical intermediates stay on Atlas.
module {
  func.func @smolvla_attention_k32_masked() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %q_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136704 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136960 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137472 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %q_bf16 = "atlas.virtual_restore"(%s0, %q_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %k = "atlas.virtual_restore"(%s1, %k_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %mask = "atlas.virtual_restore"(%s2, %mask_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s4, %v = "atlas.virtual_restore"(%s3, %v_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %q = "atlas.virtual_pack_fp8"(%q_bf16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s5, %kw = "atlas.virtual_mxu_load_weight"(%s4, %k) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s6, %qk_acc = "atlas.virtual_mxu_reset"(%s5, %q, %kw) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s7, %qk_raw = "atlas.virtual_mxu_readout_bf16"(%s6, %qk_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %qk_scale = "atlas.virtual_vpu_splat"() {bits = 14720 : i32} : () -> !atlas.virtual_bf16
    %scores = "atlas.virtual_vpu_binary"(%qk_raw, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %masked = "atlas.virtual_vpu_binary"(%scores, %mask) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %row_max = "atlas.virtual_vpu_reduce"(%masked) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered = "atlas.virtual_vpu_binary"(%masked, %row_max) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %softmax_scale = "atlas.virtual_vpu_splat"() {bits = 15929 : i32} : () -> !atlas.virtual_bf16
    %log2_scores = "atlas.virtual_vpu_binary"(%centered, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp_scores = "atlas.virtual_vpu_unary"(%log2_scores) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %row_sum = "atlas.virtual_vpu_reduce"(%exp_scores) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %reciprocal = "atlas.virtual_vpu_unary"(%row_sum) {kind = "recip"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %p = "atlas.virtual_vpu_binary"(%exp_scores, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s7a = "atlas.virtual_save"(%s7, %p_bf16_slot, %p) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p8 = "atlas.virtual_pack_fp8"(%p) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s8 = "atlas.virtual_save"(%s7a, %p_slot, %p8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s9, %vw = "atlas.virtual_mxu_load_weight"(%s8, %v) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s10, %pv_acc = "atlas.virtual_mxu_reset"(%s9, %p8, %vw) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s11, %pv_raw = "atlas.virtual_mxu_readout_bf16"(%s10, %pv_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %pv_scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %out = "atlas.virtual_vpu_binary"(%pv_raw, %pv_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s12 = "atlas.virtual_save"(%s11, %out_slot, %out) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s12 : !atlas.virtual_state
  }
}
