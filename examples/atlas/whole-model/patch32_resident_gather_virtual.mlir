// Source-derived SmolVLA patch Conv2d: one K32 partial panel, no bias.
// Raw BF16 image-strip input is gathered on Atlas into a BF16 scratch tile.
module {
  func.func @smolvla_patch32_gather() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %strip_slot = "atlas.virtual_slot"() {kind = "raw", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %panel_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %weight_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %packed_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136448 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %output_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %zero = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %s1 = "atlas.virtual_save"(%s0, %panel_slot, %zero) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %index0 = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    cf.br ^loop(%s1, %index0 : !atlas.virtual_state, i32)
  ^loop(%loop_state: !atlas.virtual_state, %index: i32):
    %limit = arith.constant 512 : i32
    %more = arith.cmpi ult, %index, %limit : i32
    cf.cond_br %more, ^body(%loop_state, %index : !atlas.virtual_state, i32), ^done(%loop_state : !atlas.virtual_state)
  ^body(%body_state: !atlas.virtual_state, %body_index: i32):
    %mask511 = arith.constant 511 : i32
    %bounded = arith.andi %body_index, %mask511 : i32
    %s2, %word = "atlas.virtual_slot_load"(%body_state, %strip_slot, %bounded) {kind = "lw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %s3 = "atlas.virtual_slot_store"(%s2, %panel_slot, %word, %bounded) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    %next = arith.addi %body_index, %one : i32
    cf.br ^loop(%s3, %next : !atlas.virtual_state, i32)
  ^done(%done_state: !atlas.virtual_state):
    %s4, %panel = "atlas.virtual_restore"(%done_state, %panel_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed = "atlas.virtual_pack_fp8"(%panel) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s5 = "atlas.virtual_save"(%s4, %packed_slot, %packed) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s6, %weight = "atlas.virtual_restore"(%s5, %weight_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %weight_handle = "atlas.virtual_mxu_load_weight"(%s6, %weight) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc = "atlas.virtual_mxu_reset"(%s7, %packed, %weight_handle) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %raw = "atlas.virtual_mxu_readout_bf16"(%s8, %acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_scale = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %output = "atlas.virtual_vpu_binary"(%raw, %restore_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s10 = "atlas.virtual_save"(%s9, %output_slot, %output) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s10 : !atlas.virtual_state
  }
}
