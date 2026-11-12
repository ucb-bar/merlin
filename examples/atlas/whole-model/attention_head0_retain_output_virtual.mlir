// Keep first32 head-0 attention output rows before Q-tail overwrites out0/out1.
// Source and destination are resident VMEM; no host numerical transfer.
module {
  func.func @smolvla_head0_retain_first_output() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %out0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %out1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %retained0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 225280 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %retained1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 225792 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %out0 = "atlas.virtual_restore"(%s0, %out0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2 = "atlas.virtual_save"(%s1, %retained0_slot, %out0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s3, %out1 = "atlas.virtual_restore"(%s2, %out1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s4 = "atlas.virtual_save"(%s3, %retained1_slot, %out1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s4 : !atlas.virtual_state
  }
}
