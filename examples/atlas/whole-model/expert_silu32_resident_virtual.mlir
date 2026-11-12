module {
  func.func @expert_silu32() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %gate_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %up_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %gate = "atlas.virtual_restore"(%s0, %gate_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %up = "atlas.virtual_restore"(%s1, %up_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %half = "atlas.virtual_vpu_splat"() {bits = 16128 : i32} : () -> !atlas.virtual_bf16
    %one = "atlas.virtual_vpu_splat"() {bits = 16256 : i32} : () -> !atlas.virtual_bf16
    %g2 = "atlas.virtual_vpu_binary"(%gate, %half) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %t = "atlas.virtual_vpu_unary"(%g2) {kind = "tanh"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %q = "atlas.virtual_vpu_binary"(%one, %t) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %silu = "atlas.virtual_vpu_binary"(%g2, %q) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %y = "atlas.virtual_vpu_binary"(%silu, %up) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s3 = "atlas.virtual_save"(%s2, %out_slot, %y) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s3 : !atlas.virtual_state
  }
}
