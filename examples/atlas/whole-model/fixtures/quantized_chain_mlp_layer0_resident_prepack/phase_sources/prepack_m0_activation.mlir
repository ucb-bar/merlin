// One on-device BF16 to FP8 conversion shared by all 64 expert producers.
// True-chain MLP fixture SHA256 d567373e2c787915b556a39f13d045c465af795579c7f76a56c047bada956a3f
module {
  func.func @expert_m0_activation_prepack() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197120 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197376 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197632 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197888 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_4 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198144 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_5 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198400 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_6 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198656 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_7 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198912 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_8 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199168 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_9 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199424 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_10 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199680 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_11 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199936 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_12 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200192 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_13 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200448 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_14 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200704 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_15 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200960 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_16 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201216 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_17 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201472 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_18 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201728 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_19 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201984 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_20 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202240 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_21 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202496 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_22 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202752 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2 = "atlas.virtual_save"(%s1, %p_slot_0, %p0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s3, %a1 = "atlas.virtual_restore"(%s2, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s4 = "atlas.virtual_save"(%s3, %p_slot_1, %p1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s5, %a2 = "atlas.virtual_restore"(%s4, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p2 = "atlas.virtual_pack_fp8"(%a2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6 = "atlas.virtual_save"(%s5, %p_slot_2, %p2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s7, %a3 = "atlas.virtual_restore"(%s6, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p3 = "atlas.virtual_pack_fp8"(%a3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s8 = "atlas.virtual_save"(%s7, %p_slot_3, %p3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s9, %a4 = "atlas.virtual_restore"(%s8, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p4 = "atlas.virtual_pack_fp8"(%a4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10 = "atlas.virtual_save"(%s9, %p_slot_4, %p4) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s11, %a5 = "atlas.virtual_restore"(%s10, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p5 = "atlas.virtual_pack_fp8"(%a5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s12 = "atlas.virtual_save"(%s11, %p_slot_5, %p5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s13, %a6 = "atlas.virtual_restore"(%s12, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p6 = "atlas.virtual_pack_fp8"(%a6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14 = "atlas.virtual_save"(%s13, %p_slot_6, %p6) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s15, %a7 = "atlas.virtual_restore"(%s14, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p7 = "atlas.virtual_pack_fp8"(%a7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s16 = "atlas.virtual_save"(%s15, %p_slot_7, %p7) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s17, %a8 = "atlas.virtual_restore"(%s16, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p8 = "atlas.virtual_pack_fp8"(%a8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18 = "atlas.virtual_save"(%s17, %p_slot_8, %p8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s19, %a9 = "atlas.virtual_restore"(%s18, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p9 = "atlas.virtual_pack_fp8"(%a9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s20 = "atlas.virtual_save"(%s19, %p_slot_9, %p9) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s21, %a10 = "atlas.virtual_restore"(%s20, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p10 = "atlas.virtual_pack_fp8"(%a10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22 = "atlas.virtual_save"(%s21, %p_slot_10, %p10) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s23, %a11 = "atlas.virtual_restore"(%s22, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p11 = "atlas.virtual_pack_fp8"(%a11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s24 = "atlas.virtual_save"(%s23, %p_slot_11, %p11) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s25, %a12 = "atlas.virtual_restore"(%s24, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p12 = "atlas.virtual_pack_fp8"(%a12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26 = "atlas.virtual_save"(%s25, %p_slot_12, %p12) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s27, %a13 = "atlas.virtual_restore"(%s26, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p13 = "atlas.virtual_pack_fp8"(%a13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s28 = "atlas.virtual_save"(%s27, %p_slot_13, %p13) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s29, %a14 = "atlas.virtual_restore"(%s28, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p14 = "atlas.virtual_pack_fp8"(%a14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30 = "atlas.virtual_save"(%s29, %p_slot_14, %p14) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s31, %a15 = "atlas.virtual_restore"(%s30, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p15 = "atlas.virtual_pack_fp8"(%a15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s32 = "atlas.virtual_save"(%s31, %p_slot_15, %p15) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s33, %a16 = "atlas.virtual_restore"(%s32, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p16 = "atlas.virtual_pack_fp8"(%a16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34 = "atlas.virtual_save"(%s33, %p_slot_16, %p16) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s35, %a17 = "atlas.virtual_restore"(%s34, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p17 = "atlas.virtual_pack_fp8"(%a17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s36 = "atlas.virtual_save"(%s35, %p_slot_17, %p17) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s37, %a18 = "atlas.virtual_restore"(%s36, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p18 = "atlas.virtual_pack_fp8"(%a18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38 = "atlas.virtual_save"(%s37, %p_slot_18, %p18) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s39, %a19 = "atlas.virtual_restore"(%s38, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p19 = "atlas.virtual_pack_fp8"(%a19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s40 = "atlas.virtual_save"(%s39, %p_slot_19, %p19) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s41, %a20 = "atlas.virtual_restore"(%s40, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p20 = "atlas.virtual_pack_fp8"(%a20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42 = "atlas.virtual_save"(%s41, %p_slot_20, %p20) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s43, %a21 = "atlas.virtual_restore"(%s42, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p21 = "atlas.virtual_pack_fp8"(%a21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s44 = "atlas.virtual_save"(%s43, %p_slot_21, %p21) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s45, %a22 = "atlas.virtual_restore"(%s44, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p22 = "atlas.virtual_pack_fp8"(%a22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46 = "atlas.virtual_save"(%s45, %p_slot_22, %p22) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    return %s46 : !atlas.virtual_state
  }
}
