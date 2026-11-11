// Pretrained prefix K rows32:64/head0 N64, complete K960.
// BF16 RoPE positions32:63; packed outputs feed attention k1_0/k1_1.
module {
  func.func @smolvla_prefix_k_projection_rope_next32() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %k0_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138496 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %k1_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138752 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %a0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161280 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161792 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162304 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a23_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162816 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a24_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163328 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a25_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163840 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a26_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164352 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a27_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164864 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a28_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a29_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_23_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_24_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_25_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_26_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_27_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_28_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w0_29_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176128 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176640 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178176 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178688 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_23_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_24_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_25_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_26_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_27_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_28_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w1_29_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %cos_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 181760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %sin_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %pre0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182784 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %pre1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 183296 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %restore_scale = "atlas.virtual_vpu_splat"() {bits = 14720 : i32} : () -> !atlas.virtual_bf16
    %s1, %activation_0_0 = "atlas.virtual_restore"(%s0, %a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_0 = "atlas.virtual_pack_fp8"(%activation_0_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %w0_0 = "atlas.virtual_restore"(%s1, %w0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %weight_0_0 = "atlas.virtual_mxu_load_weight"(%s2, %w0_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc_0_0 = "atlas.virtual_mxu_reset"(%s3, %a_fp8_0_0, %weight_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %activation_0_1 = "atlas.virtual_restore"(%s4, %a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_1 = "atlas.virtual_pack_fp8"(%activation_0_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %w0_1 = "atlas.virtual_restore"(%s5, %w0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %weight_0_1 = "atlas.virtual_mxu_load_weight"(%s6, %w0_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc_0_1 = "atlas.virtual_mxu_accumulate"(%s7, %a_fp8_0_1, %weight_0_1, %acc_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %activation_0_2 = "atlas.virtual_restore"(%s8, %a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_2 = "atlas.virtual_pack_fp8"(%activation_0_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10, %w0_2 = "atlas.virtual_restore"(%s9, %w0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s11, %weight_0_2 = "atlas.virtual_mxu_load_weight"(%s10, %w0_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %acc_0_2 = "atlas.virtual_mxu_accumulate"(%s11, %a_fp8_0_2, %weight_0_2, %acc_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %activation_0_3 = "atlas.virtual_restore"(%s12, %a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_3 = "atlas.virtual_pack_fp8"(%activation_0_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %w0_3 = "atlas.virtual_restore"(%s13, %w0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %weight_0_3 = "atlas.virtual_mxu_load_weight"(%s14, %w0_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %acc_0_3 = "atlas.virtual_mxu_accumulate"(%s15, %a_fp8_0_3, %weight_0_3, %acc_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %activation_0_4 = "atlas.virtual_restore"(%s16, %a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_4 = "atlas.virtual_pack_fp8"(%activation_0_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18, %w0_4 = "atlas.virtual_restore"(%s17, %w0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s19, %weight_0_4 = "atlas.virtual_mxu_load_weight"(%s18, %w0_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %acc_0_4 = "atlas.virtual_mxu_accumulate"(%s19, %a_fp8_0_4, %weight_0_4, %acc_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %activation_0_5 = "atlas.virtual_restore"(%s20, %a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_5 = "atlas.virtual_pack_fp8"(%activation_0_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22, %w0_5 = "atlas.virtual_restore"(%s21, %w0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %weight_0_5 = "atlas.virtual_mxu_load_weight"(%s22, %w0_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %acc_0_5 = "atlas.virtual_mxu_accumulate"(%s23, %a_fp8_0_5, %weight_0_5, %acc_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %activation_0_6 = "atlas.virtual_restore"(%s24, %a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_6 = "atlas.virtual_pack_fp8"(%activation_0_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26, %w0_6 = "atlas.virtual_restore"(%s25, %w0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %weight_0_6 = "atlas.virtual_mxu_load_weight"(%s26, %w0_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %acc_0_6 = "atlas.virtual_mxu_accumulate"(%s27, %a_fp8_0_6, %weight_0_6, %acc_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %activation_0_7 = "atlas.virtual_restore"(%s28, %a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_7 = "atlas.virtual_pack_fp8"(%activation_0_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30, %w0_7 = "atlas.virtual_restore"(%s29, %w0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %weight_0_7 = "atlas.virtual_mxu_load_weight"(%s30, %w0_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %acc_0_7 = "atlas.virtual_mxu_accumulate"(%s31, %a_fp8_0_7, %weight_0_7, %acc_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %activation_0_8 = "atlas.virtual_restore"(%s32, %a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_8 = "atlas.virtual_pack_fp8"(%activation_0_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34, %w0_8 = "atlas.virtual_restore"(%s33, %w0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s35, %weight_0_8 = "atlas.virtual_mxu_load_weight"(%s34, %w0_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %acc_0_8 = "atlas.virtual_mxu_accumulate"(%s35, %a_fp8_0_8, %weight_0_8, %acc_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %activation_0_9 = "atlas.virtual_restore"(%s36, %a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_9 = "atlas.virtual_pack_fp8"(%activation_0_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38, %w0_9 = "atlas.virtual_restore"(%s37, %w0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s39, %weight_0_9 = "atlas.virtual_mxu_load_weight"(%s38, %w0_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %acc_0_9 = "atlas.virtual_mxu_accumulate"(%s39, %a_fp8_0_9, %weight_0_9, %acc_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %activation_0_10 = "atlas.virtual_restore"(%s40, %a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_10 = "atlas.virtual_pack_fp8"(%activation_0_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42, %w0_10 = "atlas.virtual_restore"(%s41, %w0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s43, %weight_0_10 = "atlas.virtual_mxu_load_weight"(%s42, %w0_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %acc_0_10 = "atlas.virtual_mxu_accumulate"(%s43, %a_fp8_0_10, %weight_0_10, %acc_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %activation_0_11 = "atlas.virtual_restore"(%s44, %a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_11 = "atlas.virtual_pack_fp8"(%activation_0_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46, %w0_11 = "atlas.virtual_restore"(%s45, %w0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s47, %weight_0_11 = "atlas.virtual_mxu_load_weight"(%s46, %w0_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %acc_0_11 = "atlas.virtual_mxu_accumulate"(%s47, %a_fp8_0_11, %weight_0_11, %acc_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %activation_0_12 = "atlas.virtual_restore"(%s48, %a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_12 = "atlas.virtual_pack_fp8"(%activation_0_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s50, %w0_12 = "atlas.virtual_restore"(%s49, %w0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %weight_0_12 = "atlas.virtual_mxu_load_weight"(%s50, %w0_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %acc_0_12 = "atlas.virtual_mxu_accumulate"(%s51, %a_fp8_0_12, %weight_0_12, %acc_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %activation_0_13 = "atlas.virtual_restore"(%s52, %a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_13 = "atlas.virtual_pack_fp8"(%activation_0_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54, %w0_13 = "atlas.virtual_restore"(%s53, %w0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %weight_0_13 = "atlas.virtual_mxu_load_weight"(%s54, %w0_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc_0_13 = "atlas.virtual_mxu_accumulate"(%s55, %a_fp8_0_13, %weight_0_13, %acc_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %activation_0_14 = "atlas.virtual_restore"(%s56, %a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_14 = "atlas.virtual_pack_fp8"(%activation_0_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58, %w0_14 = "atlas.virtual_restore"(%s57, %w0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %weight_0_14 = "atlas.virtual_mxu_load_weight"(%s58, %w0_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %acc_0_14 = "atlas.virtual_mxu_accumulate"(%s59, %a_fp8_0_14, %weight_0_14, %acc_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %activation_0_15 = "atlas.virtual_restore"(%s60, %a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_15 = "atlas.virtual_pack_fp8"(%activation_0_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %w0_15 = "atlas.virtual_restore"(%s61, %w0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s63, %weight_0_15 = "atlas.virtual_mxu_load_weight"(%s62, %w0_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %acc_0_15 = "atlas.virtual_mxu_accumulate"(%s63, %a_fp8_0_15, %weight_0_15, %acc_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %activation_0_16 = "atlas.virtual_restore"(%s64, %a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_16 = "atlas.virtual_pack_fp8"(%activation_0_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s66, %w0_16 = "atlas.virtual_restore"(%s65, %w0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s67, %weight_0_16 = "atlas.virtual_mxu_load_weight"(%s66, %w0_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %acc_0_16 = "atlas.virtual_mxu_accumulate"(%s67, %a_fp8_0_16, %weight_0_16, %acc_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %activation_0_17 = "atlas.virtual_restore"(%s68, %a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_17 = "atlas.virtual_pack_fp8"(%activation_0_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s70, %w0_17 = "atlas.virtual_restore"(%s69, %w0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s71, %weight_0_17 = "atlas.virtual_mxu_load_weight"(%s70, %w0_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %acc_0_17 = "atlas.virtual_mxu_accumulate"(%s71, %a_fp8_0_17, %weight_0_17, %acc_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %activation_0_18 = "atlas.virtual_restore"(%s72, %a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_18 = "atlas.virtual_pack_fp8"(%activation_0_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s74, %w0_18 = "atlas.virtual_restore"(%s73, %w0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s75, %weight_0_18 = "atlas.virtual_mxu_load_weight"(%s74, %w0_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %acc_0_18 = "atlas.virtual_mxu_accumulate"(%s75, %a_fp8_0_18, %weight_0_18, %acc_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %activation_0_19 = "atlas.virtual_restore"(%s76, %a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_19 = "atlas.virtual_pack_fp8"(%activation_0_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s78, %w0_19 = "atlas.virtual_restore"(%s77, %w0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %weight_0_19 = "atlas.virtual_mxu_load_weight"(%s78, %w0_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %acc_0_19 = "atlas.virtual_mxu_accumulate"(%s79, %a_fp8_0_19, %weight_0_19, %acc_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %activation_0_20 = "atlas.virtual_restore"(%s80, %a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_20 = "atlas.virtual_pack_fp8"(%activation_0_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s82, %w0_20 = "atlas.virtual_restore"(%s81, %w0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %weight_0_20 = "atlas.virtual_mxu_load_weight"(%s82, %w0_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %acc_0_20 = "atlas.virtual_mxu_accumulate"(%s83, %a_fp8_0_20, %weight_0_20, %acc_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %activation_0_21 = "atlas.virtual_restore"(%s84, %a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_21 = "atlas.virtual_pack_fp8"(%activation_0_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %w0_21 = "atlas.virtual_restore"(%s85, %w0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %weight_0_21 = "atlas.virtual_mxu_load_weight"(%s86, %w0_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc_0_21 = "atlas.virtual_mxu_accumulate"(%s87, %a_fp8_0_21, %weight_0_21, %acc_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %activation_0_22 = "atlas.virtual_restore"(%s88, %a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_22 = "atlas.virtual_pack_fp8"(%activation_0_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s90, %w0_22 = "atlas.virtual_restore"(%s89, %w0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s91, %weight_0_22 = "atlas.virtual_mxu_load_weight"(%s90, %w0_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %acc_0_22 = "atlas.virtual_mxu_accumulate"(%s91, %a_fp8_0_22, %weight_0_22, %acc_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %activation_0_23 = "atlas.virtual_restore"(%s92, %a23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_23 = "atlas.virtual_pack_fp8"(%activation_0_23) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s94, %w0_23 = "atlas.virtual_restore"(%s93, %w0_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s95, %weight_0_23 = "atlas.virtual_mxu_load_weight"(%s94, %w0_23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s96, %acc_0_23 = "atlas.virtual_mxu_accumulate"(%s95, %a_fp8_0_23, %weight_0_23, %acc_0_22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %activation_0_24 = "atlas.virtual_restore"(%s96, %a24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_24 = "atlas.virtual_pack_fp8"(%activation_0_24) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s98, %w0_24 = "atlas.virtual_restore"(%s97, %w0_24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s99, %weight_0_24 = "atlas.virtual_mxu_load_weight"(%s98, %w0_24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s100, %acc_0_24 = "atlas.virtual_mxu_accumulate"(%s99, %a_fp8_0_24, %weight_0_24, %acc_0_23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s101, %activation_0_25 = "atlas.virtual_restore"(%s100, %a25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_25 = "atlas.virtual_pack_fp8"(%activation_0_25) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s102, %w0_25 = "atlas.virtual_restore"(%s101, %w0_25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s103, %weight_0_25 = "atlas.virtual_mxu_load_weight"(%s102, %w0_25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s104, %acc_0_25 = "atlas.virtual_mxu_accumulate"(%s103, %a_fp8_0_25, %weight_0_25, %acc_0_24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s105, %activation_0_26 = "atlas.virtual_restore"(%s104, %a26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_26 = "atlas.virtual_pack_fp8"(%activation_0_26) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s106, %w0_26 = "atlas.virtual_restore"(%s105, %w0_26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s107, %weight_0_26 = "atlas.virtual_mxu_load_weight"(%s106, %w0_26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s108, %acc_0_26 = "atlas.virtual_mxu_accumulate"(%s107, %a_fp8_0_26, %weight_0_26, %acc_0_25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %activation_0_27 = "atlas.virtual_restore"(%s108, %a27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_27 = "atlas.virtual_pack_fp8"(%activation_0_27) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s110, %w0_27 = "atlas.virtual_restore"(%s109, %w0_27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %weight_0_27 = "atlas.virtual_mxu_load_weight"(%s110, %w0_27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %acc_0_27 = "atlas.virtual_mxu_accumulate"(%s111, %a_fp8_0_27, %weight_0_27, %acc_0_26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %activation_0_28 = "atlas.virtual_restore"(%s112, %a28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_28 = "atlas.virtual_pack_fp8"(%activation_0_28) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s114, %w0_28 = "atlas.virtual_restore"(%s113, %w0_28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %weight_0_28 = "atlas.virtual_mxu_load_weight"(%s114, %w0_28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %acc_0_28 = "atlas.virtual_mxu_accumulate"(%s115, %a_fp8_0_28, %weight_0_28, %acc_0_27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %activation_0_29 = "atlas.virtual_restore"(%s116, %a29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_0_29 = "atlas.virtual_pack_fp8"(%activation_0_29) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s118, %w0_29 = "atlas.virtual_restore"(%s117, %w0_29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s119, %weight_0_29 = "atlas.virtual_mxu_load_weight"(%s118, %w0_29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s120, %acc_0_29 = "atlas.virtual_mxu_accumulate"(%s119, %a_fp8_0_29, %weight_0_29, %acc_0_28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %raw_0 = "atlas.virtual_mxu_readout_bf16"(%s120, %acc_0_29) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %pre_rope_0 = "atlas.virtual_vpu_binary"(%raw_0, %restore_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s122 = "atlas.virtual_save"(%s121, %pre0_slot, %pre_rope_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s123, %activation_1_0 = "atlas.virtual_restore"(%s122, %a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_0 = "atlas.virtual_pack_fp8"(%activation_1_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s124, %w1_0 = "atlas.virtual_restore"(%s123, %w1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %weight_1_0 = "atlas.virtual_mxu_load_weight"(%s124, %w1_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %acc_1_0 = "atlas.virtual_mxu_reset"(%s125, %a_fp8_1_0, %weight_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %activation_1_1 = "atlas.virtual_restore"(%s126, %a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_1 = "atlas.virtual_pack_fp8"(%activation_1_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s128, %w1_1 = "atlas.virtual_restore"(%s127, %w1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %weight_1_1 = "atlas.virtual_mxu_load_weight"(%s128, %w1_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %acc_1_1 = "atlas.virtual_mxu_accumulate"(%s129, %a_fp8_1_1, %weight_1_1, %acc_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %activation_1_2 = "atlas.virtual_restore"(%s130, %a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_2 = "atlas.virtual_pack_fp8"(%activation_1_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s132, %w1_2 = "atlas.virtual_restore"(%s131, %w1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s133, %weight_1_2 = "atlas.virtual_mxu_load_weight"(%s132, %w1_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %acc_1_2 = "atlas.virtual_mxu_accumulate"(%s133, %a_fp8_1_2, %weight_1_2, %acc_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %activation_1_3 = "atlas.virtual_restore"(%s134, %a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_3 = "atlas.virtual_pack_fp8"(%activation_1_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s136, %w1_3 = "atlas.virtual_restore"(%s135, %w1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s137, %weight_1_3 = "atlas.virtual_mxu_load_weight"(%s136, %w1_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s138, %acc_1_3 = "atlas.virtual_mxu_accumulate"(%s137, %a_fp8_1_3, %weight_1_3, %acc_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s139, %activation_1_4 = "atlas.virtual_restore"(%s138, %a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_4 = "atlas.virtual_pack_fp8"(%activation_1_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s140, %w1_4 = "atlas.virtual_restore"(%s139, %w1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s141, %weight_1_4 = "atlas.virtual_mxu_load_weight"(%s140, %w1_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s142, %acc_1_4 = "atlas.virtual_mxu_accumulate"(%s141, %a_fp8_1_4, %weight_1_4, %acc_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s143, %activation_1_5 = "atlas.virtual_restore"(%s142, %a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_5 = "atlas.virtual_pack_fp8"(%activation_1_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s144, %w1_5 = "atlas.virtual_restore"(%s143, %w1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s145, %weight_1_5 = "atlas.virtual_mxu_load_weight"(%s144, %w1_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s146, %acc_1_5 = "atlas.virtual_mxu_accumulate"(%s145, %a_fp8_1_5, %weight_1_5, %acc_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s147, %activation_1_6 = "atlas.virtual_restore"(%s146, %a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_6 = "atlas.virtual_pack_fp8"(%activation_1_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s148, %w1_6 = "atlas.virtual_restore"(%s147, %w1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s149, %weight_1_6 = "atlas.virtual_mxu_load_weight"(%s148, %w1_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s150, %acc_1_6 = "atlas.virtual_mxu_accumulate"(%s149, %a_fp8_1_6, %weight_1_6, %acc_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s151, %activation_1_7 = "atlas.virtual_restore"(%s150, %a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_7 = "atlas.virtual_pack_fp8"(%activation_1_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s152, %w1_7 = "atlas.virtual_restore"(%s151, %w1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %weight_1_7 = "atlas.virtual_mxu_load_weight"(%s152, %w1_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %acc_1_7 = "atlas.virtual_mxu_accumulate"(%s153, %a_fp8_1_7, %weight_1_7, %acc_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %activation_1_8 = "atlas.virtual_restore"(%s154, %a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_8 = "atlas.virtual_pack_fp8"(%activation_1_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s156, %w1_8 = "atlas.virtual_restore"(%s155, %w1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %weight_1_8 = "atlas.virtual_mxu_load_weight"(%s156, %w1_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %acc_1_8 = "atlas.virtual_mxu_accumulate"(%s157, %a_fp8_1_8, %weight_1_8, %acc_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %activation_1_9 = "atlas.virtual_restore"(%s158, %a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_9 = "atlas.virtual_pack_fp8"(%activation_1_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s160, %w1_9 = "atlas.virtual_restore"(%s159, %w1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s161, %weight_1_9 = "atlas.virtual_mxu_load_weight"(%s160, %w1_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s162, %acc_1_9 = "atlas.virtual_mxu_accumulate"(%s161, %a_fp8_1_9, %weight_1_9, %acc_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s163, %activation_1_10 = "atlas.virtual_restore"(%s162, %a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_10 = "atlas.virtual_pack_fp8"(%activation_1_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s164, %w1_10 = "atlas.virtual_restore"(%s163, %w1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s165, %weight_1_10 = "atlas.virtual_mxu_load_weight"(%s164, %w1_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s166, %acc_1_10 = "atlas.virtual_mxu_accumulate"(%s165, %a_fp8_1_10, %weight_1_10, %acc_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %activation_1_11 = "atlas.virtual_restore"(%s166, %a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_11 = "atlas.virtual_pack_fp8"(%activation_1_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s168, %w1_11 = "atlas.virtual_restore"(%s167, %w1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s169, %weight_1_11 = "atlas.virtual_mxu_load_weight"(%s168, %w1_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s170, %acc_1_11 = "atlas.virtual_mxu_accumulate"(%s169, %a_fp8_1_11, %weight_1_11, %acc_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s171, %activation_1_12 = "atlas.virtual_restore"(%s170, %a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_12 = "atlas.virtual_pack_fp8"(%activation_1_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s172, %w1_12 = "atlas.virtual_restore"(%s171, %w1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s173, %weight_1_12 = "atlas.virtual_mxu_load_weight"(%s172, %w1_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s174, %acc_1_12 = "atlas.virtual_mxu_accumulate"(%s173, %a_fp8_1_12, %weight_1_12, %acc_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s175, %activation_1_13 = "atlas.virtual_restore"(%s174, %a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_13 = "atlas.virtual_pack_fp8"(%activation_1_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s176, %w1_13 = "atlas.virtual_restore"(%s175, %w1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s177, %weight_1_13 = "atlas.virtual_mxu_load_weight"(%s176, %w1_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s178, %acc_1_13 = "atlas.virtual_mxu_accumulate"(%s177, %a_fp8_1_13, %weight_1_13, %acc_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s179, %activation_1_14 = "atlas.virtual_restore"(%s178, %a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_14 = "atlas.virtual_pack_fp8"(%activation_1_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s180, %w1_14 = "atlas.virtual_restore"(%s179, %w1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s181, %weight_1_14 = "atlas.virtual_mxu_load_weight"(%s180, %w1_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s182, %acc_1_14 = "atlas.virtual_mxu_accumulate"(%s181, %a_fp8_1_14, %weight_1_14, %acc_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s183, %activation_1_15 = "atlas.virtual_restore"(%s182, %a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_15 = "atlas.virtual_pack_fp8"(%activation_1_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s184, %w1_15 = "atlas.virtual_restore"(%s183, %w1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %weight_1_15 = "atlas.virtual_mxu_load_weight"(%s184, %w1_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %acc_1_15 = "atlas.virtual_mxu_accumulate"(%s185, %a_fp8_1_15, %weight_1_15, %acc_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %activation_1_16 = "atlas.virtual_restore"(%s186, %a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_16 = "atlas.virtual_pack_fp8"(%activation_1_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s188, %w1_16 = "atlas.virtual_restore"(%s187, %w1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s189, %weight_1_16 = "atlas.virtual_mxu_load_weight"(%s188, %w1_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s190, %acc_1_16 = "atlas.virtual_mxu_accumulate"(%s189, %a_fp8_1_16, %weight_1_16, %acc_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s191, %activation_1_17 = "atlas.virtual_restore"(%s190, %a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_17 = "atlas.virtual_pack_fp8"(%activation_1_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s192, %w1_17 = "atlas.virtual_restore"(%s191, %w1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s193, %weight_1_17 = "atlas.virtual_mxu_load_weight"(%s192, %w1_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s194, %acc_1_17 = "atlas.virtual_mxu_accumulate"(%s193, %a_fp8_1_17, %weight_1_17, %acc_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s195, %activation_1_18 = "atlas.virtual_restore"(%s194, %a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_18 = "atlas.virtual_pack_fp8"(%activation_1_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s196, %w1_18 = "atlas.virtual_restore"(%s195, %w1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s197, %weight_1_18 = "atlas.virtual_mxu_load_weight"(%s196, %w1_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s198, %acc_1_18 = "atlas.virtual_mxu_accumulate"(%s197, %a_fp8_1_18, %weight_1_18, %acc_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s199, %activation_1_19 = "atlas.virtual_restore"(%s198, %a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_19 = "atlas.virtual_pack_fp8"(%activation_1_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s200, %w1_19 = "atlas.virtual_restore"(%s199, %w1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s201, %weight_1_19 = "atlas.virtual_mxu_load_weight"(%s200, %w1_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s202, %acc_1_19 = "atlas.virtual_mxu_accumulate"(%s201, %a_fp8_1_19, %weight_1_19, %acc_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s203, %activation_1_20 = "atlas.virtual_restore"(%s202, %a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_20 = "atlas.virtual_pack_fp8"(%activation_1_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s204, %w1_20 = "atlas.virtual_restore"(%s203, %w1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s205, %weight_1_20 = "atlas.virtual_mxu_load_weight"(%s204, %w1_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s206, %acc_1_20 = "atlas.virtual_mxu_accumulate"(%s205, %a_fp8_1_20, %weight_1_20, %acc_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s207, %activation_1_21 = "atlas.virtual_restore"(%s206, %a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_21 = "atlas.virtual_pack_fp8"(%activation_1_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s208, %w1_21 = "atlas.virtual_restore"(%s207, %w1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s209, %weight_1_21 = "atlas.virtual_mxu_load_weight"(%s208, %w1_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s210, %acc_1_21 = "atlas.virtual_mxu_accumulate"(%s209, %a_fp8_1_21, %weight_1_21, %acc_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s211, %activation_1_22 = "atlas.virtual_restore"(%s210, %a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_22 = "atlas.virtual_pack_fp8"(%activation_1_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s212, %w1_22 = "atlas.virtual_restore"(%s211, %w1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s213, %weight_1_22 = "atlas.virtual_mxu_load_weight"(%s212, %w1_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s214, %acc_1_22 = "atlas.virtual_mxu_accumulate"(%s213, %a_fp8_1_22, %weight_1_22, %acc_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s215, %activation_1_23 = "atlas.virtual_restore"(%s214, %a23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_23 = "atlas.virtual_pack_fp8"(%activation_1_23) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s216, %w1_23 = "atlas.virtual_restore"(%s215, %w1_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s217, %weight_1_23 = "atlas.virtual_mxu_load_weight"(%s216, %w1_23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s218, %acc_1_23 = "atlas.virtual_mxu_accumulate"(%s217, %a_fp8_1_23, %weight_1_23, %acc_1_22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s219, %activation_1_24 = "atlas.virtual_restore"(%s218, %a24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_24 = "atlas.virtual_pack_fp8"(%activation_1_24) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s220, %w1_24 = "atlas.virtual_restore"(%s219, %w1_24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s221, %weight_1_24 = "atlas.virtual_mxu_load_weight"(%s220, %w1_24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s222, %acc_1_24 = "atlas.virtual_mxu_accumulate"(%s221, %a_fp8_1_24, %weight_1_24, %acc_1_23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s223, %activation_1_25 = "atlas.virtual_restore"(%s222, %a25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_25 = "atlas.virtual_pack_fp8"(%activation_1_25) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s224, %w1_25 = "atlas.virtual_restore"(%s223, %w1_25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s225, %weight_1_25 = "atlas.virtual_mxu_load_weight"(%s224, %w1_25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s226, %acc_1_25 = "atlas.virtual_mxu_accumulate"(%s225, %a_fp8_1_25, %weight_1_25, %acc_1_24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s227, %activation_1_26 = "atlas.virtual_restore"(%s226, %a26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_26 = "atlas.virtual_pack_fp8"(%activation_1_26) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s228, %w1_26 = "atlas.virtual_restore"(%s227, %w1_26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s229, %weight_1_26 = "atlas.virtual_mxu_load_weight"(%s228, %w1_26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s230, %acc_1_26 = "atlas.virtual_mxu_accumulate"(%s229, %a_fp8_1_26, %weight_1_26, %acc_1_25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s231, %activation_1_27 = "atlas.virtual_restore"(%s230, %a27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_27 = "atlas.virtual_pack_fp8"(%activation_1_27) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s232, %w1_27 = "atlas.virtual_restore"(%s231, %w1_27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s233, %weight_1_27 = "atlas.virtual_mxu_load_weight"(%s232, %w1_27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s234, %acc_1_27 = "atlas.virtual_mxu_accumulate"(%s233, %a_fp8_1_27, %weight_1_27, %acc_1_26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s235, %activation_1_28 = "atlas.virtual_restore"(%s234, %a28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_28 = "atlas.virtual_pack_fp8"(%activation_1_28) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s236, %w1_28 = "atlas.virtual_restore"(%s235, %w1_28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s237, %weight_1_28 = "atlas.virtual_mxu_load_weight"(%s236, %w1_28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s238, %acc_1_28 = "atlas.virtual_mxu_accumulate"(%s237, %a_fp8_1_28, %weight_1_28, %acc_1_27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s239, %activation_1_29 = "atlas.virtual_restore"(%s238, %a29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_fp8_1_29 = "atlas.virtual_pack_fp8"(%activation_1_29) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s240, %w1_29 = "atlas.virtual_restore"(%s239, %w1_29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s241, %weight_1_29 = "atlas.virtual_mxu_load_weight"(%s240, %w1_29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s242, %acc_1_29 = "atlas.virtual_mxu_accumulate"(%s241, %a_fp8_1_29, %weight_1_29, %acc_1_28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s243, %raw_1 = "atlas.virtual_mxu_readout_bf16"(%s242, %acc_1_29) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %pre_rope_1 = "atlas.virtual_vpu_binary"(%raw_1, %restore_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s244 = "atlas.virtual_save"(%s243, %pre1_slot, %pre_rope_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s245, %pre0 = "atlas.virtual_restore"(%s244, %pre0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s246, %pre1 = "atlas.virtual_restore"(%s245, %pre1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s247, %cos = "atlas.virtual_restore"(%s246, %cos_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s248, %sin = "atlas.virtual_restore"(%s247, %sin_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %x0_cos = "atlas.virtual_vpu_binary"(%pre0, %cos) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x1_sin = "atlas.virtual_vpu_binary"(%pre1, %sin) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k0_rope = "atlas.virtual_vpu_binary"(%x0_cos, %x1_sin) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x1_cos = "atlas.virtual_vpu_binary"(%pre1, %cos) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x0_sin = "atlas.virtual_vpu_binary"(%pre0, %sin) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k1_rope = "atlas.virtual_vpu_binary"(%x1_cos, %x0_sin) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k0_fp8 = "atlas.virtual_pack_fp8"(%k0_rope) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s249 = "atlas.virtual_save"(%s248, %k0_target_slot, %k0_fp8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %k1_fp8 = "atlas.virtual_pack_fp8"(%k1_rope) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s250 = "atlas.virtual_save"(%s249, %k1_target_slot, %k1_fp8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    return %s250 : !atlas.virtual_state
  }
}
