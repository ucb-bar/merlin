// Pretrained head-0 K keys64:96.
// Two source projection branches share K3 rows96:112/113:127.
module {
  func.func @smolvla_head0_k_projection_block2() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %k0_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140800 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %k1_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141056 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161280 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161792 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162304 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a23_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162816 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a24_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163328 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a25_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163840 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a26_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164352 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a27_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164864 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a28_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_a29_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_23_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_24_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_25_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_26_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_27_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_28_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w0_29_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176128 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176640 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178176 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178688 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_23_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_24_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_25_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_26_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_27_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_28_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %prefix_w1_29_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %cos_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 181760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %sin_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %pre0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 254976 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %pre1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 255488 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %s1, %prefix_a_0_0 = "atlas.virtual_restore"(%s0, %prefix_a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_0 = "atlas.virtual_pack_fp8"(%prefix_a_0_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %prefix_w0_0 = "atlas.virtual_restore"(%s1, %prefix_w0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %prefix_weight_0_0 = "atlas.virtual_mxu_load_weight"(%s2, %prefix_w0_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %prefix_acc_0_0 = "atlas.virtual_mxu_reset"(%s3, %prefix_a_fp8_0_0, %prefix_weight_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %prefix_a_0_1 = "atlas.virtual_restore"(%s4, %prefix_a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_1 = "atlas.virtual_pack_fp8"(%prefix_a_0_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %prefix_w0_1 = "atlas.virtual_restore"(%s5, %prefix_w0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %prefix_weight_0_1 = "atlas.virtual_mxu_load_weight"(%s6, %prefix_w0_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %prefix_acc_0_1 = "atlas.virtual_mxu_accumulate"(%s7, %prefix_a_fp8_0_1, %prefix_weight_0_1, %prefix_acc_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %prefix_a_0_2 = "atlas.virtual_restore"(%s8, %prefix_a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_2 = "atlas.virtual_pack_fp8"(%prefix_a_0_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10, %prefix_w0_2 = "atlas.virtual_restore"(%s9, %prefix_w0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s11, %prefix_weight_0_2 = "atlas.virtual_mxu_load_weight"(%s10, %prefix_w0_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %prefix_acc_0_2 = "atlas.virtual_mxu_accumulate"(%s11, %prefix_a_fp8_0_2, %prefix_weight_0_2, %prefix_acc_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %prefix_a_0_3 = "atlas.virtual_restore"(%s12, %prefix_a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_3 = "atlas.virtual_pack_fp8"(%prefix_a_0_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %prefix_w0_3 = "atlas.virtual_restore"(%s13, %prefix_w0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %prefix_weight_0_3 = "atlas.virtual_mxu_load_weight"(%s14, %prefix_w0_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %prefix_acc_0_3 = "atlas.virtual_mxu_accumulate"(%s15, %prefix_a_fp8_0_3, %prefix_weight_0_3, %prefix_acc_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %prefix_a_0_4 = "atlas.virtual_restore"(%s16, %prefix_a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_4 = "atlas.virtual_pack_fp8"(%prefix_a_0_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18, %prefix_w0_4 = "atlas.virtual_restore"(%s17, %prefix_w0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s19, %prefix_weight_0_4 = "atlas.virtual_mxu_load_weight"(%s18, %prefix_w0_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %prefix_acc_0_4 = "atlas.virtual_mxu_accumulate"(%s19, %prefix_a_fp8_0_4, %prefix_weight_0_4, %prefix_acc_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %prefix_a_0_5 = "atlas.virtual_restore"(%s20, %prefix_a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_5 = "atlas.virtual_pack_fp8"(%prefix_a_0_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22, %prefix_w0_5 = "atlas.virtual_restore"(%s21, %prefix_w0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %prefix_weight_0_5 = "atlas.virtual_mxu_load_weight"(%s22, %prefix_w0_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %prefix_acc_0_5 = "atlas.virtual_mxu_accumulate"(%s23, %prefix_a_fp8_0_5, %prefix_weight_0_5, %prefix_acc_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %prefix_a_0_6 = "atlas.virtual_restore"(%s24, %prefix_a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_6 = "atlas.virtual_pack_fp8"(%prefix_a_0_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26, %prefix_w0_6 = "atlas.virtual_restore"(%s25, %prefix_w0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %prefix_weight_0_6 = "atlas.virtual_mxu_load_weight"(%s26, %prefix_w0_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %prefix_acc_0_6 = "atlas.virtual_mxu_accumulate"(%s27, %prefix_a_fp8_0_6, %prefix_weight_0_6, %prefix_acc_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %prefix_a_0_7 = "atlas.virtual_restore"(%s28, %prefix_a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_7 = "atlas.virtual_pack_fp8"(%prefix_a_0_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30, %prefix_w0_7 = "atlas.virtual_restore"(%s29, %prefix_w0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %prefix_weight_0_7 = "atlas.virtual_mxu_load_weight"(%s30, %prefix_w0_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %prefix_acc_0_7 = "atlas.virtual_mxu_accumulate"(%s31, %prefix_a_fp8_0_7, %prefix_weight_0_7, %prefix_acc_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %prefix_a_0_8 = "atlas.virtual_restore"(%s32, %prefix_a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_8 = "atlas.virtual_pack_fp8"(%prefix_a_0_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34, %prefix_w0_8 = "atlas.virtual_restore"(%s33, %prefix_w0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s35, %prefix_weight_0_8 = "atlas.virtual_mxu_load_weight"(%s34, %prefix_w0_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %prefix_acc_0_8 = "atlas.virtual_mxu_accumulate"(%s35, %prefix_a_fp8_0_8, %prefix_weight_0_8, %prefix_acc_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %prefix_a_0_9 = "atlas.virtual_restore"(%s36, %prefix_a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_9 = "atlas.virtual_pack_fp8"(%prefix_a_0_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38, %prefix_w0_9 = "atlas.virtual_restore"(%s37, %prefix_w0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s39, %prefix_weight_0_9 = "atlas.virtual_mxu_load_weight"(%s38, %prefix_w0_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %prefix_acc_0_9 = "atlas.virtual_mxu_accumulate"(%s39, %prefix_a_fp8_0_9, %prefix_weight_0_9, %prefix_acc_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %prefix_a_0_10 = "atlas.virtual_restore"(%s40, %prefix_a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_10 = "atlas.virtual_pack_fp8"(%prefix_a_0_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42, %prefix_w0_10 = "atlas.virtual_restore"(%s41, %prefix_w0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s43, %prefix_weight_0_10 = "atlas.virtual_mxu_load_weight"(%s42, %prefix_w0_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %prefix_acc_0_10 = "atlas.virtual_mxu_accumulate"(%s43, %prefix_a_fp8_0_10, %prefix_weight_0_10, %prefix_acc_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %prefix_a_0_11 = "atlas.virtual_restore"(%s44, %prefix_a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_11 = "atlas.virtual_pack_fp8"(%prefix_a_0_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46, %prefix_w0_11 = "atlas.virtual_restore"(%s45, %prefix_w0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s47, %prefix_weight_0_11 = "atlas.virtual_mxu_load_weight"(%s46, %prefix_w0_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %prefix_acc_0_11 = "atlas.virtual_mxu_accumulate"(%s47, %prefix_a_fp8_0_11, %prefix_weight_0_11, %prefix_acc_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %prefix_a_0_12 = "atlas.virtual_restore"(%s48, %prefix_a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_12 = "atlas.virtual_pack_fp8"(%prefix_a_0_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s50, %prefix_w0_12 = "atlas.virtual_restore"(%s49, %prefix_w0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %prefix_weight_0_12 = "atlas.virtual_mxu_load_weight"(%s50, %prefix_w0_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %prefix_acc_0_12 = "atlas.virtual_mxu_accumulate"(%s51, %prefix_a_fp8_0_12, %prefix_weight_0_12, %prefix_acc_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %prefix_a_0_13 = "atlas.virtual_restore"(%s52, %prefix_a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_13 = "atlas.virtual_pack_fp8"(%prefix_a_0_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54, %prefix_w0_13 = "atlas.virtual_restore"(%s53, %prefix_w0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %prefix_weight_0_13 = "atlas.virtual_mxu_load_weight"(%s54, %prefix_w0_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %prefix_acc_0_13 = "atlas.virtual_mxu_accumulate"(%s55, %prefix_a_fp8_0_13, %prefix_weight_0_13, %prefix_acc_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %prefix_a_0_14 = "atlas.virtual_restore"(%s56, %prefix_a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_14 = "atlas.virtual_pack_fp8"(%prefix_a_0_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58, %prefix_w0_14 = "atlas.virtual_restore"(%s57, %prefix_w0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %prefix_weight_0_14 = "atlas.virtual_mxu_load_weight"(%s58, %prefix_w0_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %prefix_acc_0_14 = "atlas.virtual_mxu_accumulate"(%s59, %prefix_a_fp8_0_14, %prefix_weight_0_14, %prefix_acc_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %prefix_a_0_15 = "atlas.virtual_restore"(%s60, %prefix_a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_15 = "atlas.virtual_pack_fp8"(%prefix_a_0_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %prefix_w0_15 = "atlas.virtual_restore"(%s61, %prefix_w0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s63, %prefix_weight_0_15 = "atlas.virtual_mxu_load_weight"(%s62, %prefix_w0_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %prefix_acc_0_15 = "atlas.virtual_mxu_accumulate"(%s63, %prefix_a_fp8_0_15, %prefix_weight_0_15, %prefix_acc_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %prefix_a_0_16 = "atlas.virtual_restore"(%s64, %prefix_a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_16 = "atlas.virtual_pack_fp8"(%prefix_a_0_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s66, %prefix_w0_16 = "atlas.virtual_restore"(%s65, %prefix_w0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s67, %prefix_weight_0_16 = "atlas.virtual_mxu_load_weight"(%s66, %prefix_w0_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %prefix_acc_0_16 = "atlas.virtual_mxu_accumulate"(%s67, %prefix_a_fp8_0_16, %prefix_weight_0_16, %prefix_acc_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %prefix_a_0_17 = "atlas.virtual_restore"(%s68, %prefix_a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_17 = "atlas.virtual_pack_fp8"(%prefix_a_0_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s70, %prefix_w0_17 = "atlas.virtual_restore"(%s69, %prefix_w0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s71, %prefix_weight_0_17 = "atlas.virtual_mxu_load_weight"(%s70, %prefix_w0_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %prefix_acc_0_17 = "atlas.virtual_mxu_accumulate"(%s71, %prefix_a_fp8_0_17, %prefix_weight_0_17, %prefix_acc_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %prefix_a_0_18 = "atlas.virtual_restore"(%s72, %prefix_a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_18 = "atlas.virtual_pack_fp8"(%prefix_a_0_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s74, %prefix_w0_18 = "atlas.virtual_restore"(%s73, %prefix_w0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s75, %prefix_weight_0_18 = "atlas.virtual_mxu_load_weight"(%s74, %prefix_w0_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %prefix_acc_0_18 = "atlas.virtual_mxu_accumulate"(%s75, %prefix_a_fp8_0_18, %prefix_weight_0_18, %prefix_acc_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %prefix_a_0_19 = "atlas.virtual_restore"(%s76, %prefix_a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_19 = "atlas.virtual_pack_fp8"(%prefix_a_0_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s78, %prefix_w0_19 = "atlas.virtual_restore"(%s77, %prefix_w0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %prefix_weight_0_19 = "atlas.virtual_mxu_load_weight"(%s78, %prefix_w0_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %prefix_acc_0_19 = "atlas.virtual_mxu_accumulate"(%s79, %prefix_a_fp8_0_19, %prefix_weight_0_19, %prefix_acc_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %prefix_a_0_20 = "atlas.virtual_restore"(%s80, %prefix_a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_20 = "atlas.virtual_pack_fp8"(%prefix_a_0_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s82, %prefix_w0_20 = "atlas.virtual_restore"(%s81, %prefix_w0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %prefix_weight_0_20 = "atlas.virtual_mxu_load_weight"(%s82, %prefix_w0_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %prefix_acc_0_20 = "atlas.virtual_mxu_accumulate"(%s83, %prefix_a_fp8_0_20, %prefix_weight_0_20, %prefix_acc_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %prefix_a_0_21 = "atlas.virtual_restore"(%s84, %prefix_a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_21 = "atlas.virtual_pack_fp8"(%prefix_a_0_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %prefix_w0_21 = "atlas.virtual_restore"(%s85, %prefix_w0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %prefix_weight_0_21 = "atlas.virtual_mxu_load_weight"(%s86, %prefix_w0_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %prefix_acc_0_21 = "atlas.virtual_mxu_accumulate"(%s87, %prefix_a_fp8_0_21, %prefix_weight_0_21, %prefix_acc_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %prefix_a_0_22 = "atlas.virtual_restore"(%s88, %prefix_a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_22 = "atlas.virtual_pack_fp8"(%prefix_a_0_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s90, %prefix_w0_22 = "atlas.virtual_restore"(%s89, %prefix_w0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s91, %prefix_weight_0_22 = "atlas.virtual_mxu_load_weight"(%s90, %prefix_w0_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %prefix_acc_0_22 = "atlas.virtual_mxu_accumulate"(%s91, %prefix_a_fp8_0_22, %prefix_weight_0_22, %prefix_acc_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %prefix_a_0_23 = "atlas.virtual_restore"(%s92, %prefix_a23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_23 = "atlas.virtual_pack_fp8"(%prefix_a_0_23) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s94, %prefix_w0_23 = "atlas.virtual_restore"(%s93, %prefix_w0_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s95, %prefix_weight_0_23 = "atlas.virtual_mxu_load_weight"(%s94, %prefix_w0_23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s96, %prefix_acc_0_23 = "atlas.virtual_mxu_accumulate"(%s95, %prefix_a_fp8_0_23, %prefix_weight_0_23, %prefix_acc_0_22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %prefix_a_0_24 = "atlas.virtual_restore"(%s96, %prefix_a24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_24 = "atlas.virtual_pack_fp8"(%prefix_a_0_24) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s98, %prefix_w0_24 = "atlas.virtual_restore"(%s97, %prefix_w0_24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s99, %prefix_weight_0_24 = "atlas.virtual_mxu_load_weight"(%s98, %prefix_w0_24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s100, %prefix_acc_0_24 = "atlas.virtual_mxu_accumulate"(%s99, %prefix_a_fp8_0_24, %prefix_weight_0_24, %prefix_acc_0_23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s101, %prefix_a_0_25 = "atlas.virtual_restore"(%s100, %prefix_a25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_25 = "atlas.virtual_pack_fp8"(%prefix_a_0_25) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s102, %prefix_w0_25 = "atlas.virtual_restore"(%s101, %prefix_w0_25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s103, %prefix_weight_0_25 = "atlas.virtual_mxu_load_weight"(%s102, %prefix_w0_25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s104, %prefix_acc_0_25 = "atlas.virtual_mxu_accumulate"(%s103, %prefix_a_fp8_0_25, %prefix_weight_0_25, %prefix_acc_0_24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s105, %prefix_a_0_26 = "atlas.virtual_restore"(%s104, %prefix_a26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_26 = "atlas.virtual_pack_fp8"(%prefix_a_0_26) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s106, %prefix_w0_26 = "atlas.virtual_restore"(%s105, %prefix_w0_26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s107, %prefix_weight_0_26 = "atlas.virtual_mxu_load_weight"(%s106, %prefix_w0_26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s108, %prefix_acc_0_26 = "atlas.virtual_mxu_accumulate"(%s107, %prefix_a_fp8_0_26, %prefix_weight_0_26, %prefix_acc_0_25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %prefix_a_0_27 = "atlas.virtual_restore"(%s108, %prefix_a27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_27 = "atlas.virtual_pack_fp8"(%prefix_a_0_27) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s110, %prefix_w0_27 = "atlas.virtual_restore"(%s109, %prefix_w0_27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %prefix_weight_0_27 = "atlas.virtual_mxu_load_weight"(%s110, %prefix_w0_27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %prefix_acc_0_27 = "atlas.virtual_mxu_accumulate"(%s111, %prefix_a_fp8_0_27, %prefix_weight_0_27, %prefix_acc_0_26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %prefix_a_0_28 = "atlas.virtual_restore"(%s112, %prefix_a28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_28 = "atlas.virtual_pack_fp8"(%prefix_a_0_28) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s114, %prefix_w0_28 = "atlas.virtual_restore"(%s113, %prefix_w0_28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %prefix_weight_0_28 = "atlas.virtual_mxu_load_weight"(%s114, %prefix_w0_28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %prefix_acc_0_28 = "atlas.virtual_mxu_accumulate"(%s115, %prefix_a_fp8_0_28, %prefix_weight_0_28, %prefix_acc_0_27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %prefix_a_0_29 = "atlas.virtual_restore"(%s116, %prefix_a29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_0_29 = "atlas.virtual_pack_fp8"(%prefix_a_0_29) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s118, %prefix_w0_29 = "atlas.virtual_restore"(%s117, %prefix_w0_29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s119, %prefix_weight_0_29 = "atlas.virtual_mxu_load_weight"(%s118, %prefix_w0_29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s120, %prefix_acc_0_29 = "atlas.virtual_mxu_accumulate"(%s119, %prefix_a_fp8_0_29, %prefix_weight_0_29, %prefix_acc_0_28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %prefix_raw_0 = "atlas.virtual_mxu_readout_bf16"(%s120, %prefix_acc_0_29) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_restore_scale_0 = "atlas.virtual_vpu_splat"() {bits = 14720 : i32} : () -> !atlas.virtual_bf16
    %prefix_scaled_0 = "atlas.virtual_vpu_binary"(%prefix_raw_0, %prefix_restore_scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s122 = "atlas.virtual_save"(%s121, %pre0_slot, %prefix_scaled_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s123, %prefix_a_1_0 = "atlas.virtual_restore"(%s122, %prefix_a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_0 = "atlas.virtual_pack_fp8"(%prefix_a_1_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s124, %prefix_w1_0 = "atlas.virtual_restore"(%s123, %prefix_w1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %prefix_weight_1_0 = "atlas.virtual_mxu_load_weight"(%s124, %prefix_w1_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %prefix_acc_1_0 = "atlas.virtual_mxu_reset"(%s125, %prefix_a_fp8_1_0, %prefix_weight_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %prefix_a_1_1 = "atlas.virtual_restore"(%s126, %prefix_a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_1 = "atlas.virtual_pack_fp8"(%prefix_a_1_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s128, %prefix_w1_1 = "atlas.virtual_restore"(%s127, %prefix_w1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %prefix_weight_1_1 = "atlas.virtual_mxu_load_weight"(%s128, %prefix_w1_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %prefix_acc_1_1 = "atlas.virtual_mxu_accumulate"(%s129, %prefix_a_fp8_1_1, %prefix_weight_1_1, %prefix_acc_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %prefix_a_1_2 = "atlas.virtual_restore"(%s130, %prefix_a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_2 = "atlas.virtual_pack_fp8"(%prefix_a_1_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s132, %prefix_w1_2 = "atlas.virtual_restore"(%s131, %prefix_w1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s133, %prefix_weight_1_2 = "atlas.virtual_mxu_load_weight"(%s132, %prefix_w1_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %prefix_acc_1_2 = "atlas.virtual_mxu_accumulate"(%s133, %prefix_a_fp8_1_2, %prefix_weight_1_2, %prefix_acc_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %prefix_a_1_3 = "atlas.virtual_restore"(%s134, %prefix_a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_3 = "atlas.virtual_pack_fp8"(%prefix_a_1_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s136, %prefix_w1_3 = "atlas.virtual_restore"(%s135, %prefix_w1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s137, %prefix_weight_1_3 = "atlas.virtual_mxu_load_weight"(%s136, %prefix_w1_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s138, %prefix_acc_1_3 = "atlas.virtual_mxu_accumulate"(%s137, %prefix_a_fp8_1_3, %prefix_weight_1_3, %prefix_acc_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s139, %prefix_a_1_4 = "atlas.virtual_restore"(%s138, %prefix_a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_4 = "atlas.virtual_pack_fp8"(%prefix_a_1_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s140, %prefix_w1_4 = "atlas.virtual_restore"(%s139, %prefix_w1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s141, %prefix_weight_1_4 = "atlas.virtual_mxu_load_weight"(%s140, %prefix_w1_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s142, %prefix_acc_1_4 = "atlas.virtual_mxu_accumulate"(%s141, %prefix_a_fp8_1_4, %prefix_weight_1_4, %prefix_acc_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s143, %prefix_a_1_5 = "atlas.virtual_restore"(%s142, %prefix_a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_5 = "atlas.virtual_pack_fp8"(%prefix_a_1_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s144, %prefix_w1_5 = "atlas.virtual_restore"(%s143, %prefix_w1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s145, %prefix_weight_1_5 = "atlas.virtual_mxu_load_weight"(%s144, %prefix_w1_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s146, %prefix_acc_1_5 = "atlas.virtual_mxu_accumulate"(%s145, %prefix_a_fp8_1_5, %prefix_weight_1_5, %prefix_acc_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s147, %prefix_a_1_6 = "atlas.virtual_restore"(%s146, %prefix_a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_6 = "atlas.virtual_pack_fp8"(%prefix_a_1_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s148, %prefix_w1_6 = "atlas.virtual_restore"(%s147, %prefix_w1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s149, %prefix_weight_1_6 = "atlas.virtual_mxu_load_weight"(%s148, %prefix_w1_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s150, %prefix_acc_1_6 = "atlas.virtual_mxu_accumulate"(%s149, %prefix_a_fp8_1_6, %prefix_weight_1_6, %prefix_acc_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s151, %prefix_a_1_7 = "atlas.virtual_restore"(%s150, %prefix_a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_7 = "atlas.virtual_pack_fp8"(%prefix_a_1_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s152, %prefix_w1_7 = "atlas.virtual_restore"(%s151, %prefix_w1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %prefix_weight_1_7 = "atlas.virtual_mxu_load_weight"(%s152, %prefix_w1_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %prefix_acc_1_7 = "atlas.virtual_mxu_accumulate"(%s153, %prefix_a_fp8_1_7, %prefix_weight_1_7, %prefix_acc_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %prefix_a_1_8 = "atlas.virtual_restore"(%s154, %prefix_a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_8 = "atlas.virtual_pack_fp8"(%prefix_a_1_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s156, %prefix_w1_8 = "atlas.virtual_restore"(%s155, %prefix_w1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %prefix_weight_1_8 = "atlas.virtual_mxu_load_weight"(%s156, %prefix_w1_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %prefix_acc_1_8 = "atlas.virtual_mxu_accumulate"(%s157, %prefix_a_fp8_1_8, %prefix_weight_1_8, %prefix_acc_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %prefix_a_1_9 = "atlas.virtual_restore"(%s158, %prefix_a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_9 = "atlas.virtual_pack_fp8"(%prefix_a_1_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s160, %prefix_w1_9 = "atlas.virtual_restore"(%s159, %prefix_w1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s161, %prefix_weight_1_9 = "atlas.virtual_mxu_load_weight"(%s160, %prefix_w1_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s162, %prefix_acc_1_9 = "atlas.virtual_mxu_accumulate"(%s161, %prefix_a_fp8_1_9, %prefix_weight_1_9, %prefix_acc_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s163, %prefix_a_1_10 = "atlas.virtual_restore"(%s162, %prefix_a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_10 = "atlas.virtual_pack_fp8"(%prefix_a_1_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s164, %prefix_w1_10 = "atlas.virtual_restore"(%s163, %prefix_w1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s165, %prefix_weight_1_10 = "atlas.virtual_mxu_load_weight"(%s164, %prefix_w1_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s166, %prefix_acc_1_10 = "atlas.virtual_mxu_accumulate"(%s165, %prefix_a_fp8_1_10, %prefix_weight_1_10, %prefix_acc_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %prefix_a_1_11 = "atlas.virtual_restore"(%s166, %prefix_a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_11 = "atlas.virtual_pack_fp8"(%prefix_a_1_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s168, %prefix_w1_11 = "atlas.virtual_restore"(%s167, %prefix_w1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s169, %prefix_weight_1_11 = "atlas.virtual_mxu_load_weight"(%s168, %prefix_w1_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s170, %prefix_acc_1_11 = "atlas.virtual_mxu_accumulate"(%s169, %prefix_a_fp8_1_11, %prefix_weight_1_11, %prefix_acc_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s171, %prefix_a_1_12 = "atlas.virtual_restore"(%s170, %prefix_a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_12 = "atlas.virtual_pack_fp8"(%prefix_a_1_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s172, %prefix_w1_12 = "atlas.virtual_restore"(%s171, %prefix_w1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s173, %prefix_weight_1_12 = "atlas.virtual_mxu_load_weight"(%s172, %prefix_w1_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s174, %prefix_acc_1_12 = "atlas.virtual_mxu_accumulate"(%s173, %prefix_a_fp8_1_12, %prefix_weight_1_12, %prefix_acc_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s175, %prefix_a_1_13 = "atlas.virtual_restore"(%s174, %prefix_a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_13 = "atlas.virtual_pack_fp8"(%prefix_a_1_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s176, %prefix_w1_13 = "atlas.virtual_restore"(%s175, %prefix_w1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s177, %prefix_weight_1_13 = "atlas.virtual_mxu_load_weight"(%s176, %prefix_w1_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s178, %prefix_acc_1_13 = "atlas.virtual_mxu_accumulate"(%s177, %prefix_a_fp8_1_13, %prefix_weight_1_13, %prefix_acc_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s179, %prefix_a_1_14 = "atlas.virtual_restore"(%s178, %prefix_a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_14 = "atlas.virtual_pack_fp8"(%prefix_a_1_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s180, %prefix_w1_14 = "atlas.virtual_restore"(%s179, %prefix_w1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s181, %prefix_weight_1_14 = "atlas.virtual_mxu_load_weight"(%s180, %prefix_w1_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s182, %prefix_acc_1_14 = "atlas.virtual_mxu_accumulate"(%s181, %prefix_a_fp8_1_14, %prefix_weight_1_14, %prefix_acc_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s183, %prefix_a_1_15 = "atlas.virtual_restore"(%s182, %prefix_a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_15 = "atlas.virtual_pack_fp8"(%prefix_a_1_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s184, %prefix_w1_15 = "atlas.virtual_restore"(%s183, %prefix_w1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %prefix_weight_1_15 = "atlas.virtual_mxu_load_weight"(%s184, %prefix_w1_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %prefix_acc_1_15 = "atlas.virtual_mxu_accumulate"(%s185, %prefix_a_fp8_1_15, %prefix_weight_1_15, %prefix_acc_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %prefix_a_1_16 = "atlas.virtual_restore"(%s186, %prefix_a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_16 = "atlas.virtual_pack_fp8"(%prefix_a_1_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s188, %prefix_w1_16 = "atlas.virtual_restore"(%s187, %prefix_w1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s189, %prefix_weight_1_16 = "atlas.virtual_mxu_load_weight"(%s188, %prefix_w1_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s190, %prefix_acc_1_16 = "atlas.virtual_mxu_accumulate"(%s189, %prefix_a_fp8_1_16, %prefix_weight_1_16, %prefix_acc_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s191, %prefix_a_1_17 = "atlas.virtual_restore"(%s190, %prefix_a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_17 = "atlas.virtual_pack_fp8"(%prefix_a_1_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s192, %prefix_w1_17 = "atlas.virtual_restore"(%s191, %prefix_w1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s193, %prefix_weight_1_17 = "atlas.virtual_mxu_load_weight"(%s192, %prefix_w1_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s194, %prefix_acc_1_17 = "atlas.virtual_mxu_accumulate"(%s193, %prefix_a_fp8_1_17, %prefix_weight_1_17, %prefix_acc_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s195, %prefix_a_1_18 = "atlas.virtual_restore"(%s194, %prefix_a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_18 = "atlas.virtual_pack_fp8"(%prefix_a_1_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s196, %prefix_w1_18 = "atlas.virtual_restore"(%s195, %prefix_w1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s197, %prefix_weight_1_18 = "atlas.virtual_mxu_load_weight"(%s196, %prefix_w1_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s198, %prefix_acc_1_18 = "atlas.virtual_mxu_accumulate"(%s197, %prefix_a_fp8_1_18, %prefix_weight_1_18, %prefix_acc_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s199, %prefix_a_1_19 = "atlas.virtual_restore"(%s198, %prefix_a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_19 = "atlas.virtual_pack_fp8"(%prefix_a_1_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s200, %prefix_w1_19 = "atlas.virtual_restore"(%s199, %prefix_w1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s201, %prefix_weight_1_19 = "atlas.virtual_mxu_load_weight"(%s200, %prefix_w1_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s202, %prefix_acc_1_19 = "atlas.virtual_mxu_accumulate"(%s201, %prefix_a_fp8_1_19, %prefix_weight_1_19, %prefix_acc_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s203, %prefix_a_1_20 = "atlas.virtual_restore"(%s202, %prefix_a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_20 = "atlas.virtual_pack_fp8"(%prefix_a_1_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s204, %prefix_w1_20 = "atlas.virtual_restore"(%s203, %prefix_w1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s205, %prefix_weight_1_20 = "atlas.virtual_mxu_load_weight"(%s204, %prefix_w1_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s206, %prefix_acc_1_20 = "atlas.virtual_mxu_accumulate"(%s205, %prefix_a_fp8_1_20, %prefix_weight_1_20, %prefix_acc_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s207, %prefix_a_1_21 = "atlas.virtual_restore"(%s206, %prefix_a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_21 = "atlas.virtual_pack_fp8"(%prefix_a_1_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s208, %prefix_w1_21 = "atlas.virtual_restore"(%s207, %prefix_w1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s209, %prefix_weight_1_21 = "atlas.virtual_mxu_load_weight"(%s208, %prefix_w1_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s210, %prefix_acc_1_21 = "atlas.virtual_mxu_accumulate"(%s209, %prefix_a_fp8_1_21, %prefix_weight_1_21, %prefix_acc_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s211, %prefix_a_1_22 = "atlas.virtual_restore"(%s210, %prefix_a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_22 = "atlas.virtual_pack_fp8"(%prefix_a_1_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s212, %prefix_w1_22 = "atlas.virtual_restore"(%s211, %prefix_w1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s213, %prefix_weight_1_22 = "atlas.virtual_mxu_load_weight"(%s212, %prefix_w1_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s214, %prefix_acc_1_22 = "atlas.virtual_mxu_accumulate"(%s213, %prefix_a_fp8_1_22, %prefix_weight_1_22, %prefix_acc_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s215, %prefix_a_1_23 = "atlas.virtual_restore"(%s214, %prefix_a23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_23 = "atlas.virtual_pack_fp8"(%prefix_a_1_23) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s216, %prefix_w1_23 = "atlas.virtual_restore"(%s215, %prefix_w1_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s217, %prefix_weight_1_23 = "atlas.virtual_mxu_load_weight"(%s216, %prefix_w1_23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s218, %prefix_acc_1_23 = "atlas.virtual_mxu_accumulate"(%s217, %prefix_a_fp8_1_23, %prefix_weight_1_23, %prefix_acc_1_22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s219, %prefix_a_1_24 = "atlas.virtual_restore"(%s218, %prefix_a24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_24 = "atlas.virtual_pack_fp8"(%prefix_a_1_24) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s220, %prefix_w1_24 = "atlas.virtual_restore"(%s219, %prefix_w1_24_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s221, %prefix_weight_1_24 = "atlas.virtual_mxu_load_weight"(%s220, %prefix_w1_24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s222, %prefix_acc_1_24 = "atlas.virtual_mxu_accumulate"(%s221, %prefix_a_fp8_1_24, %prefix_weight_1_24, %prefix_acc_1_23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s223, %prefix_a_1_25 = "atlas.virtual_restore"(%s222, %prefix_a25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_25 = "atlas.virtual_pack_fp8"(%prefix_a_1_25) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s224, %prefix_w1_25 = "atlas.virtual_restore"(%s223, %prefix_w1_25_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s225, %prefix_weight_1_25 = "atlas.virtual_mxu_load_weight"(%s224, %prefix_w1_25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s226, %prefix_acc_1_25 = "atlas.virtual_mxu_accumulate"(%s225, %prefix_a_fp8_1_25, %prefix_weight_1_25, %prefix_acc_1_24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s227, %prefix_a_1_26 = "atlas.virtual_restore"(%s226, %prefix_a26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_26 = "atlas.virtual_pack_fp8"(%prefix_a_1_26) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s228, %prefix_w1_26 = "atlas.virtual_restore"(%s227, %prefix_w1_26_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s229, %prefix_weight_1_26 = "atlas.virtual_mxu_load_weight"(%s228, %prefix_w1_26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s230, %prefix_acc_1_26 = "atlas.virtual_mxu_accumulate"(%s229, %prefix_a_fp8_1_26, %prefix_weight_1_26, %prefix_acc_1_25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s231, %prefix_a_1_27 = "atlas.virtual_restore"(%s230, %prefix_a27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_27 = "atlas.virtual_pack_fp8"(%prefix_a_1_27) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s232, %prefix_w1_27 = "atlas.virtual_restore"(%s231, %prefix_w1_27_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s233, %prefix_weight_1_27 = "atlas.virtual_mxu_load_weight"(%s232, %prefix_w1_27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s234, %prefix_acc_1_27 = "atlas.virtual_mxu_accumulate"(%s233, %prefix_a_fp8_1_27, %prefix_weight_1_27, %prefix_acc_1_26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s235, %prefix_a_1_28 = "atlas.virtual_restore"(%s234, %prefix_a28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_28 = "atlas.virtual_pack_fp8"(%prefix_a_1_28) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s236, %prefix_w1_28 = "atlas.virtual_restore"(%s235, %prefix_w1_28_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s237, %prefix_weight_1_28 = "atlas.virtual_mxu_load_weight"(%s236, %prefix_w1_28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s238, %prefix_acc_1_28 = "atlas.virtual_mxu_accumulate"(%s237, %prefix_a_fp8_1_28, %prefix_weight_1_28, %prefix_acc_1_27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s239, %prefix_a_1_29 = "atlas.virtual_restore"(%s238, %prefix_a29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_a_fp8_1_29 = "atlas.virtual_pack_fp8"(%prefix_a_1_29) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s240, %prefix_w1_29 = "atlas.virtual_restore"(%s239, %prefix_w1_29_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s241, %prefix_weight_1_29 = "atlas.virtual_mxu_load_weight"(%s240, %prefix_w1_29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s242, %prefix_acc_1_29 = "atlas.virtual_mxu_accumulate"(%s241, %prefix_a_fp8_1_29, %prefix_weight_1_29, %prefix_acc_1_28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s243, %prefix_raw_1 = "atlas.virtual_mxu_readout_bf16"(%s242, %prefix_acc_1_29) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %prefix_restore_scale_1 = "atlas.virtual_vpu_splat"() {bits = 14720 : i32} : () -> !atlas.virtual_bf16
    %prefix_scaled_1 = "atlas.virtual_vpu_binary"(%prefix_raw_1, %prefix_restore_scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s244 = "atlas.virtual_save"(%s243, %pre1_slot, %prefix_scaled_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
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
