// Pretrained head-0 K keys160:163.
// Two source projection branches share K3 rows96:112/113:127.
module {
  func.func @smolvla_head0_k_projection_block5() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %k0_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %k1_target_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %expert_a0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161280 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161792 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_a22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162304 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 162816 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163072 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163328 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163584 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163840 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164096 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164352 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164608 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164864 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165120 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165632 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166144 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w0_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %expert_w1_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %cos_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 174592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %sin_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 175104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %pre0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 254976 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %pre1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 255488 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %s1, %expert_a_0_0 = "atlas.virtual_restore"(%s0, %expert_a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_0 = "atlas.virtual_pack_fp8"(%expert_a_0_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %expert_w0_0 = "atlas.virtual_restore"(%s1, %expert_w0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %expert_weight_0_0 = "atlas.virtual_mxu_load_weight"(%s2, %expert_w0_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %expert_acc_0_0 = "atlas.virtual_mxu_reset"(%s3, %expert_a_fp8_0_0, %expert_weight_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %expert_a_0_1 = "atlas.virtual_restore"(%s4, %expert_a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_1 = "atlas.virtual_pack_fp8"(%expert_a_0_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %expert_w0_1 = "atlas.virtual_restore"(%s5, %expert_w0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %expert_weight_0_1 = "atlas.virtual_mxu_load_weight"(%s6, %expert_w0_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %expert_acc_0_1 = "atlas.virtual_mxu_accumulate"(%s7, %expert_a_fp8_0_1, %expert_weight_0_1, %expert_acc_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %expert_a_0_2 = "atlas.virtual_restore"(%s8, %expert_a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_2 = "atlas.virtual_pack_fp8"(%expert_a_0_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10, %expert_w0_2 = "atlas.virtual_restore"(%s9, %expert_w0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s11, %expert_weight_0_2 = "atlas.virtual_mxu_load_weight"(%s10, %expert_w0_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %expert_acc_0_2 = "atlas.virtual_mxu_accumulate"(%s11, %expert_a_fp8_0_2, %expert_weight_0_2, %expert_acc_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %expert_a_0_3 = "atlas.virtual_restore"(%s12, %expert_a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_3 = "atlas.virtual_pack_fp8"(%expert_a_0_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %expert_w0_3 = "atlas.virtual_restore"(%s13, %expert_w0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %expert_weight_0_3 = "atlas.virtual_mxu_load_weight"(%s14, %expert_w0_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %expert_acc_0_3 = "atlas.virtual_mxu_accumulate"(%s15, %expert_a_fp8_0_3, %expert_weight_0_3, %expert_acc_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %expert_a_0_4 = "atlas.virtual_restore"(%s16, %expert_a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_4 = "atlas.virtual_pack_fp8"(%expert_a_0_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18, %expert_w0_4 = "atlas.virtual_restore"(%s17, %expert_w0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s19, %expert_weight_0_4 = "atlas.virtual_mxu_load_weight"(%s18, %expert_w0_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %expert_acc_0_4 = "atlas.virtual_mxu_accumulate"(%s19, %expert_a_fp8_0_4, %expert_weight_0_4, %expert_acc_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %expert_a_0_5 = "atlas.virtual_restore"(%s20, %expert_a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_5 = "atlas.virtual_pack_fp8"(%expert_a_0_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22, %expert_w0_5 = "atlas.virtual_restore"(%s21, %expert_w0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %expert_weight_0_5 = "atlas.virtual_mxu_load_weight"(%s22, %expert_w0_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %expert_acc_0_5 = "atlas.virtual_mxu_accumulate"(%s23, %expert_a_fp8_0_5, %expert_weight_0_5, %expert_acc_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %expert_a_0_6 = "atlas.virtual_restore"(%s24, %expert_a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_6 = "atlas.virtual_pack_fp8"(%expert_a_0_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26, %expert_w0_6 = "atlas.virtual_restore"(%s25, %expert_w0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %expert_weight_0_6 = "atlas.virtual_mxu_load_weight"(%s26, %expert_w0_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %expert_acc_0_6 = "atlas.virtual_mxu_accumulate"(%s27, %expert_a_fp8_0_6, %expert_weight_0_6, %expert_acc_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %expert_a_0_7 = "atlas.virtual_restore"(%s28, %expert_a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_7 = "atlas.virtual_pack_fp8"(%expert_a_0_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30, %expert_w0_7 = "atlas.virtual_restore"(%s29, %expert_w0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %expert_weight_0_7 = "atlas.virtual_mxu_load_weight"(%s30, %expert_w0_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %expert_acc_0_7 = "atlas.virtual_mxu_accumulate"(%s31, %expert_a_fp8_0_7, %expert_weight_0_7, %expert_acc_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %expert_a_0_8 = "atlas.virtual_restore"(%s32, %expert_a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_8 = "atlas.virtual_pack_fp8"(%expert_a_0_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34, %expert_w0_8 = "atlas.virtual_restore"(%s33, %expert_w0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s35, %expert_weight_0_8 = "atlas.virtual_mxu_load_weight"(%s34, %expert_w0_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %expert_acc_0_8 = "atlas.virtual_mxu_accumulate"(%s35, %expert_a_fp8_0_8, %expert_weight_0_8, %expert_acc_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %expert_a_0_9 = "atlas.virtual_restore"(%s36, %expert_a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_9 = "atlas.virtual_pack_fp8"(%expert_a_0_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38, %expert_w0_9 = "atlas.virtual_restore"(%s37, %expert_w0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s39, %expert_weight_0_9 = "atlas.virtual_mxu_load_weight"(%s38, %expert_w0_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %expert_acc_0_9 = "atlas.virtual_mxu_accumulate"(%s39, %expert_a_fp8_0_9, %expert_weight_0_9, %expert_acc_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %expert_a_0_10 = "atlas.virtual_restore"(%s40, %expert_a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_10 = "atlas.virtual_pack_fp8"(%expert_a_0_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42, %expert_w0_10 = "atlas.virtual_restore"(%s41, %expert_w0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s43, %expert_weight_0_10 = "atlas.virtual_mxu_load_weight"(%s42, %expert_w0_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %expert_acc_0_10 = "atlas.virtual_mxu_accumulate"(%s43, %expert_a_fp8_0_10, %expert_weight_0_10, %expert_acc_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %expert_a_0_11 = "atlas.virtual_restore"(%s44, %expert_a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_11 = "atlas.virtual_pack_fp8"(%expert_a_0_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46, %expert_w0_11 = "atlas.virtual_restore"(%s45, %expert_w0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s47, %expert_weight_0_11 = "atlas.virtual_mxu_load_weight"(%s46, %expert_w0_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %expert_acc_0_11 = "atlas.virtual_mxu_accumulate"(%s47, %expert_a_fp8_0_11, %expert_weight_0_11, %expert_acc_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %expert_a_0_12 = "atlas.virtual_restore"(%s48, %expert_a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_12 = "atlas.virtual_pack_fp8"(%expert_a_0_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s50, %expert_w0_12 = "atlas.virtual_restore"(%s49, %expert_w0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %expert_weight_0_12 = "atlas.virtual_mxu_load_weight"(%s50, %expert_w0_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %expert_acc_0_12 = "atlas.virtual_mxu_accumulate"(%s51, %expert_a_fp8_0_12, %expert_weight_0_12, %expert_acc_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %expert_a_0_13 = "atlas.virtual_restore"(%s52, %expert_a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_13 = "atlas.virtual_pack_fp8"(%expert_a_0_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54, %expert_w0_13 = "atlas.virtual_restore"(%s53, %expert_w0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %expert_weight_0_13 = "atlas.virtual_mxu_load_weight"(%s54, %expert_w0_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %expert_acc_0_13 = "atlas.virtual_mxu_accumulate"(%s55, %expert_a_fp8_0_13, %expert_weight_0_13, %expert_acc_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %expert_a_0_14 = "atlas.virtual_restore"(%s56, %expert_a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_14 = "atlas.virtual_pack_fp8"(%expert_a_0_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58, %expert_w0_14 = "atlas.virtual_restore"(%s57, %expert_w0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %expert_weight_0_14 = "atlas.virtual_mxu_load_weight"(%s58, %expert_w0_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %expert_acc_0_14 = "atlas.virtual_mxu_accumulate"(%s59, %expert_a_fp8_0_14, %expert_weight_0_14, %expert_acc_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %expert_a_0_15 = "atlas.virtual_restore"(%s60, %expert_a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_15 = "atlas.virtual_pack_fp8"(%expert_a_0_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %expert_w0_15 = "atlas.virtual_restore"(%s61, %expert_w0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s63, %expert_weight_0_15 = "atlas.virtual_mxu_load_weight"(%s62, %expert_w0_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %expert_acc_0_15 = "atlas.virtual_mxu_accumulate"(%s63, %expert_a_fp8_0_15, %expert_weight_0_15, %expert_acc_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %expert_a_0_16 = "atlas.virtual_restore"(%s64, %expert_a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_16 = "atlas.virtual_pack_fp8"(%expert_a_0_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s66, %expert_w0_16 = "atlas.virtual_restore"(%s65, %expert_w0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s67, %expert_weight_0_16 = "atlas.virtual_mxu_load_weight"(%s66, %expert_w0_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %expert_acc_0_16 = "atlas.virtual_mxu_accumulate"(%s67, %expert_a_fp8_0_16, %expert_weight_0_16, %expert_acc_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %expert_a_0_17 = "atlas.virtual_restore"(%s68, %expert_a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_17 = "atlas.virtual_pack_fp8"(%expert_a_0_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s70, %expert_w0_17 = "atlas.virtual_restore"(%s69, %expert_w0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s71, %expert_weight_0_17 = "atlas.virtual_mxu_load_weight"(%s70, %expert_w0_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %expert_acc_0_17 = "atlas.virtual_mxu_accumulate"(%s71, %expert_a_fp8_0_17, %expert_weight_0_17, %expert_acc_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %expert_a_0_18 = "atlas.virtual_restore"(%s72, %expert_a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_18 = "atlas.virtual_pack_fp8"(%expert_a_0_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s74, %expert_w0_18 = "atlas.virtual_restore"(%s73, %expert_w0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s75, %expert_weight_0_18 = "atlas.virtual_mxu_load_weight"(%s74, %expert_w0_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %expert_acc_0_18 = "atlas.virtual_mxu_accumulate"(%s75, %expert_a_fp8_0_18, %expert_weight_0_18, %expert_acc_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %expert_a_0_19 = "atlas.virtual_restore"(%s76, %expert_a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_19 = "atlas.virtual_pack_fp8"(%expert_a_0_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s78, %expert_w0_19 = "atlas.virtual_restore"(%s77, %expert_w0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %expert_weight_0_19 = "atlas.virtual_mxu_load_weight"(%s78, %expert_w0_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %expert_acc_0_19 = "atlas.virtual_mxu_accumulate"(%s79, %expert_a_fp8_0_19, %expert_weight_0_19, %expert_acc_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %expert_a_0_20 = "atlas.virtual_restore"(%s80, %expert_a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_20 = "atlas.virtual_pack_fp8"(%expert_a_0_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s82, %expert_w0_20 = "atlas.virtual_restore"(%s81, %expert_w0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %expert_weight_0_20 = "atlas.virtual_mxu_load_weight"(%s82, %expert_w0_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %expert_acc_0_20 = "atlas.virtual_mxu_accumulate"(%s83, %expert_a_fp8_0_20, %expert_weight_0_20, %expert_acc_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %expert_a_0_21 = "atlas.virtual_restore"(%s84, %expert_a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_21 = "atlas.virtual_pack_fp8"(%expert_a_0_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %expert_w0_21 = "atlas.virtual_restore"(%s85, %expert_w0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %expert_weight_0_21 = "atlas.virtual_mxu_load_weight"(%s86, %expert_w0_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %expert_acc_0_21 = "atlas.virtual_mxu_accumulate"(%s87, %expert_a_fp8_0_21, %expert_weight_0_21, %expert_acc_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %expert_a_0_22 = "atlas.virtual_restore"(%s88, %expert_a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_0_22 = "atlas.virtual_pack_fp8"(%expert_a_0_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s90, %expert_w0_22 = "atlas.virtual_restore"(%s89, %expert_w0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s91, %expert_weight_0_22 = "atlas.virtual_mxu_load_weight"(%s90, %expert_w0_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %expert_acc_0_22 = "atlas.virtual_mxu_accumulate"(%s91, %expert_a_fp8_0_22, %expert_weight_0_22, %expert_acc_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %expert_raw_0 = "atlas.virtual_mxu_readout_bf16"(%s92, %expert_acc_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_restore_scale_0 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %expert_scaled_0 = "atlas.virtual_vpu_binary"(%expert_raw_0, %expert_restore_scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s94 = "atlas.virtual_save"(%s93, %pre0_slot, %expert_scaled_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s95, %expert_a_1_0 = "atlas.virtual_restore"(%s94, %expert_a0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_0 = "atlas.virtual_pack_fp8"(%expert_a_1_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s96, %expert_w1_0 = "atlas.virtual_restore"(%s95, %expert_w1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s97, %expert_weight_1_0 = "atlas.virtual_mxu_load_weight"(%s96, %expert_w1_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s98, %expert_acc_1_0 = "atlas.virtual_mxu_reset"(%s97, %expert_a_fp8_1_0, %expert_weight_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s99, %expert_a_1_1 = "atlas.virtual_restore"(%s98, %expert_a1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_1 = "atlas.virtual_pack_fp8"(%expert_a_1_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s100, %expert_w1_1 = "atlas.virtual_restore"(%s99, %expert_w1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s101, %expert_weight_1_1 = "atlas.virtual_mxu_load_weight"(%s100, %expert_w1_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s102, %expert_acc_1_1 = "atlas.virtual_mxu_accumulate"(%s101, %expert_a_fp8_1_1, %expert_weight_1_1, %expert_acc_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s103, %expert_a_1_2 = "atlas.virtual_restore"(%s102, %expert_a2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_2 = "atlas.virtual_pack_fp8"(%expert_a_1_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s104, %expert_w1_2 = "atlas.virtual_restore"(%s103, %expert_w1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s105, %expert_weight_1_2 = "atlas.virtual_mxu_load_weight"(%s104, %expert_w1_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s106, %expert_acc_1_2 = "atlas.virtual_mxu_accumulate"(%s105, %expert_a_fp8_1_2, %expert_weight_1_2, %expert_acc_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s107, %expert_a_1_3 = "atlas.virtual_restore"(%s106, %expert_a3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_3 = "atlas.virtual_pack_fp8"(%expert_a_1_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s108, %expert_w1_3 = "atlas.virtual_restore"(%s107, %expert_w1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s109, %expert_weight_1_3 = "atlas.virtual_mxu_load_weight"(%s108, %expert_w1_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s110, %expert_acc_1_3 = "atlas.virtual_mxu_accumulate"(%s109, %expert_a_fp8_1_3, %expert_weight_1_3, %expert_acc_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s111, %expert_a_1_4 = "atlas.virtual_restore"(%s110, %expert_a4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_4 = "atlas.virtual_pack_fp8"(%expert_a_1_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s112, %expert_w1_4 = "atlas.virtual_restore"(%s111, %expert_w1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s113, %expert_weight_1_4 = "atlas.virtual_mxu_load_weight"(%s112, %expert_w1_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s114, %expert_acc_1_4 = "atlas.virtual_mxu_accumulate"(%s113, %expert_a_fp8_1_4, %expert_weight_1_4, %expert_acc_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s115, %expert_a_1_5 = "atlas.virtual_restore"(%s114, %expert_a5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_5 = "atlas.virtual_pack_fp8"(%expert_a_1_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s116, %expert_w1_5 = "atlas.virtual_restore"(%s115, %expert_w1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s117, %expert_weight_1_5 = "atlas.virtual_mxu_load_weight"(%s116, %expert_w1_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s118, %expert_acc_1_5 = "atlas.virtual_mxu_accumulate"(%s117, %expert_a_fp8_1_5, %expert_weight_1_5, %expert_acc_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s119, %expert_a_1_6 = "atlas.virtual_restore"(%s118, %expert_a6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_6 = "atlas.virtual_pack_fp8"(%expert_a_1_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s120, %expert_w1_6 = "atlas.virtual_restore"(%s119, %expert_w1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s121, %expert_weight_1_6 = "atlas.virtual_mxu_load_weight"(%s120, %expert_w1_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s122, %expert_acc_1_6 = "atlas.virtual_mxu_accumulate"(%s121, %expert_a_fp8_1_6, %expert_weight_1_6, %expert_acc_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s123, %expert_a_1_7 = "atlas.virtual_restore"(%s122, %expert_a7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_7 = "atlas.virtual_pack_fp8"(%expert_a_1_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s124, %expert_w1_7 = "atlas.virtual_restore"(%s123, %expert_w1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %expert_weight_1_7 = "atlas.virtual_mxu_load_weight"(%s124, %expert_w1_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %expert_acc_1_7 = "atlas.virtual_mxu_accumulate"(%s125, %expert_a_fp8_1_7, %expert_weight_1_7, %expert_acc_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %expert_a_1_8 = "atlas.virtual_restore"(%s126, %expert_a8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_8 = "atlas.virtual_pack_fp8"(%expert_a_1_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s128, %expert_w1_8 = "atlas.virtual_restore"(%s127, %expert_w1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %expert_weight_1_8 = "atlas.virtual_mxu_load_weight"(%s128, %expert_w1_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %expert_acc_1_8 = "atlas.virtual_mxu_accumulate"(%s129, %expert_a_fp8_1_8, %expert_weight_1_8, %expert_acc_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %expert_a_1_9 = "atlas.virtual_restore"(%s130, %expert_a9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_9 = "atlas.virtual_pack_fp8"(%expert_a_1_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s132, %expert_w1_9 = "atlas.virtual_restore"(%s131, %expert_w1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s133, %expert_weight_1_9 = "atlas.virtual_mxu_load_weight"(%s132, %expert_w1_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %expert_acc_1_9 = "atlas.virtual_mxu_accumulate"(%s133, %expert_a_fp8_1_9, %expert_weight_1_9, %expert_acc_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %expert_a_1_10 = "atlas.virtual_restore"(%s134, %expert_a10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_10 = "atlas.virtual_pack_fp8"(%expert_a_1_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s136, %expert_w1_10 = "atlas.virtual_restore"(%s135, %expert_w1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s137, %expert_weight_1_10 = "atlas.virtual_mxu_load_weight"(%s136, %expert_w1_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s138, %expert_acc_1_10 = "atlas.virtual_mxu_accumulate"(%s137, %expert_a_fp8_1_10, %expert_weight_1_10, %expert_acc_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s139, %expert_a_1_11 = "atlas.virtual_restore"(%s138, %expert_a11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_11 = "atlas.virtual_pack_fp8"(%expert_a_1_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s140, %expert_w1_11 = "atlas.virtual_restore"(%s139, %expert_w1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s141, %expert_weight_1_11 = "atlas.virtual_mxu_load_weight"(%s140, %expert_w1_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s142, %expert_acc_1_11 = "atlas.virtual_mxu_accumulate"(%s141, %expert_a_fp8_1_11, %expert_weight_1_11, %expert_acc_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s143, %expert_a_1_12 = "atlas.virtual_restore"(%s142, %expert_a12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_12 = "atlas.virtual_pack_fp8"(%expert_a_1_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s144, %expert_w1_12 = "atlas.virtual_restore"(%s143, %expert_w1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s145, %expert_weight_1_12 = "atlas.virtual_mxu_load_weight"(%s144, %expert_w1_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s146, %expert_acc_1_12 = "atlas.virtual_mxu_accumulate"(%s145, %expert_a_fp8_1_12, %expert_weight_1_12, %expert_acc_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s147, %expert_a_1_13 = "atlas.virtual_restore"(%s146, %expert_a13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_13 = "atlas.virtual_pack_fp8"(%expert_a_1_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s148, %expert_w1_13 = "atlas.virtual_restore"(%s147, %expert_w1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s149, %expert_weight_1_13 = "atlas.virtual_mxu_load_weight"(%s148, %expert_w1_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s150, %expert_acc_1_13 = "atlas.virtual_mxu_accumulate"(%s149, %expert_a_fp8_1_13, %expert_weight_1_13, %expert_acc_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s151, %expert_a_1_14 = "atlas.virtual_restore"(%s150, %expert_a14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_14 = "atlas.virtual_pack_fp8"(%expert_a_1_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s152, %expert_w1_14 = "atlas.virtual_restore"(%s151, %expert_w1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %expert_weight_1_14 = "atlas.virtual_mxu_load_weight"(%s152, %expert_w1_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %expert_acc_1_14 = "atlas.virtual_mxu_accumulate"(%s153, %expert_a_fp8_1_14, %expert_weight_1_14, %expert_acc_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %expert_a_1_15 = "atlas.virtual_restore"(%s154, %expert_a15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_15 = "atlas.virtual_pack_fp8"(%expert_a_1_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s156, %expert_w1_15 = "atlas.virtual_restore"(%s155, %expert_w1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %expert_weight_1_15 = "atlas.virtual_mxu_load_weight"(%s156, %expert_w1_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %expert_acc_1_15 = "atlas.virtual_mxu_accumulate"(%s157, %expert_a_fp8_1_15, %expert_weight_1_15, %expert_acc_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %expert_a_1_16 = "atlas.virtual_restore"(%s158, %expert_a16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_16 = "atlas.virtual_pack_fp8"(%expert_a_1_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s160, %expert_w1_16 = "atlas.virtual_restore"(%s159, %expert_w1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s161, %expert_weight_1_16 = "atlas.virtual_mxu_load_weight"(%s160, %expert_w1_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s162, %expert_acc_1_16 = "atlas.virtual_mxu_accumulate"(%s161, %expert_a_fp8_1_16, %expert_weight_1_16, %expert_acc_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s163, %expert_a_1_17 = "atlas.virtual_restore"(%s162, %expert_a17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_17 = "atlas.virtual_pack_fp8"(%expert_a_1_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s164, %expert_w1_17 = "atlas.virtual_restore"(%s163, %expert_w1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s165, %expert_weight_1_17 = "atlas.virtual_mxu_load_weight"(%s164, %expert_w1_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s166, %expert_acc_1_17 = "atlas.virtual_mxu_accumulate"(%s165, %expert_a_fp8_1_17, %expert_weight_1_17, %expert_acc_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %expert_a_1_18 = "atlas.virtual_restore"(%s166, %expert_a18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_18 = "atlas.virtual_pack_fp8"(%expert_a_1_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s168, %expert_w1_18 = "atlas.virtual_restore"(%s167, %expert_w1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s169, %expert_weight_1_18 = "atlas.virtual_mxu_load_weight"(%s168, %expert_w1_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s170, %expert_acc_1_18 = "atlas.virtual_mxu_accumulate"(%s169, %expert_a_fp8_1_18, %expert_weight_1_18, %expert_acc_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s171, %expert_a_1_19 = "atlas.virtual_restore"(%s170, %expert_a19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_19 = "atlas.virtual_pack_fp8"(%expert_a_1_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s172, %expert_w1_19 = "atlas.virtual_restore"(%s171, %expert_w1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s173, %expert_weight_1_19 = "atlas.virtual_mxu_load_weight"(%s172, %expert_w1_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s174, %expert_acc_1_19 = "atlas.virtual_mxu_accumulate"(%s173, %expert_a_fp8_1_19, %expert_weight_1_19, %expert_acc_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s175, %expert_a_1_20 = "atlas.virtual_restore"(%s174, %expert_a20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_20 = "atlas.virtual_pack_fp8"(%expert_a_1_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s176, %expert_w1_20 = "atlas.virtual_restore"(%s175, %expert_w1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s177, %expert_weight_1_20 = "atlas.virtual_mxu_load_weight"(%s176, %expert_w1_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s178, %expert_acc_1_20 = "atlas.virtual_mxu_accumulate"(%s177, %expert_a_fp8_1_20, %expert_weight_1_20, %expert_acc_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s179, %expert_a_1_21 = "atlas.virtual_restore"(%s178, %expert_a21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_21 = "atlas.virtual_pack_fp8"(%expert_a_1_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s180, %expert_w1_21 = "atlas.virtual_restore"(%s179, %expert_w1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s181, %expert_weight_1_21 = "atlas.virtual_mxu_load_weight"(%s180, %expert_w1_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s182, %expert_acc_1_21 = "atlas.virtual_mxu_accumulate"(%s181, %expert_a_fp8_1_21, %expert_weight_1_21, %expert_acc_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s183, %expert_a_1_22 = "atlas.virtual_restore"(%s182, %expert_a22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_a_fp8_1_22 = "atlas.virtual_pack_fp8"(%expert_a_1_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s184, %expert_w1_22 = "atlas.virtual_restore"(%s183, %expert_w1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %expert_weight_1_22 = "atlas.virtual_mxu_load_weight"(%s184, %expert_w1_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %expert_acc_1_22 = "atlas.virtual_mxu_accumulate"(%s185, %expert_a_fp8_1_22, %expert_weight_1_22, %expert_acc_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %expert_raw_1 = "atlas.virtual_mxu_readout_bf16"(%s186, %expert_acc_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %expert_restore_scale_1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %expert_scaled_1 = "atlas.virtual_vpu_binary"(%expert_raw_1, %expert_restore_scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s188 = "atlas.virtual_save"(%s187, %pre1_slot, %expert_scaled_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s189, %pre0 = "atlas.virtual_restore"(%s188, %pre0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s190, %pre1 = "atlas.virtual_restore"(%s189, %pre1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s191, %cos = "atlas.virtual_restore"(%s190, %cos_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s192, %sin = "atlas.virtual_restore"(%s191, %sin_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %x0_cos = "atlas.virtual_vpu_binary"(%pre0, %cos) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x1_sin = "atlas.virtual_vpu_binary"(%pre1, %sin) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k0_rope = "atlas.virtual_vpu_binary"(%x0_cos, %x1_sin) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x1_cos = "atlas.virtual_vpu_binary"(%pre1, %cos) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %x0_sin = "atlas.virtual_vpu_binary"(%pre0, %sin) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k1_rope = "atlas.virtual_vpu_binary"(%x1_cos, %x0_sin) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %k0_fp8 = "atlas.virtual_pack_fp8"(%k0_rope) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s193 = "atlas.virtual_save"(%s192, %k0_target_slot, %k0_fp8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %k1_fp8 = "atlas.virtual_pack_fp8"(%k1_rope) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s194 = "atlas.virtual_save"(%s193, %k1_target_slot, %k1_fp8) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    return %s194 : !atlas.virtual_state
  }
}
