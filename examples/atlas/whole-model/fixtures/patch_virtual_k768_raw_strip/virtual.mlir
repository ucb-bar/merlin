// Pretrained Conv2d weights and checked raw BF16 image-strip aliases; registered virtual compiler input.
module {
  func.func @smolvla_patch_k768() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %activation_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_23_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150784 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151296 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151808 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152320 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152832 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_23_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153344 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %bias_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %output_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %activation_0 = "atlas.virtual_restore"(%s0, %activation_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %weight_0 = "atlas.virtual_restore"(%s1, %weight_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_0 = "atlas.virtual_pack_fp8"(%activation_0) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %weight_handle_0 = "atlas.virtual_mxu_load_weight"(%s2, %weight_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc_0 = "atlas.virtual_mxu_reset"(%s3, %packed_0, %weight_handle_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %activation_1 = "atlas.virtual_restore"(%s4, %activation_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s6, %weight_1 = "atlas.virtual_restore"(%s5, %weight_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_1 = "atlas.virtual_pack_fp8"(%activation_1) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s7, %weight_handle_1 = "atlas.virtual_mxu_load_weight"(%s6, %weight_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc_1 = "atlas.virtual_mxu_accumulate"(%s7, %packed_1, %weight_handle_1, %acc_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %activation_2 = "atlas.virtual_restore"(%s8, %activation_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s10, %weight_2 = "atlas.virtual_restore"(%s9, %weight_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_2 = "atlas.virtual_pack_fp8"(%activation_2) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s11, %weight_handle_2 = "atlas.virtual_mxu_load_weight"(%s10, %weight_2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %acc_2 = "atlas.virtual_mxu_accumulate"(%s11, %packed_2, %weight_handle_2, %acc_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %activation_3 = "atlas.virtual_restore"(%s12, %activation_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s14, %weight_3 = "atlas.virtual_restore"(%s13, %weight_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_3 = "atlas.virtual_pack_fp8"(%activation_3) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s15, %weight_handle_3 = "atlas.virtual_mxu_load_weight"(%s14, %weight_3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %acc_3 = "atlas.virtual_mxu_accumulate"(%s15, %packed_3, %weight_handle_3, %acc_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %activation_4 = "atlas.virtual_restore"(%s16, %activation_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s18, %weight_4 = "atlas.virtual_restore"(%s17, %weight_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_4 = "atlas.virtual_pack_fp8"(%activation_4) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s19, %weight_handle_4 = "atlas.virtual_mxu_load_weight"(%s18, %weight_4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %acc_4 = "atlas.virtual_mxu_accumulate"(%s19, %packed_4, %weight_handle_4, %acc_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %activation_5 = "atlas.virtual_restore"(%s20, %activation_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s22, %weight_5 = "atlas.virtual_restore"(%s21, %weight_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_5 = "atlas.virtual_pack_fp8"(%activation_5) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s23, %weight_handle_5 = "atlas.virtual_mxu_load_weight"(%s22, %weight_5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %acc_5 = "atlas.virtual_mxu_accumulate"(%s23, %packed_5, %weight_handle_5, %acc_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %activation_6 = "atlas.virtual_restore"(%s24, %activation_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s26, %weight_6 = "atlas.virtual_restore"(%s25, %weight_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_6 = "atlas.virtual_pack_fp8"(%activation_6) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s27, %weight_handle_6 = "atlas.virtual_mxu_load_weight"(%s26, %weight_6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %acc_6 = "atlas.virtual_mxu_accumulate"(%s27, %packed_6, %weight_handle_6, %acc_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %activation_7 = "atlas.virtual_restore"(%s28, %activation_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s30, %weight_7 = "atlas.virtual_restore"(%s29, %weight_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_7 = "atlas.virtual_pack_fp8"(%activation_7) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s31, %weight_handle_7 = "atlas.virtual_mxu_load_weight"(%s30, %weight_7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %acc_7 = "atlas.virtual_mxu_accumulate"(%s31, %packed_7, %weight_handle_7, %acc_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %activation_8 = "atlas.virtual_restore"(%s32, %activation_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s34, %weight_8 = "atlas.virtual_restore"(%s33, %weight_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_8 = "atlas.virtual_pack_fp8"(%activation_8) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s35, %weight_handle_8 = "atlas.virtual_mxu_load_weight"(%s34, %weight_8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %acc_8 = "atlas.virtual_mxu_accumulate"(%s35, %packed_8, %weight_handle_8, %acc_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %activation_9 = "atlas.virtual_restore"(%s36, %activation_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s38, %weight_9 = "atlas.virtual_restore"(%s37, %weight_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_9 = "atlas.virtual_pack_fp8"(%activation_9) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s39, %weight_handle_9 = "atlas.virtual_mxu_load_weight"(%s38, %weight_9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %acc_9 = "atlas.virtual_mxu_accumulate"(%s39, %packed_9, %weight_handle_9, %acc_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %activation_10 = "atlas.virtual_restore"(%s40, %activation_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s42, %weight_10 = "atlas.virtual_restore"(%s41, %weight_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_10 = "atlas.virtual_pack_fp8"(%activation_10) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s43, %weight_handle_10 = "atlas.virtual_mxu_load_weight"(%s42, %weight_10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %acc_10 = "atlas.virtual_mxu_accumulate"(%s43, %packed_10, %weight_handle_10, %acc_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %activation_11 = "atlas.virtual_restore"(%s44, %activation_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s46, %weight_11 = "atlas.virtual_restore"(%s45, %weight_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_11 = "atlas.virtual_pack_fp8"(%activation_11) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s47, %weight_handle_11 = "atlas.virtual_mxu_load_weight"(%s46, %weight_11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %acc_11 = "atlas.virtual_mxu_accumulate"(%s47, %packed_11, %weight_handle_11, %acc_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %activation_12 = "atlas.virtual_restore"(%s48, %activation_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s50, %weight_12 = "atlas.virtual_restore"(%s49, %weight_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_12 = "atlas.virtual_pack_fp8"(%activation_12) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s51, %weight_handle_12 = "atlas.virtual_mxu_load_weight"(%s50, %weight_12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %acc_12 = "atlas.virtual_mxu_accumulate"(%s51, %packed_12, %weight_handle_12, %acc_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %activation_13 = "atlas.virtual_restore"(%s52, %activation_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s54, %weight_13 = "atlas.virtual_restore"(%s53, %weight_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_13 = "atlas.virtual_pack_fp8"(%activation_13) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s55, %weight_handle_13 = "atlas.virtual_mxu_load_weight"(%s54, %weight_13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc_13 = "atlas.virtual_mxu_accumulate"(%s55, %packed_13, %weight_handle_13, %acc_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %activation_14 = "atlas.virtual_restore"(%s56, %activation_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s58, %weight_14 = "atlas.virtual_restore"(%s57, %weight_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_14 = "atlas.virtual_pack_fp8"(%activation_14) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s59, %weight_handle_14 = "atlas.virtual_mxu_load_weight"(%s58, %weight_14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %acc_14 = "atlas.virtual_mxu_accumulate"(%s59, %packed_14, %weight_handle_14, %acc_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %activation_15 = "atlas.virtual_restore"(%s60, %activation_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s62, %weight_15 = "atlas.virtual_restore"(%s61, %weight_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_15 = "atlas.virtual_pack_fp8"(%activation_15) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s63, %weight_handle_15 = "atlas.virtual_mxu_load_weight"(%s62, %weight_15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %acc_15 = "atlas.virtual_mxu_accumulate"(%s63, %packed_15, %weight_handle_15, %acc_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %activation_16 = "atlas.virtual_restore"(%s64, %activation_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s66, %weight_16 = "atlas.virtual_restore"(%s65, %weight_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_16 = "atlas.virtual_pack_fp8"(%activation_16) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s67, %weight_handle_16 = "atlas.virtual_mxu_load_weight"(%s66, %weight_16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %acc_16 = "atlas.virtual_mxu_accumulate"(%s67, %packed_16, %weight_handle_16, %acc_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %activation_17 = "atlas.virtual_restore"(%s68, %activation_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s70, %weight_17 = "atlas.virtual_restore"(%s69, %weight_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_17 = "atlas.virtual_pack_fp8"(%activation_17) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s71, %weight_handle_17 = "atlas.virtual_mxu_load_weight"(%s70, %weight_17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %acc_17 = "atlas.virtual_mxu_accumulate"(%s71, %packed_17, %weight_handle_17, %acc_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %activation_18 = "atlas.virtual_restore"(%s72, %activation_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s74, %weight_18 = "atlas.virtual_restore"(%s73, %weight_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_18 = "atlas.virtual_pack_fp8"(%activation_18) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s75, %weight_handle_18 = "atlas.virtual_mxu_load_weight"(%s74, %weight_18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %acc_18 = "atlas.virtual_mxu_accumulate"(%s75, %packed_18, %weight_handle_18, %acc_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %activation_19 = "atlas.virtual_restore"(%s76, %activation_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s78, %weight_19 = "atlas.virtual_restore"(%s77, %weight_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_19 = "atlas.virtual_pack_fp8"(%activation_19) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s79, %weight_handle_19 = "atlas.virtual_mxu_load_weight"(%s78, %weight_19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %acc_19 = "atlas.virtual_mxu_accumulate"(%s79, %packed_19, %weight_handle_19, %acc_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %activation_20 = "atlas.virtual_restore"(%s80, %activation_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s82, %weight_20 = "atlas.virtual_restore"(%s81, %weight_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_20 = "atlas.virtual_pack_fp8"(%activation_20) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s83, %weight_handle_20 = "atlas.virtual_mxu_load_weight"(%s82, %weight_20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %acc_20 = "atlas.virtual_mxu_accumulate"(%s83, %packed_20, %weight_handle_20, %acc_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %activation_21 = "atlas.virtual_restore"(%s84, %activation_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s86, %weight_21 = "atlas.virtual_restore"(%s85, %weight_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_21 = "atlas.virtual_pack_fp8"(%activation_21) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s87, %weight_handle_21 = "atlas.virtual_mxu_load_weight"(%s86, %weight_21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc_21 = "atlas.virtual_mxu_accumulate"(%s87, %packed_21, %weight_handle_21, %acc_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %activation_22 = "atlas.virtual_restore"(%s88, %activation_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s90, %weight_22 = "atlas.virtual_restore"(%s89, %weight_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_22 = "atlas.virtual_pack_fp8"(%activation_22) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s91, %weight_handle_22 = "atlas.virtual_mxu_load_weight"(%s90, %weight_22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %acc_22 = "atlas.virtual_mxu_accumulate"(%s91, %packed_22, %weight_handle_22, %acc_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %activation_23 = "atlas.virtual_restore"(%s92, %activation_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s94, %weight_23 = "atlas.virtual_restore"(%s93, %weight_23_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed_23 = "atlas.virtual_pack_fp8"(%activation_23) {scale_code = 120 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s95, %weight_handle_23 = "atlas.virtual_mxu_load_weight"(%s94, %weight_23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s96, %acc_23 = "atlas.virtual_mxu_accumulate"(%s95, %packed_23, %weight_handle_23, %acc_22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %raw_result = "atlas.virtual_mxu_readout_bf16"(%s96, %acc_23) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s98, %bias = "atlas.virtual_restore"(%s97, %bias_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scale = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %restored = "atlas.virtual_vpu_binary"(%raw_result, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %output = "atlas.virtual_vpu_binary"(%restored, %bias) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s99 = "atlas.virtual_save"(%s98, %output_slot, %output) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s99 : !atlas.virtual_state
  }
}
