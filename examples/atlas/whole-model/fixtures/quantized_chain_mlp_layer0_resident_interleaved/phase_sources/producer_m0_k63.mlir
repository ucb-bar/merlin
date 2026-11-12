// Source-derived expert gate/up tile 63; numerical SiLU x up output stays in VMEM.
// Full gate/up weight fixture sha256 d567373e2c787915b556a39f13d045c465af795579c7f76a56c047bada956a3f
module {
  func.func @expert_product_m0_63() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197120 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152832 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197632 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153344 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 197888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198144 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153856 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154368 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 198912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154880 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155392 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 199936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155904 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156416 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 200960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150784 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156928 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151296 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157440 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 201984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151808 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157952 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152320 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 202752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158464 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %gate_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159488 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %up_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160000 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %product_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 192768 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %scale = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %half = "atlas.virtual_vpu_splat"() {bits = 16128 : i32} : () -> !atlas.virtual_bf16
    %one = "atlas.virtual_vpu_splat"() {bits = 16256 : i32} : () -> !atlas.virtual_bf16
    %s1, %shared_a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s2, %g_w0 = "atlas.virtual_restore"(%s1, %g_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %g_weight0 = "atlas.virtual_mxu_load_weight"(%s2, %g_w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %g_acc0 = "atlas.virtual_mxu_reset"(%s3, %shared_a0, %g_weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %u_w0 = "atlas.virtual_restore"(%s4, %u_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s6, %u_weight0 = "atlas.virtual_mxu_load_weight"(%s5, %u_w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s7, %u_acc0 = "atlas.virtual_mxu_reset"(%s6, %shared_a0, %u_weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s8, %shared_a1 = "atlas.virtual_restore"(%s7, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s9, %g_w1 = "atlas.virtual_restore"(%s8, %g_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s10, %g_weight1 = "atlas.virtual_mxu_load_weight"(%s9, %g_w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s11, %g_acc1 = "atlas.virtual_mxu_accumulate"(%s10, %shared_a1, %g_weight1, %g_acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s12, %u_w1 = "atlas.virtual_restore"(%s11, %u_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s13, %u_weight1 = "atlas.virtual_mxu_load_weight"(%s12, %u_w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s14, %u_acc1 = "atlas.virtual_mxu_accumulate"(%s13, %shared_a1, %u_weight1, %u_acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s15, %shared_a2 = "atlas.virtual_restore"(%s14, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s16, %g_w2 = "atlas.virtual_restore"(%s15, %g_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s17, %g_weight2 = "atlas.virtual_mxu_load_weight"(%s16, %g_w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s18, %g_acc2 = "atlas.virtual_mxu_accumulate"(%s17, %shared_a2, %g_weight2, %g_acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s19, %u_w2 = "atlas.virtual_restore"(%s18, %u_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s20, %u_weight2 = "atlas.virtual_mxu_load_weight"(%s19, %u_w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s21, %u_acc2 = "atlas.virtual_mxu_accumulate"(%s20, %shared_a2, %u_weight2, %u_acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s22, %shared_a3 = "atlas.virtual_restore"(%s21, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %g_w3 = "atlas.virtual_restore"(%s22, %g_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s24, %g_weight3 = "atlas.virtual_mxu_load_weight"(%s23, %g_w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s25, %g_acc3 = "atlas.virtual_mxu_accumulate"(%s24, %shared_a3, %g_weight3, %g_acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s26, %u_w3 = "atlas.virtual_restore"(%s25, %u_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %u_weight3 = "atlas.virtual_mxu_load_weight"(%s26, %u_w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %u_acc3 = "atlas.virtual_mxu_accumulate"(%s27, %shared_a3, %u_weight3, %u_acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %shared_a4 = "atlas.virtual_restore"(%s28, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s30, %g_w4 = "atlas.virtual_restore"(%s29, %g_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %g_weight4 = "atlas.virtual_mxu_load_weight"(%s30, %g_w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %g_acc4 = "atlas.virtual_mxu_accumulate"(%s31, %shared_a4, %g_weight4, %g_acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %u_w4 = "atlas.virtual_restore"(%s32, %u_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s34, %u_weight4 = "atlas.virtual_mxu_load_weight"(%s33, %u_w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s35, %u_acc4 = "atlas.virtual_mxu_accumulate"(%s34, %shared_a4, %u_weight4, %u_acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s36, %shared_a5 = "atlas.virtual_restore"(%s35, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s37, %g_w5 = "atlas.virtual_restore"(%s36, %g_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s38, %g_weight5 = "atlas.virtual_mxu_load_weight"(%s37, %g_w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s39, %g_acc5 = "atlas.virtual_mxu_accumulate"(%s38, %shared_a5, %g_weight5, %g_acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s40, %u_w5 = "atlas.virtual_restore"(%s39, %u_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s41, %u_weight5 = "atlas.virtual_mxu_load_weight"(%s40, %u_w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s42, %u_acc5 = "atlas.virtual_mxu_accumulate"(%s41, %shared_a5, %u_weight5, %u_acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s43, %shared_a6 = "atlas.virtual_restore"(%s42, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s44, %g_w6 = "atlas.virtual_restore"(%s43, %g_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s45, %g_weight6 = "atlas.virtual_mxu_load_weight"(%s44, %g_w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s46, %g_acc6 = "atlas.virtual_mxu_accumulate"(%s45, %shared_a6, %g_weight6, %g_acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s47, %u_w6 = "atlas.virtual_restore"(%s46, %u_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s48, %u_weight6 = "atlas.virtual_mxu_load_weight"(%s47, %u_w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s49, %u_acc6 = "atlas.virtual_mxu_accumulate"(%s48, %shared_a6, %u_weight6, %u_acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s50, %shared_a7 = "atlas.virtual_restore"(%s49, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %g_w7 = "atlas.virtual_restore"(%s50, %g_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s52, %g_weight7 = "atlas.virtual_mxu_load_weight"(%s51, %g_w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s53, %g_acc7 = "atlas.virtual_mxu_accumulate"(%s52, %shared_a7, %g_weight7, %g_acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s54, %u_w7 = "atlas.virtual_restore"(%s53, %u_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %u_weight7 = "atlas.virtual_mxu_load_weight"(%s54, %u_w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %u_acc7 = "atlas.virtual_mxu_accumulate"(%s55, %shared_a7, %u_weight7, %u_acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %shared_a8 = "atlas.virtual_restore"(%s56, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s58, %g_w8 = "atlas.virtual_restore"(%s57, %g_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %g_weight8 = "atlas.virtual_mxu_load_weight"(%s58, %g_w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %g_acc8 = "atlas.virtual_mxu_accumulate"(%s59, %shared_a8, %g_weight8, %g_acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %u_w8 = "atlas.virtual_restore"(%s60, %u_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s62, %u_weight8 = "atlas.virtual_mxu_load_weight"(%s61, %u_w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s63, %u_acc8 = "atlas.virtual_mxu_accumulate"(%s62, %shared_a8, %u_weight8, %u_acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s64, %shared_a9 = "atlas.virtual_restore"(%s63, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s65, %g_w9 = "atlas.virtual_restore"(%s64, %g_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s66, %g_weight9 = "atlas.virtual_mxu_load_weight"(%s65, %g_w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s67, %g_acc9 = "atlas.virtual_mxu_accumulate"(%s66, %shared_a9, %g_weight9, %g_acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s68, %u_w9 = "atlas.virtual_restore"(%s67, %u_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s69, %u_weight9 = "atlas.virtual_mxu_load_weight"(%s68, %u_w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s70, %u_acc9 = "atlas.virtual_mxu_accumulate"(%s69, %shared_a9, %u_weight9, %u_acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s71, %shared_a10 = "atlas.virtual_restore"(%s70, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s72, %g_w10 = "atlas.virtual_restore"(%s71, %g_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s73, %g_weight10 = "atlas.virtual_mxu_load_weight"(%s72, %g_w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s74, %g_acc10 = "atlas.virtual_mxu_accumulate"(%s73, %shared_a10, %g_weight10, %g_acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s75, %u_w10 = "atlas.virtual_restore"(%s74, %u_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s76, %u_weight10 = "atlas.virtual_mxu_load_weight"(%s75, %u_w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s77, %u_acc10 = "atlas.virtual_mxu_accumulate"(%s76, %shared_a10, %u_weight10, %u_acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s78, %shared_a11 = "atlas.virtual_restore"(%s77, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %g_w11 = "atlas.virtual_restore"(%s78, %g_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s80, %g_weight11 = "atlas.virtual_mxu_load_weight"(%s79, %g_w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s81, %g_acc11 = "atlas.virtual_mxu_accumulate"(%s80, %shared_a11, %g_weight11, %g_acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s82, %u_w11 = "atlas.virtual_restore"(%s81, %u_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %u_weight11 = "atlas.virtual_mxu_load_weight"(%s82, %u_w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %u_acc11 = "atlas.virtual_mxu_accumulate"(%s83, %shared_a11, %u_weight11, %u_acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %shared_a12 = "atlas.virtual_restore"(%s84, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s86, %g_w12 = "atlas.virtual_restore"(%s85, %g_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %g_weight12 = "atlas.virtual_mxu_load_weight"(%s86, %g_w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %g_acc12 = "atlas.virtual_mxu_accumulate"(%s87, %shared_a12, %g_weight12, %g_acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %u_w12 = "atlas.virtual_restore"(%s88, %u_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s90, %u_weight12 = "atlas.virtual_mxu_load_weight"(%s89, %u_w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s91, %u_acc12 = "atlas.virtual_mxu_accumulate"(%s90, %shared_a12, %u_weight12, %u_acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s92, %shared_a13 = "atlas.virtual_restore"(%s91, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s93, %g_w13 = "atlas.virtual_restore"(%s92, %g_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %g_weight13 = "atlas.virtual_mxu_load_weight"(%s93, %g_w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s95, %g_acc13 = "atlas.virtual_mxu_accumulate"(%s94, %shared_a13, %g_weight13, %g_acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s96, %u_w13 = "atlas.virtual_restore"(%s95, %u_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s97, %u_weight13 = "atlas.virtual_mxu_load_weight"(%s96, %u_w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s98, %u_acc13 = "atlas.virtual_mxu_accumulate"(%s97, %shared_a13, %u_weight13, %u_acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s99, %shared_a14 = "atlas.virtual_restore"(%s98, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s100, %g_w14 = "atlas.virtual_restore"(%s99, %g_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s101, %g_weight14 = "atlas.virtual_mxu_load_weight"(%s100, %g_w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s102, %g_acc14 = "atlas.virtual_mxu_accumulate"(%s101, %shared_a14, %g_weight14, %g_acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s103, %u_w14 = "atlas.virtual_restore"(%s102, %u_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s104, %u_weight14 = "atlas.virtual_mxu_load_weight"(%s103, %u_w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s105, %u_acc14 = "atlas.virtual_mxu_accumulate"(%s104, %shared_a14, %u_weight14, %u_acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s106, %shared_a15 = "atlas.virtual_restore"(%s105, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s107, %g_w15 = "atlas.virtual_restore"(%s106, %g_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s108, %g_weight15 = "atlas.virtual_mxu_load_weight"(%s107, %g_w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s109, %g_acc15 = "atlas.virtual_mxu_accumulate"(%s108, %shared_a15, %g_weight15, %g_acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s110, %u_w15 = "atlas.virtual_restore"(%s109, %u_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %u_weight15 = "atlas.virtual_mxu_load_weight"(%s110, %u_w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %u_acc15 = "atlas.virtual_mxu_accumulate"(%s111, %shared_a15, %u_weight15, %u_acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %shared_a16 = "atlas.virtual_restore"(%s112, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s114, %g_w16 = "atlas.virtual_restore"(%s113, %g_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %g_weight16 = "atlas.virtual_mxu_load_weight"(%s114, %g_w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %g_acc16 = "atlas.virtual_mxu_accumulate"(%s115, %shared_a16, %g_weight16, %g_acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %u_w16 = "atlas.virtual_restore"(%s116, %u_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s118, %u_weight16 = "atlas.virtual_mxu_load_weight"(%s117, %u_w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s119, %u_acc16 = "atlas.virtual_mxu_accumulate"(%s118, %shared_a16, %u_weight16, %u_acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s120, %shared_a17 = "atlas.virtual_restore"(%s119, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s121, %g_w17 = "atlas.virtual_restore"(%s120, %g_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s122, %g_weight17 = "atlas.virtual_mxu_load_weight"(%s121, %g_w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s123, %g_acc17 = "atlas.virtual_mxu_accumulate"(%s122, %shared_a17, %g_weight17, %g_acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s124, %u_w17 = "atlas.virtual_restore"(%s123, %u_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %u_weight17 = "atlas.virtual_mxu_load_weight"(%s124, %u_w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %u_acc17 = "atlas.virtual_mxu_accumulate"(%s125, %shared_a17, %u_weight17, %u_acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %shared_a18 = "atlas.virtual_restore"(%s126, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s128, %g_w18 = "atlas.virtual_restore"(%s127, %g_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %g_weight18 = "atlas.virtual_mxu_load_weight"(%s128, %g_w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %g_acc18 = "atlas.virtual_mxu_accumulate"(%s129, %shared_a18, %g_weight18, %g_acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %u_w18 = "atlas.virtual_restore"(%s130, %u_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s132, %u_weight18 = "atlas.virtual_mxu_load_weight"(%s131, %u_w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s133, %u_acc18 = "atlas.virtual_mxu_accumulate"(%s132, %shared_a18, %u_weight18, %u_acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s134, %shared_a19 = "atlas.virtual_restore"(%s133, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s135, %g_w19 = "atlas.virtual_restore"(%s134, %g_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s136, %g_weight19 = "atlas.virtual_mxu_load_weight"(%s135, %g_w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s137, %g_acc19 = "atlas.virtual_mxu_accumulate"(%s136, %shared_a19, %g_weight19, %g_acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s138, %u_w19 = "atlas.virtual_restore"(%s137, %u_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s139, %u_weight19 = "atlas.virtual_mxu_load_weight"(%s138, %u_w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s140, %u_acc19 = "atlas.virtual_mxu_accumulate"(%s139, %shared_a19, %u_weight19, %u_acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s141, %shared_a20 = "atlas.virtual_restore"(%s140, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s142, %g_w20 = "atlas.virtual_restore"(%s141, %g_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s143, %g_weight20 = "atlas.virtual_mxu_load_weight"(%s142, %g_w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s144, %g_acc20 = "atlas.virtual_mxu_accumulate"(%s143, %shared_a20, %g_weight20, %g_acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s145, %u_w20 = "atlas.virtual_restore"(%s144, %u_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s146, %u_weight20 = "atlas.virtual_mxu_load_weight"(%s145, %u_w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s147, %u_acc20 = "atlas.virtual_mxu_accumulate"(%s146, %shared_a20, %u_weight20, %u_acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s148, %shared_a21 = "atlas.virtual_restore"(%s147, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s149, %g_w21 = "atlas.virtual_restore"(%s148, %g_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s150, %g_weight21 = "atlas.virtual_mxu_load_weight"(%s149, %g_w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s151, %g_acc21 = "atlas.virtual_mxu_accumulate"(%s150, %shared_a21, %g_weight21, %g_acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s152, %u_w21 = "atlas.virtual_restore"(%s151, %u_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %u_weight21 = "atlas.virtual_mxu_load_weight"(%s152, %u_w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %u_acc21 = "atlas.virtual_mxu_accumulate"(%s153, %shared_a21, %u_weight21, %u_acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %shared_a22 = "atlas.virtual_restore"(%s154, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s156, %g_w22 = "atlas.virtual_restore"(%s155, %g_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %g_weight22 = "atlas.virtual_mxu_load_weight"(%s156, %g_w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %g_acc22 = "atlas.virtual_mxu_accumulate"(%s157, %shared_a22, %g_weight22, %g_acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %u_w22 = "atlas.virtual_restore"(%s158, %u_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s160, %u_weight22 = "atlas.virtual_mxu_load_weight"(%s159, %u_w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s161, %u_acc22 = "atlas.virtual_mxu_accumulate"(%s160, %shared_a22, %u_weight22, %u_acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s162, %g_dot = "atlas.virtual_mxu_readout_bf16"(%s161, %g_acc22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %g_result = "atlas.virtual_vpu_binary"(%g_dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s163, %u_dot = "atlas.virtual_mxu_readout_bf16"(%s162, %u_acc22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %u_result = "atlas.virtual_vpu_binary"(%u_dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s164 = "atlas.virtual_save"(%s163, %gate_slot, %g_result) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s165 = "atlas.virtual_save"(%s164, %up_slot, %u_result) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %gate_half = "atlas.virtual_vpu_binary"(%g_result, %half) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %tanh = "atlas.virtual_vpu_unary"(%gate_half) {kind = "tanh"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %one_plus = "atlas.virtual_vpu_binary"(%one, %tanh) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %silu = "atlas.virtual_vpu_binary"(%gate_half, %one_plus) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %product = "atlas.virtual_vpu_binary"(%silu, %u_result) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s166 = "atlas.virtual_save"(%s165, %product_slot, %product) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s166 : !atlas.virtual_state
  }
}
