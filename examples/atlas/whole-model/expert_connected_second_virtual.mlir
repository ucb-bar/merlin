// Distinct second gate/up N32 channels, SiLU and second down K32 partial.
// Prior numerical outputs stay in VMEM; only immutable weights are replaced.
// Fixture sha256 gate=f70bc7f6e1598e6b7f0db340756199db244d9889477c8ae79b17d47b29890441 up=04636dc45d99c188151e4119ee687133f1df8a438329aa470b7b44889908ce9f down=c801514021d1db8749f9e842f4e27486fa1ffdb20ff6632ad7edaac56abe7ceb
module {
  func.func @expert_connected_second_channels() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152832 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153344 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_4 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 153856 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_5 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_6 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154368 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_7 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_8 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 154880 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_9 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_10 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155392 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_11 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_12 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 155904 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_13 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_14 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156416 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_15 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150784 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_16 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 156928 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_17 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151296 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_18 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157440 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_19 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151808 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_20 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 157952 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_21 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152320 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_22 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %g_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %u_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158464 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %d_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %y_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162560 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161024 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %up_out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161536 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %silu_out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162048 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %half = "atlas.virtual_vpu_splat"() {bits = 16128 : i32} : () -> !atlas.virtual_bf16
    %one = "atlas.virtual_vpu_splat"() {bits = 16256 : i32} : () -> !atlas.virtual_bf16
    %s1, %g_a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %g_w0 = "atlas.virtual_restore"(%s1, %g_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed0 = "atlas.virtual_pack_fp8"(%g_a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %g_weight0 = "atlas.virtual_mxu_load_weight"(%s2, %g_w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %g_acc0 = "atlas.virtual_mxu_reset"(%s3, %g_packed0, %g_weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %g_a1 = "atlas.virtual_restore"(%s4, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s6, %g_w1 = "atlas.virtual_restore"(%s5, %g_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed1 = "atlas.virtual_pack_fp8"(%g_a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s7, %g_weight1 = "atlas.virtual_mxu_load_weight"(%s6, %g_w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %g_acc1 = "atlas.virtual_mxu_accumulate"(%s7, %g_packed1, %g_weight1, %g_acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %g_a2 = "atlas.virtual_restore"(%s8, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s10, %g_w2 = "atlas.virtual_restore"(%s9, %g_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed2 = "atlas.virtual_pack_fp8"(%g_a2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s11, %g_weight2 = "atlas.virtual_mxu_load_weight"(%s10, %g_w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %g_acc2 = "atlas.virtual_mxu_accumulate"(%s11, %g_packed2, %g_weight2, %g_acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %g_a3 = "atlas.virtual_restore"(%s12, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s14, %g_w3 = "atlas.virtual_restore"(%s13, %g_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed3 = "atlas.virtual_pack_fp8"(%g_a3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s15, %g_weight3 = "atlas.virtual_mxu_load_weight"(%s14, %g_w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %g_acc3 = "atlas.virtual_mxu_accumulate"(%s15, %g_packed3, %g_weight3, %g_acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %g_a4 = "atlas.virtual_restore"(%s16, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s18, %g_w4 = "atlas.virtual_restore"(%s17, %g_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed4 = "atlas.virtual_pack_fp8"(%g_a4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s19, %g_weight4 = "atlas.virtual_mxu_load_weight"(%s18, %g_w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %g_acc4 = "atlas.virtual_mxu_accumulate"(%s19, %g_packed4, %g_weight4, %g_acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %g_a5 = "atlas.virtual_restore"(%s20, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s22, %g_w5 = "atlas.virtual_restore"(%s21, %g_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed5 = "atlas.virtual_pack_fp8"(%g_a5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s23, %g_weight5 = "atlas.virtual_mxu_load_weight"(%s22, %g_w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %g_acc5 = "atlas.virtual_mxu_accumulate"(%s23, %g_packed5, %g_weight5, %g_acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %g_a6 = "atlas.virtual_restore"(%s24, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s26, %g_w6 = "atlas.virtual_restore"(%s25, %g_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed6 = "atlas.virtual_pack_fp8"(%g_a6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s27, %g_weight6 = "atlas.virtual_mxu_load_weight"(%s26, %g_w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %g_acc6 = "atlas.virtual_mxu_accumulate"(%s27, %g_packed6, %g_weight6, %g_acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %g_a7 = "atlas.virtual_restore"(%s28, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s30, %g_w7 = "atlas.virtual_restore"(%s29, %g_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed7 = "atlas.virtual_pack_fp8"(%g_a7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s31, %g_weight7 = "atlas.virtual_mxu_load_weight"(%s30, %g_w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %g_acc7 = "atlas.virtual_mxu_accumulate"(%s31, %g_packed7, %g_weight7, %g_acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %g_a8 = "atlas.virtual_restore"(%s32, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s34, %g_w8 = "atlas.virtual_restore"(%s33, %g_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed8 = "atlas.virtual_pack_fp8"(%g_a8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s35, %g_weight8 = "atlas.virtual_mxu_load_weight"(%s34, %g_w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %g_acc8 = "atlas.virtual_mxu_accumulate"(%s35, %g_packed8, %g_weight8, %g_acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %g_a9 = "atlas.virtual_restore"(%s36, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s38, %g_w9 = "atlas.virtual_restore"(%s37, %g_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed9 = "atlas.virtual_pack_fp8"(%g_a9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s39, %g_weight9 = "atlas.virtual_mxu_load_weight"(%s38, %g_w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %g_acc9 = "atlas.virtual_mxu_accumulate"(%s39, %g_packed9, %g_weight9, %g_acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %g_a10 = "atlas.virtual_restore"(%s40, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s42, %g_w10 = "atlas.virtual_restore"(%s41, %g_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed10 = "atlas.virtual_pack_fp8"(%g_a10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s43, %g_weight10 = "atlas.virtual_mxu_load_weight"(%s42, %g_w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %g_acc10 = "atlas.virtual_mxu_accumulate"(%s43, %g_packed10, %g_weight10, %g_acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %g_a11 = "atlas.virtual_restore"(%s44, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s46, %g_w11 = "atlas.virtual_restore"(%s45, %g_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed11 = "atlas.virtual_pack_fp8"(%g_a11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s47, %g_weight11 = "atlas.virtual_mxu_load_weight"(%s46, %g_w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %g_acc11 = "atlas.virtual_mxu_accumulate"(%s47, %g_packed11, %g_weight11, %g_acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %g_a12 = "atlas.virtual_restore"(%s48, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s50, %g_w12 = "atlas.virtual_restore"(%s49, %g_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed12 = "atlas.virtual_pack_fp8"(%g_a12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s51, %g_weight12 = "atlas.virtual_mxu_load_weight"(%s50, %g_w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %g_acc12 = "atlas.virtual_mxu_accumulate"(%s51, %g_packed12, %g_weight12, %g_acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %g_a13 = "atlas.virtual_restore"(%s52, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s54, %g_w13 = "atlas.virtual_restore"(%s53, %g_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed13 = "atlas.virtual_pack_fp8"(%g_a13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s55, %g_weight13 = "atlas.virtual_mxu_load_weight"(%s54, %g_w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %g_acc13 = "atlas.virtual_mxu_accumulate"(%s55, %g_packed13, %g_weight13, %g_acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %g_a14 = "atlas.virtual_restore"(%s56, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s58, %g_w14 = "atlas.virtual_restore"(%s57, %g_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed14 = "atlas.virtual_pack_fp8"(%g_a14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s59, %g_weight14 = "atlas.virtual_mxu_load_weight"(%s58, %g_w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %g_acc14 = "atlas.virtual_mxu_accumulate"(%s59, %g_packed14, %g_weight14, %g_acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %g_a15 = "atlas.virtual_restore"(%s60, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s62, %g_w15 = "atlas.virtual_restore"(%s61, %g_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed15 = "atlas.virtual_pack_fp8"(%g_a15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s63, %g_weight15 = "atlas.virtual_mxu_load_weight"(%s62, %g_w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %g_acc15 = "atlas.virtual_mxu_accumulate"(%s63, %g_packed15, %g_weight15, %g_acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %g_a16 = "atlas.virtual_restore"(%s64, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s66, %g_w16 = "atlas.virtual_restore"(%s65, %g_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed16 = "atlas.virtual_pack_fp8"(%g_a16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s67, %g_weight16 = "atlas.virtual_mxu_load_weight"(%s66, %g_w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %g_acc16 = "atlas.virtual_mxu_accumulate"(%s67, %g_packed16, %g_weight16, %g_acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %g_a17 = "atlas.virtual_restore"(%s68, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s70, %g_w17 = "atlas.virtual_restore"(%s69, %g_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed17 = "atlas.virtual_pack_fp8"(%g_a17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s71, %g_weight17 = "atlas.virtual_mxu_load_weight"(%s70, %g_w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %g_acc17 = "atlas.virtual_mxu_accumulate"(%s71, %g_packed17, %g_weight17, %g_acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %g_a18 = "atlas.virtual_restore"(%s72, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s74, %g_w18 = "atlas.virtual_restore"(%s73, %g_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed18 = "atlas.virtual_pack_fp8"(%g_a18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s75, %g_weight18 = "atlas.virtual_mxu_load_weight"(%s74, %g_w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %g_acc18 = "atlas.virtual_mxu_accumulate"(%s75, %g_packed18, %g_weight18, %g_acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %g_a19 = "atlas.virtual_restore"(%s76, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s78, %g_w19 = "atlas.virtual_restore"(%s77, %g_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed19 = "atlas.virtual_pack_fp8"(%g_a19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s79, %g_weight19 = "atlas.virtual_mxu_load_weight"(%s78, %g_w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %g_acc19 = "atlas.virtual_mxu_accumulate"(%s79, %g_packed19, %g_weight19, %g_acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %g_a20 = "atlas.virtual_restore"(%s80, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s82, %g_w20 = "atlas.virtual_restore"(%s81, %g_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed20 = "atlas.virtual_pack_fp8"(%g_a20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s83, %g_weight20 = "atlas.virtual_mxu_load_weight"(%s82, %g_w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %g_acc20 = "atlas.virtual_mxu_accumulate"(%s83, %g_packed20, %g_weight20, %g_acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %g_a21 = "atlas.virtual_restore"(%s84, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s86, %g_w21 = "atlas.virtual_restore"(%s85, %g_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed21 = "atlas.virtual_pack_fp8"(%g_a21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s87, %g_weight21 = "atlas.virtual_mxu_load_weight"(%s86, %g_w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %g_acc21 = "atlas.virtual_mxu_accumulate"(%s87, %g_packed21, %g_weight21, %g_acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %g_a22 = "atlas.virtual_restore"(%s88, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s90, %g_w22 = "atlas.virtual_restore"(%s89, %g_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %g_packed22 = "atlas.virtual_pack_fp8"(%g_a22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s91, %g_weight22 = "atlas.virtual_mxu_load_weight"(%s90, %g_w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %g_acc22 = "atlas.virtual_mxu_accumulate"(%s91, %g_packed22, %g_weight22, %g_acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %g_dot = "atlas.virtual_mxu_readout_bf16"(%s92, %g_acc22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %g_result = "atlas.virtual_vpu_binary"(%g_dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s94 = "atlas.virtual_save"(%s93, %gate_out_slot, %g_result) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s95, %u_a0 = "atlas.virtual_restore"(%s94, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s96, %u_w0 = "atlas.virtual_restore"(%s95, %u_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed0 = "atlas.virtual_pack_fp8"(%u_a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s97, %u_weight0 = "atlas.virtual_mxu_load_weight"(%s96, %u_w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s98, %u_acc0 = "atlas.virtual_mxu_reset"(%s97, %u_packed0, %u_weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s99, %u_a1 = "atlas.virtual_restore"(%s98, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s100, %u_w1 = "atlas.virtual_restore"(%s99, %u_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed1 = "atlas.virtual_pack_fp8"(%u_a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s101, %u_weight1 = "atlas.virtual_mxu_load_weight"(%s100, %u_w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s102, %u_acc1 = "atlas.virtual_mxu_accumulate"(%s101, %u_packed1, %u_weight1, %u_acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s103, %u_a2 = "atlas.virtual_restore"(%s102, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s104, %u_w2 = "atlas.virtual_restore"(%s103, %u_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed2 = "atlas.virtual_pack_fp8"(%u_a2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s105, %u_weight2 = "atlas.virtual_mxu_load_weight"(%s104, %u_w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s106, %u_acc2 = "atlas.virtual_mxu_accumulate"(%s105, %u_packed2, %u_weight2, %u_acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s107, %u_a3 = "atlas.virtual_restore"(%s106, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s108, %u_w3 = "atlas.virtual_restore"(%s107, %u_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed3 = "atlas.virtual_pack_fp8"(%u_a3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s109, %u_weight3 = "atlas.virtual_mxu_load_weight"(%s108, %u_w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s110, %u_acc3 = "atlas.virtual_mxu_accumulate"(%s109, %u_packed3, %u_weight3, %u_acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s111, %u_a4 = "atlas.virtual_restore"(%s110, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s112, %u_w4 = "atlas.virtual_restore"(%s111, %u_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed4 = "atlas.virtual_pack_fp8"(%u_a4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s113, %u_weight4 = "atlas.virtual_mxu_load_weight"(%s112, %u_w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s114, %u_acc4 = "atlas.virtual_mxu_accumulate"(%s113, %u_packed4, %u_weight4, %u_acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s115, %u_a5 = "atlas.virtual_restore"(%s114, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s116, %u_w5 = "atlas.virtual_restore"(%s115, %u_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed5 = "atlas.virtual_pack_fp8"(%u_a5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s117, %u_weight5 = "atlas.virtual_mxu_load_weight"(%s116, %u_w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s118, %u_acc5 = "atlas.virtual_mxu_accumulate"(%s117, %u_packed5, %u_weight5, %u_acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s119, %u_a6 = "atlas.virtual_restore"(%s118, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s120, %u_w6 = "atlas.virtual_restore"(%s119, %u_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed6 = "atlas.virtual_pack_fp8"(%u_a6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s121, %u_weight6 = "atlas.virtual_mxu_load_weight"(%s120, %u_w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s122, %u_acc6 = "atlas.virtual_mxu_accumulate"(%s121, %u_packed6, %u_weight6, %u_acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s123, %u_a7 = "atlas.virtual_restore"(%s122, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s124, %u_w7 = "atlas.virtual_restore"(%s123, %u_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed7 = "atlas.virtual_pack_fp8"(%u_a7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s125, %u_weight7 = "atlas.virtual_mxu_load_weight"(%s124, %u_w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %u_acc7 = "atlas.virtual_mxu_accumulate"(%s125, %u_packed7, %u_weight7, %u_acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %u_a8 = "atlas.virtual_restore"(%s126, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s128, %u_w8 = "atlas.virtual_restore"(%s127, %u_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed8 = "atlas.virtual_pack_fp8"(%u_a8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s129, %u_weight8 = "atlas.virtual_mxu_load_weight"(%s128, %u_w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %u_acc8 = "atlas.virtual_mxu_accumulate"(%s129, %u_packed8, %u_weight8, %u_acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %u_a9 = "atlas.virtual_restore"(%s130, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s132, %u_w9 = "atlas.virtual_restore"(%s131, %u_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed9 = "atlas.virtual_pack_fp8"(%u_a9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s133, %u_weight9 = "atlas.virtual_mxu_load_weight"(%s132, %u_w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %u_acc9 = "atlas.virtual_mxu_accumulate"(%s133, %u_packed9, %u_weight9, %u_acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %u_a10 = "atlas.virtual_restore"(%s134, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s136, %u_w10 = "atlas.virtual_restore"(%s135, %u_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed10 = "atlas.virtual_pack_fp8"(%u_a10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s137, %u_weight10 = "atlas.virtual_mxu_load_weight"(%s136, %u_w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s138, %u_acc10 = "atlas.virtual_mxu_accumulate"(%s137, %u_packed10, %u_weight10, %u_acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s139, %u_a11 = "atlas.virtual_restore"(%s138, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s140, %u_w11 = "atlas.virtual_restore"(%s139, %u_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed11 = "atlas.virtual_pack_fp8"(%u_a11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s141, %u_weight11 = "atlas.virtual_mxu_load_weight"(%s140, %u_w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s142, %u_acc11 = "atlas.virtual_mxu_accumulate"(%s141, %u_packed11, %u_weight11, %u_acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s143, %u_a12 = "atlas.virtual_restore"(%s142, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s144, %u_w12 = "atlas.virtual_restore"(%s143, %u_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed12 = "atlas.virtual_pack_fp8"(%u_a12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s145, %u_weight12 = "atlas.virtual_mxu_load_weight"(%s144, %u_w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s146, %u_acc12 = "atlas.virtual_mxu_accumulate"(%s145, %u_packed12, %u_weight12, %u_acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s147, %u_a13 = "atlas.virtual_restore"(%s146, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s148, %u_w13 = "atlas.virtual_restore"(%s147, %u_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed13 = "atlas.virtual_pack_fp8"(%u_a13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s149, %u_weight13 = "atlas.virtual_mxu_load_weight"(%s148, %u_w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s150, %u_acc13 = "atlas.virtual_mxu_accumulate"(%s149, %u_packed13, %u_weight13, %u_acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s151, %u_a14 = "atlas.virtual_restore"(%s150, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s152, %u_w14 = "atlas.virtual_restore"(%s151, %u_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed14 = "atlas.virtual_pack_fp8"(%u_a14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s153, %u_weight14 = "atlas.virtual_mxu_load_weight"(%s152, %u_w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %u_acc14 = "atlas.virtual_mxu_accumulate"(%s153, %u_packed14, %u_weight14, %u_acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %u_a15 = "atlas.virtual_restore"(%s154, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s156, %u_w15 = "atlas.virtual_restore"(%s155, %u_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed15 = "atlas.virtual_pack_fp8"(%u_a15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s157, %u_weight15 = "atlas.virtual_mxu_load_weight"(%s156, %u_w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %u_acc15 = "atlas.virtual_mxu_accumulate"(%s157, %u_packed15, %u_weight15, %u_acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %u_a16 = "atlas.virtual_restore"(%s158, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s160, %u_w16 = "atlas.virtual_restore"(%s159, %u_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed16 = "atlas.virtual_pack_fp8"(%u_a16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s161, %u_weight16 = "atlas.virtual_mxu_load_weight"(%s160, %u_w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s162, %u_acc16 = "atlas.virtual_mxu_accumulate"(%s161, %u_packed16, %u_weight16, %u_acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s163, %u_a17 = "atlas.virtual_restore"(%s162, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s164, %u_w17 = "atlas.virtual_restore"(%s163, %u_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed17 = "atlas.virtual_pack_fp8"(%u_a17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s165, %u_weight17 = "atlas.virtual_mxu_load_weight"(%s164, %u_w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s166, %u_acc17 = "atlas.virtual_mxu_accumulate"(%s165, %u_packed17, %u_weight17, %u_acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %u_a18 = "atlas.virtual_restore"(%s166, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s168, %u_w18 = "atlas.virtual_restore"(%s167, %u_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed18 = "atlas.virtual_pack_fp8"(%u_a18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s169, %u_weight18 = "atlas.virtual_mxu_load_weight"(%s168, %u_w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s170, %u_acc18 = "atlas.virtual_mxu_accumulate"(%s169, %u_packed18, %u_weight18, %u_acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s171, %u_a19 = "atlas.virtual_restore"(%s170, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s172, %u_w19 = "atlas.virtual_restore"(%s171, %u_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed19 = "atlas.virtual_pack_fp8"(%u_a19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s173, %u_weight19 = "atlas.virtual_mxu_load_weight"(%s172, %u_w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s174, %u_acc19 = "atlas.virtual_mxu_accumulate"(%s173, %u_packed19, %u_weight19, %u_acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s175, %u_a20 = "atlas.virtual_restore"(%s174, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s176, %u_w20 = "atlas.virtual_restore"(%s175, %u_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed20 = "atlas.virtual_pack_fp8"(%u_a20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s177, %u_weight20 = "atlas.virtual_mxu_load_weight"(%s176, %u_w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s178, %u_acc20 = "atlas.virtual_mxu_accumulate"(%s177, %u_packed20, %u_weight20, %u_acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s179, %u_a21 = "atlas.virtual_restore"(%s178, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s180, %u_w21 = "atlas.virtual_restore"(%s179, %u_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed21 = "atlas.virtual_pack_fp8"(%u_a21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s181, %u_weight21 = "atlas.virtual_mxu_load_weight"(%s180, %u_w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s182, %u_acc21 = "atlas.virtual_mxu_accumulate"(%s181, %u_packed21, %u_weight21, %u_acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s183, %u_a22 = "atlas.virtual_restore"(%s182, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s184, %u_w22 = "atlas.virtual_restore"(%s183, %u_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %u_packed22 = "atlas.virtual_pack_fp8"(%u_a22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s185, %u_weight22 = "atlas.virtual_mxu_load_weight"(%s184, %u_w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %u_acc22 = "atlas.virtual_mxu_accumulate"(%s185, %u_packed22, %u_weight22, %u_acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %u_dot = "atlas.virtual_mxu_readout_bf16"(%s186, %u_acc22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %u_result = "atlas.virtual_vpu_binary"(%u_dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s188 = "atlas.virtual_save"(%s187, %up_out_slot, %u_result) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %gate_half = "atlas.virtual_vpu_binary"(%g_result, %half) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %tanh = "atlas.virtual_vpu_unary"(%gate_half) {kind = "tanh"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %one_plus = "atlas.virtual_vpu_binary"(%one, %tanh) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %silu = "atlas.virtual_vpu_binary"(%gate_half, %one_plus) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %down_input = "atlas.virtual_vpu_binary"(%silu, %u_result) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %down_packed = "atlas.virtual_pack_fp8"(%down_input) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s189 = "atlas.virtual_save"(%s188, %silu_out_slot, %down_input) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s190, %down_w = "atlas.virtual_restore"(%s189, %d_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s191, %down_weight = "atlas.virtual_mxu_load_weight"(%s190, %down_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s192, %down_acc = "atlas.virtual_mxu_reset"(%s191, %down_packed, %down_weight) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s193, %down_dot = "atlas.virtual_mxu_readout_bf16"(%s192, %down_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %down_scaled = "atlas.virtual_vpu_binary"(%down_dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s194 = "atlas.virtual_save"(%s193, %y_slot, %down_scaled) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s194 : !atlas.virtual_state
  }
}
