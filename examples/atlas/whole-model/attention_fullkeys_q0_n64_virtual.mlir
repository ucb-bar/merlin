// Source-derived SmolVLA head 0: Q rows0:32, K64, all163 masked keys, V cols0:64.
// Padded key lanes 163:192 are excluded by the resident BF16 mask.
module {
  func.func @smolvla_attention_fullkeys_q0_n64() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %q0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %q1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137216 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137472 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 139520 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k2_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k2_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141824 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142080 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k3_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k3_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144128 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k4_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k4_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146432 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146688 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k5_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %k5_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %mask5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %p5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148736 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %p_bf16_5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148992 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %v0_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %v1_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %out0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150016 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %out1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150528 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %q0 = "atlas.virtual_restore"(%s0, %q0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %q_fp8_0 = "atlas.virtual_pack_fp8"(%q0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %q1 = "atlas.virtual_restore"(%s1, %q1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %q_fp8_1 = "atlas.virtual_pack_fp8"(%q1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %qk_scale = "atlas.virtual_vpu_splat"() {bits = 14720 : i32} : () -> !atlas.virtual_bf16
    %softmax_scale = "atlas.virtual_vpu_splat"() {bits = 15929 : i32} : () -> !atlas.virtual_bf16
    %pv_scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s3, %k0_0 = "atlas.virtual_restore"(%s2, %k0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s4, %kw0_0 = "atlas.virtual_mxu_load_weight"(%s3, %k0_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s5, %qk_acc0_0 = "atlas.virtual_mxu_reset"(%s4, %q_fp8_0, %kw0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s6, %k0_1 = "atlas.virtual_restore"(%s5, %k0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %kw0_1 = "atlas.virtual_mxu_load_weight"(%s6, %k0_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %qk_acc0_1 = "atlas.virtual_mxu_accumulate"(%s7, %q_fp8_1, %kw0_1, %qk_acc0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %qk_raw0 = "atlas.virtual_mxu_readout_bf16"(%s8, %qk_acc0_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores0 = "atlas.virtual_vpu_binary"(%qk_raw0, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s10, %mask0 = "atlas.virtual_restore"(%s9, %mask0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked0 = "atlas.virtual_vpu_binary"(%scores0, %mask0) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max0 = "atlas.virtual_vpu_reduce"(%masked0) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s11, %k1_0 = "atlas.virtual_restore"(%s10, %k1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s12, %kw1_0 = "atlas.virtual_mxu_load_weight"(%s11, %k1_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s13, %qk_acc1_0 = "atlas.virtual_mxu_reset"(%s12, %q_fp8_0, %kw1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s14, %k1_1 = "atlas.virtual_restore"(%s13, %k1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %kw1_1 = "atlas.virtual_mxu_load_weight"(%s14, %k1_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %qk_acc1_1 = "atlas.virtual_mxu_accumulate"(%s15, %q_fp8_1, %kw1_1, %qk_acc1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %qk_raw1 = "atlas.virtual_mxu_readout_bf16"(%s16, %qk_acc1_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores1 = "atlas.virtual_vpu_binary"(%qk_raw1, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s18, %mask1 = "atlas.virtual_restore"(%s17, %mask1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked1 = "atlas.virtual_vpu_binary"(%scores1, %mask1) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max1 = "atlas.virtual_vpu_reduce"(%masked1) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_max1 = "atlas.virtual_vpu_binary"(%max0, %max1) {kind = "max"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s19, %k2_0 = "atlas.virtual_restore"(%s18, %k2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s20, %kw2_0 = "atlas.virtual_mxu_load_weight"(%s19, %k2_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s21, %qk_acc2_0 = "atlas.virtual_mxu_reset"(%s20, %q_fp8_0, %kw2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s22, %k2_1 = "atlas.virtual_restore"(%s21, %k2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %kw2_1 = "atlas.virtual_mxu_load_weight"(%s22, %k2_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %qk_acc2_1 = "atlas.virtual_mxu_accumulate"(%s23, %q_fp8_1, %kw2_1, %qk_acc2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %qk_raw2 = "atlas.virtual_mxu_readout_bf16"(%s24, %qk_acc2_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores2 = "atlas.virtual_vpu_binary"(%qk_raw2, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s26, %mask2 = "atlas.virtual_restore"(%s25, %mask2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked2 = "atlas.virtual_vpu_binary"(%scores2, %mask2) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max2 = "atlas.virtual_vpu_reduce"(%masked2) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_max2 = "atlas.virtual_vpu_binary"(%global_max1, %max2) {kind = "max"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s27, %k3_0 = "atlas.virtual_restore"(%s26, %k3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s28, %kw3_0 = "atlas.virtual_mxu_load_weight"(%s27, %k3_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s29, %qk_acc3_0 = "atlas.virtual_mxu_reset"(%s28, %q_fp8_0, %kw3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s30, %k3_1 = "atlas.virtual_restore"(%s29, %k3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %kw3_1 = "atlas.virtual_mxu_load_weight"(%s30, %k3_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %qk_acc3_1 = "atlas.virtual_mxu_accumulate"(%s31, %q_fp8_1, %kw3_1, %qk_acc3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %qk_raw3 = "atlas.virtual_mxu_readout_bf16"(%s32, %qk_acc3_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores3 = "atlas.virtual_vpu_binary"(%qk_raw3, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s34, %mask3 = "atlas.virtual_restore"(%s33, %mask3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked3 = "atlas.virtual_vpu_binary"(%scores3, %mask3) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max3 = "atlas.virtual_vpu_reduce"(%masked3) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_max3 = "atlas.virtual_vpu_binary"(%global_max2, %max3) {kind = "max"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s35, %k4_0 = "atlas.virtual_restore"(%s34, %k4_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s36, %kw4_0 = "atlas.virtual_mxu_load_weight"(%s35, %k4_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s37, %qk_acc4_0 = "atlas.virtual_mxu_reset"(%s36, %q_fp8_0, %kw4_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s38, %k4_1 = "atlas.virtual_restore"(%s37, %k4_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s39, %kw4_1 = "atlas.virtual_mxu_load_weight"(%s38, %k4_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %qk_acc4_1 = "atlas.virtual_mxu_accumulate"(%s39, %q_fp8_1, %kw4_1, %qk_acc4_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %qk_raw4 = "atlas.virtual_mxu_readout_bf16"(%s40, %qk_acc4_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores4 = "atlas.virtual_vpu_binary"(%qk_raw4, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s42, %mask4 = "atlas.virtual_restore"(%s41, %mask4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked4 = "atlas.virtual_vpu_binary"(%scores4, %mask4) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max4 = "atlas.virtual_vpu_reduce"(%masked4) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_max4 = "atlas.virtual_vpu_binary"(%global_max3, %max4) {kind = "max"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s43, %k5_0 = "atlas.virtual_restore"(%s42, %k5_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s44, %kw5_0 = "atlas.virtual_mxu_load_weight"(%s43, %k5_0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s45, %qk_acc5_0 = "atlas.virtual_mxu_reset"(%s44, %q_fp8_0, %kw5_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s46, %k5_1 = "atlas.virtual_restore"(%s45, %k5_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s47, %kw5_1 = "atlas.virtual_mxu_load_weight"(%s46, %k5_1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %qk_acc5_1 = "atlas.virtual_mxu_accumulate"(%s47, %q_fp8_1, %kw5_1, %qk_acc5_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %qk_raw5 = "atlas.virtual_mxu_readout_bf16"(%s48, %qk_acc5_1) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scores5 = "atlas.virtual_vpu_binary"(%qk_raw5, %qk_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s50, %mask5 = "atlas.virtual_restore"(%s49, %mask5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %masked5 = "atlas.virtual_vpu_binary"(%scores5, %mask5) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %max5 = "atlas.virtual_vpu_reduce"(%masked5) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_max5 = "atlas.virtual_vpu_binary"(%global_max4, %max5) {kind = "max"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered0 = "atlas.virtual_vpu_binary"(%masked0, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores0 = "atlas.virtual_vpu_binary"(%centered0, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp0 = "atlas.virtual_vpu_unary"(%log2_scores0) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum0 = "atlas.virtual_vpu_reduce"(%exp0) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered1 = "atlas.virtual_vpu_binary"(%masked1, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores1 = "atlas.virtual_vpu_binary"(%centered1, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp1 = "atlas.virtual_vpu_unary"(%log2_scores1) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum1 = "atlas.virtual_vpu_reduce"(%exp1) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_sum1 = "atlas.virtual_vpu_binary"(%sum0, %sum1) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered2 = "atlas.virtual_vpu_binary"(%masked2, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores2 = "atlas.virtual_vpu_binary"(%centered2, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp2 = "atlas.virtual_vpu_unary"(%log2_scores2) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum2 = "atlas.virtual_vpu_reduce"(%exp2) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_sum2 = "atlas.virtual_vpu_binary"(%global_sum1, %sum2) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered3 = "atlas.virtual_vpu_binary"(%masked3, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores3 = "atlas.virtual_vpu_binary"(%centered3, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp3 = "atlas.virtual_vpu_unary"(%log2_scores3) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum3 = "atlas.virtual_vpu_reduce"(%exp3) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_sum3 = "atlas.virtual_vpu_binary"(%global_sum2, %sum3) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered4 = "atlas.virtual_vpu_binary"(%masked4, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores4 = "atlas.virtual_vpu_binary"(%centered4, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp4 = "atlas.virtual_vpu_unary"(%log2_scores4) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum4 = "atlas.virtual_vpu_reduce"(%exp4) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_sum4 = "atlas.virtual_vpu_binary"(%global_sum3, %sum4) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %centered5 = "atlas.virtual_vpu_binary"(%masked5, %global_max5) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %log2_scores5 = "atlas.virtual_vpu_binary"(%centered5, %softmax_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %exp5 = "atlas.virtual_vpu_unary"(%log2_scores5) {kind = "exp2"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %sum5 = "atlas.virtual_vpu_reduce"(%exp5) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %global_sum5 = "atlas.virtual_vpu_binary"(%global_sum4, %sum5) {kind = "add"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %reciprocal = "atlas.virtual_vpu_unary"(%global_sum5) {kind = "recip"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %p_bf16_0 = "atlas.virtual_vpu_binary"(%exp0, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s51 = "atlas.virtual_save"(%s50, %p_bf16_0_slot, %p_bf16_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_0 = "atlas.virtual_pack_fp8"(%p_bf16_0) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s52 = "atlas.virtual_save"(%s51, %p0_slot, %p_fp8_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %p_bf16_1 = "atlas.virtual_vpu_binary"(%exp1, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s53 = "atlas.virtual_save"(%s52, %p_bf16_1_slot, %p_bf16_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_1 = "atlas.virtual_pack_fp8"(%p_bf16_1) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54 = "atlas.virtual_save"(%s53, %p1_slot, %p_fp8_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %p_bf16_2 = "atlas.virtual_vpu_binary"(%exp2, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s55 = "atlas.virtual_save"(%s54, %p_bf16_2_slot, %p_bf16_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_2 = "atlas.virtual_pack_fp8"(%p_bf16_2) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s56 = "atlas.virtual_save"(%s55, %p2_slot, %p_fp8_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %p_bf16_3 = "atlas.virtual_vpu_binary"(%exp3, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s57 = "atlas.virtual_save"(%s56, %p_bf16_3_slot, %p_bf16_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_3 = "atlas.virtual_pack_fp8"(%p_bf16_3) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58 = "atlas.virtual_save"(%s57, %p3_slot, %p_fp8_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %p_bf16_4 = "atlas.virtual_vpu_binary"(%exp4, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s59 = "atlas.virtual_save"(%s58, %p_bf16_4_slot, %p_bf16_4) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_4 = "atlas.virtual_pack_fp8"(%p_bf16_4) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s60 = "atlas.virtual_save"(%s59, %p4_slot, %p_fp8_4) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %p_bf16_5 = "atlas.virtual_vpu_binary"(%exp5, %reciprocal) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s61 = "atlas.virtual_save"(%s60, %p_bf16_5_slot, %p_bf16_5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %p_fp8_5 = "atlas.virtual_pack_fp8"(%p_bf16_5) {scale_code = 117 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62 = "atlas.virtual_save"(%s61, %p5_slot, %p_fp8_5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s63, %v0_0 = "atlas.virtual_restore"(%s62, %v0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s64, %vw0_0 = "atlas.virtual_mxu_load_weight"(%s63, %v0_0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s65, %pv_acc0_0 = "atlas.virtual_mxu_reset"(%s64, %p_fp8_0, %vw0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s66, %v0_1 = "atlas.virtual_restore"(%s65, %v0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s67, %vw0_1 = "atlas.virtual_mxu_load_weight"(%s66, %v0_1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s68, %pv_acc0_1 = "atlas.virtual_mxu_accumulate"(%s67, %p_fp8_1, %vw0_1, %pv_acc0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s69, %v0_2 = "atlas.virtual_restore"(%s68, %v0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s70, %vw0_2 = "atlas.virtual_mxu_load_weight"(%s69, %v0_2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s71, %pv_acc0_2 = "atlas.virtual_mxu_accumulate"(%s70, %p_fp8_2, %vw0_2, %pv_acc0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s72, %v0_3 = "atlas.virtual_restore"(%s71, %v0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s73, %vw0_3 = "atlas.virtual_mxu_load_weight"(%s72, %v0_3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s74, %pv_acc0_3 = "atlas.virtual_mxu_accumulate"(%s73, %p_fp8_3, %vw0_3, %pv_acc0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s75, %v0_4 = "atlas.virtual_restore"(%s74, %v0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s76, %vw0_4 = "atlas.virtual_mxu_load_weight"(%s75, %v0_4) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s77, %pv_acc0_4 = "atlas.virtual_mxu_accumulate"(%s76, %p_fp8_4, %vw0_4, %pv_acc0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s78, %v0_5 = "atlas.virtual_restore"(%s77, %v0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %vw0_5 = "atlas.virtual_mxu_load_weight"(%s78, %v0_5) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s80, %pv_acc0_5 = "atlas.virtual_mxu_accumulate"(%s79, %p_fp8_5, %vw0_5, %pv_acc0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s81, %pv_raw0 = "atlas.virtual_mxu_readout_bf16"(%s80, %pv_acc0_5) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %out_bf16_0 = "atlas.virtual_vpu_binary"(%pv_raw0, %pv_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s82 = "atlas.virtual_save"(%s81, %out0_slot, %out_bf16_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s83, %v1_0 = "atlas.virtual_restore"(%s82, %v1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s84, %vw1_0 = "atlas.virtual_mxu_load_weight"(%s83, %v1_0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s85, %pv_acc1_0 = "atlas.virtual_mxu_reset"(%s84, %p_fp8_0, %vw1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s86, %v1_1 = "atlas.virtual_restore"(%s85, %v1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %vw1_1 = "atlas.virtual_mxu_load_weight"(%s86, %v1_1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s88, %pv_acc1_1 = "atlas.virtual_mxu_accumulate"(%s87, %p_fp8_1, %vw1_1, %pv_acc1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s89, %v1_2 = "atlas.virtual_restore"(%s88, %v1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s90, %vw1_2 = "atlas.virtual_mxu_load_weight"(%s89, %v1_2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s91, %pv_acc1_2 = "atlas.virtual_mxu_accumulate"(%s90, %p_fp8_2, %vw1_2, %pv_acc1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s92, %v1_3 = "atlas.virtual_restore"(%s91, %v1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s93, %vw1_3 = "atlas.virtual_mxu_load_weight"(%s92, %v1_3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s94, %pv_acc1_3 = "atlas.virtual_mxu_accumulate"(%s93, %p_fp8_3, %vw1_3, %pv_acc1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s95, %v1_4 = "atlas.virtual_restore"(%s94, %v1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s96, %vw1_4 = "atlas.virtual_mxu_load_weight"(%s95, %v1_4) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s97, %pv_acc1_4 = "atlas.virtual_mxu_accumulate"(%s96, %p_fp8_4, %vw1_4, %pv_acc1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s98, %v1_5 = "atlas.virtual_restore"(%s97, %v1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s99, %vw1_5 = "atlas.virtual_mxu_load_weight"(%s98, %v1_5) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s100, %pv_acc1_5 = "atlas.virtual_mxu_accumulate"(%s99, %p_fp8_5, %vw1_5, %pv_acc1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s101, %pv_raw1 = "atlas.virtual_mxu_readout_bf16"(%s100, %pv_acc1_5) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %out_bf16_1 = "atlas.virtual_vpu_binary"(%pv_raw1, %pv_scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s102 = "atlas.virtual_save"(%s101, %out1_slot, %out_bf16_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s102 : !atlas.virtual_state
  }
}
