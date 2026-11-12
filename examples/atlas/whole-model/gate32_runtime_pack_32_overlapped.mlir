// Pretrained gate32 BF16 activation -> VPU FP8 pack -> MXU0 -> VPU scale; no DMA.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vli"(%s3) {mode = "all", dst = 8 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.vload"(%s5) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.delay"(%s6) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.alu_imm"(%s7) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.vload"(%s8) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.alu_imm"(%s10) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.vload"(%s11) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.delay"(%s12) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.mxu_push"(%s13) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vpu_pack"(%s15) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.mxu_matmul"(%s17) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vpu_pack"(%s19) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.mxu_pop"(%s21) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.mxu_matmul"(%s23) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vpu_binary"(%s25) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.vpu_pack"(%s27) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.mxu_pop"(%s28) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.delay"(%s29) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.vpu_binary"(%s31) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.mxu_matmul"(%s32) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.vstore"(%s33) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.alu_imm"(%s35) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.vstore"(%s36) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.delay"(%s37) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.alu_imm"(%s38) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.mxu_pop"(%s39) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.vpu_pack"(%s40) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.vstore"(%s41) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.alu_imm"(%s43) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.vstore"(%s44) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.delay"(%s45) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.alu_imm"(%s46) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.mxu_matmul"(%s48) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.delay"(%s49) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.vpu_binary"(%s50) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.delay"(%s51) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.vpu_pack"(%s52) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.mxu_pop"(%s53) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.delay"(%s55) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.vpu_binary"(%s56) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.mxu_matmul"(%s57) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.vstore"(%s58) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.delay"(%s59) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.alu_imm"(%s60) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.vstore"(%s61) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.delay"(%s62) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.alu_imm"(%s63) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.mxu_pop"(%s64) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.vpu_pack"(%s65) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.vstore"(%s66) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.delay"(%s67) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.alu_imm"(%s68) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.vstore"(%s69) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.alu_imm"(%s71) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.mxu_matmul"(%s73) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.vpu_binary"(%s75) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.vpu_pack"(%s77) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.mxu_pop"(%s78) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.delay"(%s79) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.vpu_binary"(%s81) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.mxu_matmul"(%s82) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.vstore"(%s83) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.delay"(%s84) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.alu_imm"(%s85) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.vstore"(%s86) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.delay"(%s87) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.alu_imm"(%s88) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_pop"(%s89) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.vpu_pack"(%s90) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vstore"(%s91) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.alu_imm"(%s93) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.vstore"(%s94) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.delay"(%s95) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.alu_imm"(%s96) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.delay"(%s97) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.mxu_matmul"(%s98) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.delay"(%s99) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.vpu_binary"(%s100) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.delay"(%s101) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.vpu_pack"(%s102) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.mxu_pop"(%s103) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.delay"(%s104) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.delay"(%s105) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.vpu_binary"(%s106) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.mxu_matmul"(%s107) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.vstore"(%s108) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.delay"(%s109) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.alu_imm"(%s110) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vstore"(%s111) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.alu_imm"(%s113) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.mxu_pop"(%s114) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vpu_pack"(%s115) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.vstore"(%s116) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.delay"(%s117) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.alu_imm"(%s118) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.vstore"(%s119) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.alu_imm"(%s121) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.delay"(%s122) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.mxu_matmul"(%s123) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.vpu_binary"(%s125) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.delay"(%s126) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.vpu_pack"(%s127) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.mxu_pop"(%s128) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.delay"(%s129) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.delay"(%s130) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.vpu_binary"(%s131) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.mxu_matmul"(%s132) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.vstore"(%s133) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.delay"(%s134) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.alu_imm"(%s135) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.vstore"(%s136) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.delay"(%s137) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.alu_imm"(%s138) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.mxu_pop"(%s139) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.vpu_pack"(%s140) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.vstore"(%s141) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.delay"(%s142) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.alu_imm"(%s143) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.vstore"(%s144) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.delay"(%s145) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.alu_imm"(%s146) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.delay"(%s147) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.mxu_matmul"(%s148) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.delay"(%s149) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.vpu_binary"(%s150) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.delay"(%s151) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.vpu_pack"(%s152) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.mxu_pop"(%s153) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.delay"(%s154) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.delay"(%s155) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.vpu_binary"(%s156) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.mxu_matmul"(%s157) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.vstore"(%s158) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.delay"(%s159) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.alu_imm"(%s160) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.vstore"(%s161) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.delay"(%s162) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.alu_imm"(%s163) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.mxu_pop"(%s164) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.vpu_pack"(%s165) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.vstore"(%s166) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.delay"(%s167) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.alu_imm"(%s168) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.vstore"(%s169) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.delay"(%s170) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.alu_imm"(%s171) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.delay"(%s172) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.mxu_matmul"(%s173) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.delay"(%s174) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.vpu_binary"(%s175) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.delay"(%s176) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.vpu_pack"(%s177) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.mxu_pop"(%s178) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.delay"(%s179) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.delay"(%s180) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.vpu_binary"(%s181) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.mxu_matmul"(%s182) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.vstore"(%s183) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.delay"(%s184) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.alu_imm"(%s185) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.vstore"(%s186) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.delay"(%s187) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.alu_imm"(%s188) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.mxu_pop"(%s189) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.vpu_pack"(%s190) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.vstore"(%s191) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.delay"(%s192) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.alu_imm"(%s193) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.vstore"(%s194) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.delay"(%s195) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.alu_imm"(%s196) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.delay"(%s197) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.mxu_matmul"(%s198) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.delay"(%s199) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.vpu_binary"(%s200) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.delay"(%s201) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.vpu_pack"(%s202) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.mxu_pop"(%s203) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.delay"(%s204) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.delay"(%s205) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.vpu_binary"(%s206) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.mxu_matmul"(%s207) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.vstore"(%s208) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.delay"(%s209) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.alu_imm"(%s210) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.vstore"(%s211) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.delay"(%s212) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.alu_imm"(%s213) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.mxu_pop"(%s214) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.vpu_pack"(%s215) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.vstore"(%s216) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.delay"(%s217) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.alu_imm"(%s218) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.vstore"(%s219) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.delay"(%s220) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.alu_imm"(%s221) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.delay"(%s222) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.mxu_matmul"(%s223) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.delay"(%s224) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.vpu_binary"(%s225) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.vpu_pack"(%s227) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.mxu_pop"(%s228) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.delay"(%s229) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.vpu_binary"(%s231) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.mxu_matmul"(%s232) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.vstore"(%s233) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.delay"(%s234) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.alu_imm"(%s235) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.vstore"(%s236) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.delay"(%s237) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.alu_imm"(%s238) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.mxu_pop"(%s239) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.vpu_pack"(%s240) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.vstore"(%s241) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.delay"(%s242) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.alu_imm"(%s243) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.vstore"(%s244) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.delay"(%s245) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.alu_imm"(%s246) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.delay"(%s247) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.mxu_matmul"(%s248) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.delay"(%s249) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.vpu_binary"(%s250) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.delay"(%s251) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.vpu_pack"(%s252) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.mxu_pop"(%s253) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.delay"(%s254) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.delay"(%s255) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.vpu_binary"(%s256) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.mxu_matmul"(%s257) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.vstore"(%s258) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.delay"(%s259) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.alu_imm"(%s260) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.vstore"(%s261) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.delay"(%s262) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.alu_imm"(%s263) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.mxu_pop"(%s264) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.vpu_pack"(%s265) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.vstore"(%s266) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.delay"(%s267) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.alu_imm"(%s268) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.vstore"(%s269) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.delay"(%s270) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.alu_imm"(%s271) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.delay"(%s272) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.mxu_matmul"(%s273) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.delay"(%s274) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.vpu_binary"(%s275) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.delay"(%s276) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.vpu_pack"(%s277) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.mxu_pop"(%s278) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.delay"(%s279) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.delay"(%s280) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.vpu_binary"(%s281) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.mxu_matmul"(%s282) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.vstore"(%s283) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.delay"(%s284) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.alu_imm"(%s285) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.vstore"(%s286) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.delay"(%s287) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.alu_imm"(%s288) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.mxu_pop"(%s289) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.vpu_pack"(%s290) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.vstore"(%s291) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.delay"(%s292) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.alu_imm"(%s293) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.vstore"(%s294) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.delay"(%s295) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.alu_imm"(%s296) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.delay"(%s297) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.mxu_matmul"(%s298) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.delay"(%s299) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.vpu_binary"(%s300) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.delay"(%s301) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.vpu_pack"(%s302) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.mxu_pop"(%s303) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.delay"(%s304) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.delay"(%s305) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.vpu_binary"(%s306) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.mxu_matmul"(%s307) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.vstore"(%s308) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.delay"(%s309) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.alu_imm"(%s310) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.vstore"(%s311) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.delay"(%s312) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.alu_imm"(%s313) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.mxu_pop"(%s314) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.vpu_pack"(%s315) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.vstore"(%s316) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.delay"(%s317) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.alu_imm"(%s318) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.vstore"(%s319) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.delay"(%s320) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.alu_imm"(%s321) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.delay"(%s322) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.mxu_matmul"(%s323) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.delay"(%s324) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.vpu_binary"(%s325) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.delay"(%s326) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.vpu_pack"(%s327) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.mxu_pop"(%s328) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.delay"(%s329) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.delay"(%s330) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.vpu_binary"(%s331) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.mxu_matmul"(%s332) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.vstore"(%s333) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.delay"(%s334) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.alu_imm"(%s335) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.vstore"(%s336) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.delay"(%s337) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.alu_imm"(%s338) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.mxu_pop"(%s339) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.vpu_pack"(%s340) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.vstore"(%s341) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.delay"(%s342) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.alu_imm"(%s343) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.vstore"(%s344) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.delay"(%s345) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.alu_imm"(%s346) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.delay"(%s347) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.mxu_matmul"(%s348) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.delay"(%s349) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.vpu_binary"(%s350) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.delay"(%s351) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.vpu_pack"(%s352) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.mxu_pop"(%s353) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.delay"(%s354) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.delay"(%s355) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.vpu_binary"(%s356) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.mxu_matmul"(%s357) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.vstore"(%s358) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.delay"(%s359) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.alu_imm"(%s360) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.vstore"(%s361) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.delay"(%s362) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.alu_imm"(%s363) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.mxu_pop"(%s364) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.vpu_pack"(%s365) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.vstore"(%s366) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.delay"(%s367) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.alu_imm"(%s368) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.vstore"(%s369) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.delay"(%s370) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s372 = "atlas.alu_imm"(%s371) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s373 = "atlas.delay"(%s372) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s374 = "atlas.mxu_matmul"(%s373) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s375 = "atlas.delay"(%s374) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s376 = "atlas.vpu_binary"(%s375) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s377 = "atlas.delay"(%s376) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s378 = "atlas.vpu_pack"(%s377) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s379 = "atlas.mxu_pop"(%s378) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s380 = "atlas.delay"(%s379) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s381 = "atlas.delay"(%s380) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s382 = "atlas.vpu_binary"(%s381) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s383 = "atlas.mxu_matmul"(%s382) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s384 = "atlas.vstore"(%s383) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s385 = "atlas.delay"(%s384) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s386 = "atlas.alu_imm"(%s385) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s387 = "atlas.vstore"(%s386) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s388 = "atlas.delay"(%s387) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s389 = "atlas.alu_imm"(%s388) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s390 = "atlas.mxu_pop"(%s389) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s391 = "atlas.vpu_pack"(%s390) {direction = "bf16_to_fp8", dst = 4 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s392 = "atlas.vstore"(%s391) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s393 = "atlas.delay"(%s392) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s394 = "atlas.alu_imm"(%s393) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s395 = "atlas.vstore"(%s394) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s396 = "atlas.delay"(%s395) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s397 = "atlas.alu_imm"(%s396) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s398 = "atlas.delay"(%s397) {cycles = 0 : i32} : (!atlas.state) -> !atlas.state
  %s399 = "atlas.mxu_matmul"(%s398) {unit = 0 : i32, src = 4 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s400 = "atlas.delay"(%s399) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s401 = "atlas.vpu_binary"(%s400) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s402 = "atlas.delay"(%s401) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s403 = "atlas.mxu_pop"(%s402) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s404 = "atlas.delay"(%s403) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s405 = "atlas.vpu_binary"(%s404) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s406 = "atlas.vstore"(%s405) {src = 10 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s407 = "atlas.delay"(%s406) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s408 = "atlas.alu_imm"(%s407) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s409 = "atlas.vstore"(%s408) {src = 11 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s410 = "atlas.delay"(%s409) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s411 = "atlas.alu_imm"(%s410) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s412 = "atlas.vstore"(%s411) {src = 14 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s413 = "atlas.delay"(%s412) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s414 = "atlas.alu_imm"(%s413) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s415 = "atlas.vstore"(%s414) {src = 15 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s416 = "atlas.delay"(%s415) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s417 = "atlas.alu_imm"(%s416) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s418 = "atlas.csr"(%s417) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s419 = "atlas.csr"(%s418) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s420 = "atlas.alu_reg"(%s419) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s421 = "atlas.alu_reg"(%s420) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s422 = "atlas.csr"(%s421) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s423 = "atlas.csr"(%s422) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s424 = "atlas.trap"(%s423) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
