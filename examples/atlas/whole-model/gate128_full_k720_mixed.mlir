// Source-derived gate M32/N128, MXU0+MXU1, one runtime pack/K32, no DMA.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 24 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 25 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vli"(%s3) {mode = "all", dst = 20 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.upper"(%s5) {kind = "lui", dst = 7 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 8 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.upper"(%s9) {kind = "lui", dst = 9 : i32, immediate = 6 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.upper"(%s10) {kind = "lui", dst = 10 : i32, immediate = 7 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.alu_imm"(%s11) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.upper"(%s12) {kind = "lui", dst = 11 : i32, immediate = 9 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.alu_imm"(%s13) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.vload"(%s14) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.delay"(%s15) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.alu_imm"(%s16) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.vload"(%s17) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.alu_imm"(%s19) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.vpu_pack"(%s20) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.vload"(%s21) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.alu_imm"(%s23) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.mxu_push"(%s24) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vload"(%s25) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.alu_imm"(%s27) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.mxu_push"(%s28) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.mxu_matmul"(%s29) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.vload"(%s30) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.delay"(%s31) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.alu_imm"(%s32) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.mxu_push"(%s33) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.mxu_matmul"(%s34) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vload"(%s35) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_imm"(%s37) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.mxu_push"(%s38) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.mxu_matmul"(%s39) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.mxu_matmul"(%s41) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.vload"(%s42) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.delay"(%s43) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_imm"(%s44) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.vload"(%s45) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.alu_imm"(%s47) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.vpu_pack"(%s48) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.vload"(%s49) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.delay"(%s50) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_imm"(%s51) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.mxu_push"(%s52) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.vload"(%s53) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.alu_imm"(%s55) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.mxu_push"(%s56) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.mxu_matmul"(%s57) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.vload"(%s58) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.delay"(%s59) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.alu_imm"(%s60) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.mxu_push"(%s61) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.mxu_matmul"(%s62) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.vload"(%s63) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.alu_imm"(%s65) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.mxu_push"(%s66) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.mxu_matmul"(%s67) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.mxu_matmul"(%s69) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.vload"(%s70) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.delay"(%s71) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.alu_imm"(%s72) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.vload"(%s73) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.alu_imm"(%s75) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.vpu_pack"(%s76) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.vload"(%s77) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.alu_imm"(%s79) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.mxu_push"(%s80) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.vload"(%s81) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.delay"(%s82) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.alu_imm"(%s83) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.mxu_push"(%s84) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.mxu_matmul"(%s85) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.vload"(%s86) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.delay"(%s87) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.alu_imm"(%s88) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_push"(%s89) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.mxu_matmul"(%s90) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vload"(%s91) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.alu_imm"(%s93) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.mxu_push"(%s94) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.mxu_matmul"(%s95) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.mxu_matmul"(%s97) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.vload"(%s98) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.delay"(%s99) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.alu_imm"(%s100) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.vload"(%s101) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.alu_imm"(%s103) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.vpu_pack"(%s104) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.vload"(%s105) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.delay"(%s106) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.alu_imm"(%s107) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.mxu_push"(%s108) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.vload"(%s109) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.delay"(%s110) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.alu_imm"(%s111) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.mxu_push"(%s112) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.mxu_matmul"(%s113) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.vload"(%s114) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.delay"(%s115) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.alu_imm"(%s116) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.mxu_push"(%s117) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.mxu_matmul"(%s118) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.vload"(%s119) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.alu_imm"(%s121) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.mxu_push"(%s122) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.mxu_matmul"(%s123) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.mxu_matmul"(%s125) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.vload"(%s126) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.delay"(%s127) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.alu_imm"(%s128) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.vload"(%s129) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.delay"(%s130) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.alu_imm"(%s131) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.vpu_pack"(%s132) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.vload"(%s133) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.delay"(%s134) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.alu_imm"(%s135) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.mxu_push"(%s136) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.vload"(%s137) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.delay"(%s138) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.alu_imm"(%s139) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.mxu_push"(%s140) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.mxu_matmul"(%s141) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.vload"(%s142) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.delay"(%s143) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.alu_imm"(%s144) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.mxu_push"(%s145) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.mxu_matmul"(%s146) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.vload"(%s147) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.delay"(%s148) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.alu_imm"(%s149) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.mxu_push"(%s150) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.mxu_matmul"(%s151) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.delay"(%s152) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.mxu_matmul"(%s153) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.vload"(%s154) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.delay"(%s155) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.alu_imm"(%s156) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.vload"(%s157) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.delay"(%s158) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.alu_imm"(%s159) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.vpu_pack"(%s160) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.vload"(%s161) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.delay"(%s162) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.alu_imm"(%s163) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.mxu_push"(%s164) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.vload"(%s165) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.alu_imm"(%s167) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.mxu_push"(%s168) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.mxu_matmul"(%s169) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.vload"(%s170) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.delay"(%s171) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.alu_imm"(%s172) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.mxu_push"(%s173) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.mxu_matmul"(%s174) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.vload"(%s175) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.delay"(%s176) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.alu_imm"(%s177) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.mxu_push"(%s178) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.mxu_matmul"(%s179) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.delay"(%s180) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.mxu_matmul"(%s181) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.vload"(%s182) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.delay"(%s183) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.alu_imm"(%s184) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.vload"(%s185) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.delay"(%s186) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.alu_imm"(%s187) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.vpu_pack"(%s188) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.vload"(%s189) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.delay"(%s190) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.alu_imm"(%s191) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.mxu_push"(%s192) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.vload"(%s193) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.delay"(%s194) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.alu_imm"(%s195) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.mxu_push"(%s196) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.mxu_matmul"(%s197) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.vload"(%s198) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.delay"(%s199) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.alu_imm"(%s200) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.mxu_push"(%s201) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.mxu_matmul"(%s202) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.vload"(%s203) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.delay"(%s204) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.alu_imm"(%s205) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.mxu_push"(%s206) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.mxu_matmul"(%s207) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.delay"(%s208) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.mxu_matmul"(%s209) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.vload"(%s210) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.delay"(%s211) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.alu_imm"(%s212) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.vload"(%s213) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.delay"(%s214) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.alu_imm"(%s215) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.vpu_pack"(%s216) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.vload"(%s217) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.delay"(%s218) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.alu_imm"(%s219) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.mxu_push"(%s220) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.vload"(%s221) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.delay"(%s222) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.alu_imm"(%s223) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.mxu_push"(%s224) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.mxu_matmul"(%s225) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.vload"(%s226) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.delay"(%s227) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.alu_imm"(%s228) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.mxu_push"(%s229) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.mxu_matmul"(%s230) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.vload"(%s231) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.delay"(%s232) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.alu_imm"(%s233) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.mxu_push"(%s234) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.mxu_matmul"(%s235) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.delay"(%s236) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.mxu_matmul"(%s237) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.vload"(%s238) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.delay"(%s239) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.alu_imm"(%s240) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.vload"(%s241) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.delay"(%s242) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.alu_imm"(%s243) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.vpu_pack"(%s244) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.vload"(%s245) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.delay"(%s246) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.alu_imm"(%s247) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.mxu_push"(%s248) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.vload"(%s249) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.delay"(%s250) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.alu_imm"(%s251) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.mxu_push"(%s252) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.mxu_matmul"(%s253) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.vload"(%s254) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.delay"(%s255) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.alu_imm"(%s256) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.mxu_push"(%s257) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.mxu_matmul"(%s258) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.vload"(%s259) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.delay"(%s260) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.alu_imm"(%s261) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.mxu_push"(%s262) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.mxu_matmul"(%s263) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.delay"(%s264) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.mxu_matmul"(%s265) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.vload"(%s266) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.delay"(%s267) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.alu_imm"(%s268) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.vload"(%s269) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.delay"(%s270) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.alu_imm"(%s271) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.vpu_pack"(%s272) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.vload"(%s273) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.delay"(%s274) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.alu_imm"(%s275) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.mxu_push"(%s276) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.vload"(%s277) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.delay"(%s278) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.alu_imm"(%s279) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.mxu_push"(%s280) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.mxu_matmul"(%s281) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.vload"(%s282) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.delay"(%s283) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.alu_imm"(%s284) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.mxu_push"(%s285) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.mxu_matmul"(%s286) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.vload"(%s287) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.delay"(%s288) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.alu_imm"(%s289) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.mxu_push"(%s290) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.mxu_matmul"(%s291) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.delay"(%s292) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.mxu_matmul"(%s293) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.vload"(%s294) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.delay"(%s295) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.alu_imm"(%s296) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.vload"(%s297) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.delay"(%s298) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.alu_imm"(%s299) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.vpu_pack"(%s300) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.vload"(%s301) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.delay"(%s302) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.alu_imm"(%s303) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.mxu_push"(%s304) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.vload"(%s305) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.delay"(%s306) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.alu_imm"(%s307) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.mxu_push"(%s308) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.mxu_matmul"(%s309) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.vload"(%s310) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.delay"(%s311) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.alu_imm"(%s312) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.mxu_push"(%s313) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.mxu_matmul"(%s314) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.vload"(%s315) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.delay"(%s316) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.alu_imm"(%s317) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.mxu_push"(%s318) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.mxu_matmul"(%s319) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.delay"(%s320) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.mxu_matmul"(%s321) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.vload"(%s322) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.delay"(%s323) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.alu_imm"(%s324) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.vload"(%s325) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.delay"(%s326) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.alu_imm"(%s327) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.vpu_pack"(%s328) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.vload"(%s329) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.delay"(%s330) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.alu_imm"(%s331) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.mxu_push"(%s332) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.vload"(%s333) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.delay"(%s334) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.alu_imm"(%s335) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.mxu_push"(%s336) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.mxu_matmul"(%s337) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.vload"(%s338) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.delay"(%s339) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.alu_imm"(%s340) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.mxu_push"(%s341) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.mxu_matmul"(%s342) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.vload"(%s343) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.delay"(%s344) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.alu_imm"(%s345) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.mxu_push"(%s346) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.mxu_matmul"(%s347) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.delay"(%s348) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.mxu_matmul"(%s349) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.vload"(%s350) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.delay"(%s351) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.alu_imm"(%s352) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.vload"(%s353) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.delay"(%s354) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.alu_imm"(%s355) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.vpu_pack"(%s356) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.vload"(%s357) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.delay"(%s358) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.alu_imm"(%s359) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.mxu_push"(%s360) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.vload"(%s361) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.delay"(%s362) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.alu_imm"(%s363) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.mxu_push"(%s364) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.mxu_matmul"(%s365) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.vload"(%s366) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.delay"(%s367) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.alu_imm"(%s368) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.mxu_push"(%s369) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.mxu_matmul"(%s370) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s372 = "atlas.vload"(%s371) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s373 = "atlas.delay"(%s372) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s374 = "atlas.alu_imm"(%s373) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s375 = "atlas.mxu_push"(%s374) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s376 = "atlas.mxu_matmul"(%s375) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s377 = "atlas.delay"(%s376) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s378 = "atlas.mxu_matmul"(%s377) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s379 = "atlas.vload"(%s378) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s380 = "atlas.delay"(%s379) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s381 = "atlas.alu_imm"(%s380) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s382 = "atlas.vload"(%s381) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s383 = "atlas.delay"(%s382) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s384 = "atlas.alu_imm"(%s383) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s385 = "atlas.vpu_pack"(%s384) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s386 = "atlas.vload"(%s385) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s387 = "atlas.delay"(%s386) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s388 = "atlas.alu_imm"(%s387) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s389 = "atlas.mxu_push"(%s388) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s390 = "atlas.vload"(%s389) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s391 = "atlas.delay"(%s390) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s392 = "atlas.alu_imm"(%s391) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s393 = "atlas.mxu_push"(%s392) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s394 = "atlas.mxu_matmul"(%s393) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s395 = "atlas.vload"(%s394) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s396 = "atlas.delay"(%s395) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s397 = "atlas.alu_imm"(%s396) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s398 = "atlas.mxu_push"(%s397) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s399 = "atlas.mxu_matmul"(%s398) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s400 = "atlas.vload"(%s399) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s401 = "atlas.delay"(%s400) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s402 = "atlas.alu_imm"(%s401) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s403 = "atlas.mxu_push"(%s402) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s404 = "atlas.mxu_matmul"(%s403) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s405 = "atlas.delay"(%s404) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s406 = "atlas.mxu_matmul"(%s405) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s407 = "atlas.vload"(%s406) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s408 = "atlas.delay"(%s407) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s409 = "atlas.alu_imm"(%s408) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s410 = "atlas.vload"(%s409) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s411 = "atlas.delay"(%s410) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s412 = "atlas.alu_imm"(%s411) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s413 = "atlas.vpu_pack"(%s412) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s414 = "atlas.vload"(%s413) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s415 = "atlas.delay"(%s414) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s416 = "atlas.alu_imm"(%s415) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s417 = "atlas.mxu_push"(%s416) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s418 = "atlas.vload"(%s417) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s419 = "atlas.delay"(%s418) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s420 = "atlas.alu_imm"(%s419) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s421 = "atlas.mxu_push"(%s420) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s422 = "atlas.mxu_matmul"(%s421) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s423 = "atlas.vload"(%s422) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s424 = "atlas.delay"(%s423) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s425 = "atlas.alu_imm"(%s424) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s426 = "atlas.mxu_push"(%s425) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s427 = "atlas.mxu_matmul"(%s426) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s428 = "atlas.vload"(%s427) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s429 = "atlas.delay"(%s428) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s430 = "atlas.alu_imm"(%s429) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s431 = "atlas.mxu_push"(%s430) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s432 = "atlas.mxu_matmul"(%s431) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s433 = "atlas.delay"(%s432) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s434 = "atlas.mxu_matmul"(%s433) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s435 = "atlas.vload"(%s434) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s436 = "atlas.delay"(%s435) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s437 = "atlas.alu_imm"(%s436) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s438 = "atlas.vload"(%s437) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s439 = "atlas.delay"(%s438) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s440 = "atlas.alu_imm"(%s439) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s441 = "atlas.vpu_pack"(%s440) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s442 = "atlas.vload"(%s441) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s443 = "atlas.delay"(%s442) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s444 = "atlas.alu_imm"(%s443) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s445 = "atlas.mxu_push"(%s444) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s446 = "atlas.vload"(%s445) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s447 = "atlas.delay"(%s446) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s448 = "atlas.alu_imm"(%s447) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s449 = "atlas.mxu_push"(%s448) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s450 = "atlas.mxu_matmul"(%s449) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s451 = "atlas.vload"(%s450) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s452 = "atlas.delay"(%s451) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s453 = "atlas.alu_imm"(%s452) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s454 = "atlas.mxu_push"(%s453) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s455 = "atlas.mxu_matmul"(%s454) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s456 = "atlas.vload"(%s455) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s457 = "atlas.delay"(%s456) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s458 = "atlas.alu_imm"(%s457) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s459 = "atlas.mxu_push"(%s458) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s460 = "atlas.mxu_matmul"(%s459) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s461 = "atlas.delay"(%s460) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s462 = "atlas.mxu_matmul"(%s461) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s463 = "atlas.vload"(%s462) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s464 = "atlas.delay"(%s463) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s465 = "atlas.alu_imm"(%s464) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s466 = "atlas.vload"(%s465) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s467 = "atlas.delay"(%s466) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s468 = "atlas.alu_imm"(%s467) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s469 = "atlas.vpu_pack"(%s468) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s470 = "atlas.vload"(%s469) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s471 = "atlas.delay"(%s470) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s472 = "atlas.alu_imm"(%s471) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s473 = "atlas.mxu_push"(%s472) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s474 = "atlas.vload"(%s473) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s475 = "atlas.delay"(%s474) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s476 = "atlas.alu_imm"(%s475) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s477 = "atlas.mxu_push"(%s476) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s478 = "atlas.mxu_matmul"(%s477) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s479 = "atlas.vload"(%s478) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s480 = "atlas.delay"(%s479) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s481 = "atlas.alu_imm"(%s480) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s482 = "atlas.mxu_push"(%s481) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s483 = "atlas.mxu_matmul"(%s482) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s484 = "atlas.vload"(%s483) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s485 = "atlas.delay"(%s484) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s486 = "atlas.alu_imm"(%s485) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s487 = "atlas.mxu_push"(%s486) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s488 = "atlas.mxu_matmul"(%s487) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s489 = "atlas.delay"(%s488) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s490 = "atlas.mxu_matmul"(%s489) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s491 = "atlas.vload"(%s490) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s492 = "atlas.delay"(%s491) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s493 = "atlas.alu_imm"(%s492) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s494 = "atlas.vload"(%s493) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s495 = "atlas.delay"(%s494) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s496 = "atlas.alu_imm"(%s495) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s497 = "atlas.vpu_pack"(%s496) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s498 = "atlas.vload"(%s497) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s499 = "atlas.delay"(%s498) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s500 = "atlas.alu_imm"(%s499) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s501 = "atlas.mxu_push"(%s500) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s502 = "atlas.vload"(%s501) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s503 = "atlas.delay"(%s502) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s504 = "atlas.alu_imm"(%s503) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s505 = "atlas.mxu_push"(%s504) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s506 = "atlas.mxu_matmul"(%s505) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s507 = "atlas.vload"(%s506) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s508 = "atlas.delay"(%s507) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s509 = "atlas.alu_imm"(%s508) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s510 = "atlas.mxu_push"(%s509) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s511 = "atlas.mxu_matmul"(%s510) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s512 = "atlas.vload"(%s511) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s513 = "atlas.delay"(%s512) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s514 = "atlas.alu_imm"(%s513) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s515 = "atlas.mxu_push"(%s514) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s516 = "atlas.mxu_matmul"(%s515) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s517 = "atlas.delay"(%s516) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s518 = "atlas.mxu_matmul"(%s517) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s519 = "atlas.vload"(%s518) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s520 = "atlas.delay"(%s519) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s521 = "atlas.alu_imm"(%s520) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s522 = "atlas.vload"(%s521) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s523 = "atlas.delay"(%s522) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s524 = "atlas.alu_imm"(%s523) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s525 = "atlas.vpu_pack"(%s524) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s526 = "atlas.vload"(%s525) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s527 = "atlas.delay"(%s526) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s528 = "atlas.alu_imm"(%s527) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s529 = "atlas.mxu_push"(%s528) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s530 = "atlas.vload"(%s529) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s531 = "atlas.delay"(%s530) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s532 = "atlas.alu_imm"(%s531) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s533 = "atlas.mxu_push"(%s532) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s534 = "atlas.mxu_matmul"(%s533) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s535 = "atlas.vload"(%s534) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s536 = "atlas.delay"(%s535) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s537 = "atlas.alu_imm"(%s536) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s538 = "atlas.mxu_push"(%s537) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s539 = "atlas.mxu_matmul"(%s538) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s540 = "atlas.vload"(%s539) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s541 = "atlas.delay"(%s540) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s542 = "atlas.alu_imm"(%s541) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s543 = "atlas.mxu_push"(%s542) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s544 = "atlas.mxu_matmul"(%s543) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s545 = "atlas.delay"(%s544) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s546 = "atlas.mxu_matmul"(%s545) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s547 = "atlas.vload"(%s546) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s548 = "atlas.delay"(%s547) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s549 = "atlas.alu_imm"(%s548) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s550 = "atlas.vload"(%s549) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s551 = "atlas.delay"(%s550) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s552 = "atlas.alu_imm"(%s551) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s553 = "atlas.vpu_pack"(%s552) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s554 = "atlas.vload"(%s553) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s555 = "atlas.delay"(%s554) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s556 = "atlas.alu_imm"(%s555) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s557 = "atlas.mxu_push"(%s556) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s558 = "atlas.vload"(%s557) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s559 = "atlas.delay"(%s558) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s560 = "atlas.alu_imm"(%s559) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s561 = "atlas.mxu_push"(%s560) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s562 = "atlas.mxu_matmul"(%s561) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s563 = "atlas.vload"(%s562) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s564 = "atlas.delay"(%s563) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s565 = "atlas.alu_imm"(%s564) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s566 = "atlas.mxu_push"(%s565) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s567 = "atlas.mxu_matmul"(%s566) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s568 = "atlas.vload"(%s567) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s569 = "atlas.delay"(%s568) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s570 = "atlas.alu_imm"(%s569) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s571 = "atlas.mxu_push"(%s570) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s572 = "atlas.mxu_matmul"(%s571) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s573 = "atlas.delay"(%s572) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s574 = "atlas.mxu_matmul"(%s573) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s575 = "atlas.vload"(%s574) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s576 = "atlas.delay"(%s575) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s577 = "atlas.alu_imm"(%s576) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s578 = "atlas.vload"(%s577) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s579 = "atlas.delay"(%s578) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s580 = "atlas.alu_imm"(%s579) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s581 = "atlas.vpu_pack"(%s580) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s582 = "atlas.vload"(%s581) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s583 = "atlas.delay"(%s582) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s584 = "atlas.alu_imm"(%s583) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s585 = "atlas.mxu_push"(%s584) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s586 = "atlas.vload"(%s585) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s587 = "atlas.delay"(%s586) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s588 = "atlas.alu_imm"(%s587) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s589 = "atlas.mxu_push"(%s588) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s590 = "atlas.mxu_matmul"(%s589) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s591 = "atlas.vload"(%s590) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s592 = "atlas.delay"(%s591) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s593 = "atlas.alu_imm"(%s592) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s594 = "atlas.mxu_push"(%s593) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s595 = "atlas.mxu_matmul"(%s594) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s596 = "atlas.vload"(%s595) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s597 = "atlas.delay"(%s596) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s598 = "atlas.alu_imm"(%s597) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s599 = "atlas.mxu_push"(%s598) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s600 = "atlas.mxu_matmul"(%s599) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s601 = "atlas.delay"(%s600) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s602 = "atlas.mxu_matmul"(%s601) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s603 = "atlas.vload"(%s602) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s604 = "atlas.delay"(%s603) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s605 = "atlas.alu_imm"(%s604) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s606 = "atlas.vload"(%s605) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s607 = "atlas.delay"(%s606) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s608 = "atlas.alu_imm"(%s607) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s609 = "atlas.vpu_pack"(%s608) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s610 = "atlas.vload"(%s609) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s611 = "atlas.delay"(%s610) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s612 = "atlas.alu_imm"(%s611) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s613 = "atlas.mxu_push"(%s612) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s614 = "atlas.vload"(%s613) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s615 = "atlas.delay"(%s614) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s616 = "atlas.alu_imm"(%s615) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s617 = "atlas.mxu_push"(%s616) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s618 = "atlas.mxu_matmul"(%s617) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s619 = "atlas.vload"(%s618) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s620 = "atlas.delay"(%s619) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s621 = "atlas.alu_imm"(%s620) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s622 = "atlas.mxu_push"(%s621) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s623 = "atlas.mxu_matmul"(%s622) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s624 = "atlas.vload"(%s623) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s625 = "atlas.delay"(%s624) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s626 = "atlas.alu_imm"(%s625) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s627 = "atlas.mxu_push"(%s626) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s628 = "atlas.mxu_matmul"(%s627) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s629 = "atlas.delay"(%s628) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s630 = "atlas.mxu_matmul"(%s629) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s631 = "atlas.vload"(%s630) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s632 = "atlas.delay"(%s631) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s633 = "atlas.alu_imm"(%s632) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s634 = "atlas.vload"(%s633) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s635 = "atlas.delay"(%s634) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s636 = "atlas.alu_imm"(%s635) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s637 = "atlas.vpu_pack"(%s636) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s638 = "atlas.vload"(%s637) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s639 = "atlas.delay"(%s638) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s640 = "atlas.alu_imm"(%s639) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s641 = "atlas.mxu_push"(%s640) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s642 = "atlas.vload"(%s641) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s643 = "atlas.delay"(%s642) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s644 = "atlas.alu_imm"(%s643) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s645 = "atlas.mxu_push"(%s644) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s646 = "atlas.mxu_matmul"(%s645) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s647 = "atlas.vload"(%s646) {dst = 16 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s648 = "atlas.delay"(%s647) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s649 = "atlas.alu_imm"(%s648) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s650 = "atlas.mxu_push"(%s649) {kind = "weight_fp8", unit = 1 : i32, src = 16 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s651 = "atlas.mxu_matmul"(%s650) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s652 = "atlas.vload"(%s651) {dst = 17 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s653 = "atlas.delay"(%s652) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s654 = "atlas.alu_imm"(%s653) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s655 = "atlas.mxu_push"(%s654) {kind = "weight_fp8", unit = 1 : i32, src = 17 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s656 = "atlas.mxu_matmul"(%s655) {unit = 1 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s657 = "atlas.delay"(%s656) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s658 = "atlas.mxu_matmul"(%s657) {unit = 1 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s659 = "atlas.delay"(%s658) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s660 = "atlas.mxu_pop"(%s659) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s661 = "atlas.delay"(%s660) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s662 = "atlas.mxu_pop"(%s661) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 1 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s663 = "atlas.delay"(%s662) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s664 = "atlas.mxu_pop"(%s663) {format = "bf16", unit = 1 : i32, dst = 26 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s665 = "atlas.delay"(%s664) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s666 = "atlas.mxu_pop"(%s665) {format = "bf16", unit = 1 : i32, dst = 28 : i32, slot = 1 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s667 = "atlas.delay"(%s666) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s668 = "atlas.vpu_binary"(%s667) {kind = "mul", dst = 12 : i32, lhs = 6 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s669 = "atlas.delay"(%s668) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s670 = "atlas.vpu_binary"(%s669) {kind = "mul", dst = 14 : i32, lhs = 8 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s671 = "atlas.delay"(%s670) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s672 = "atlas.vpu_binary"(%s671) {kind = "mul", dst = 30 : i32, lhs = 26 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s673 = "atlas.delay"(%s672) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s674 = "atlas.vpu_binary"(%s673) {kind = "mul", dst = 32 : i32, lhs = 28 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s675 = "atlas.delay"(%s674) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s676 = "atlas.vstore"(%s675) {src = 12 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s677 = "atlas.delay"(%s676) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s678 = "atlas.alu_imm"(%s677) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s679 = "atlas.vstore"(%s678) {src = 13 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s680 = "atlas.delay"(%s679) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s681 = "atlas.alu_imm"(%s680) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s682 = "atlas.vstore"(%s681) {src = 14 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s683 = "atlas.delay"(%s682) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s684 = "atlas.alu_imm"(%s683) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s685 = "atlas.vstore"(%s684) {src = 15 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s686 = "atlas.delay"(%s685) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s687 = "atlas.alu_imm"(%s686) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s688 = "atlas.vstore"(%s687) {src = 30 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s689 = "atlas.delay"(%s688) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s690 = "atlas.alu_imm"(%s689) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s691 = "atlas.vstore"(%s690) {src = 31 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s692 = "atlas.delay"(%s691) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s693 = "atlas.alu_imm"(%s692) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s694 = "atlas.vstore"(%s693) {src = 32 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s695 = "atlas.delay"(%s694) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s696 = "atlas.alu_imm"(%s695) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s697 = "atlas.vstore"(%s696) {src = 33 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s698 = "atlas.delay"(%s697) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s699 = "atlas.alu_imm"(%s698) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s700 = "atlas.csr"(%s699) {kind = "rrs", dst = 26 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s701 = "atlas.csr"(%s700) {kind = "rrs", dst = 27 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s702 = "atlas.alu_reg"(%s701) {kind = "sub", dst = 28 : i32, lhs = 27 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s703 = "atlas.alu_reg"(%s702) {kind = "sub", dst = 29 : i32, lhs = 26 : i32, rhs = 25 : i32} : (!atlas.state) -> !atlas.state
  %s704 = "atlas.csr"(%s703) {kind = "rrw", dst = 0 : i32, source = 28 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s705 = "atlas.csr"(%s704) {kind = "rrw", dst = 0 : i32, source = 29 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s706 = "atlas.trap"(%s705) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
