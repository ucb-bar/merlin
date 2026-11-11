// Source-derived pretrained gate M32/N32, distinct K panels, no DMA/DRAM.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vli"(%s3) {mode = "all", dst = 8 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.upper"(%s5) {kind = "lui", dst = 7 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 9 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vload"(%s9) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.alu_imm"(%s11) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.vload"(%s12) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vload"(%s15) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.alu_imm"(%s17) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.mxu_push"(%s18) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.delay"(%s19) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.vpu_pack"(%s20) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.mxu_matmul"(%s22) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.vload"(%s24) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.delay"(%s25) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.alu_imm"(%s26) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.vload"(%s27) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.delay"(%s28) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.alu_imm"(%s29) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.vload"(%s30) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.delay"(%s31) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.alu_imm"(%s32) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.mxu_push"(%s33) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vpu_pack"(%s35) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.mxu_matmul"(%s37) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.delay"(%s38) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.vload"(%s39) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.alu_imm"(%s41) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.vload"(%s42) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.delay"(%s43) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_imm"(%s44) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.vload"(%s45) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.alu_imm"(%s47) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.mxu_push"(%s48) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.delay"(%s49) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.vpu_pack"(%s50) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.delay"(%s51) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.mxu_matmul"(%s52) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.delay"(%s53) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.vload"(%s54) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.delay"(%s55) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.alu_imm"(%s56) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.vload"(%s57) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.delay"(%s58) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.alu_imm"(%s59) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.vload"(%s60) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.delay"(%s61) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.alu_imm"(%s62) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.mxu_push"(%s63) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.vpu_pack"(%s65) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.delay"(%s66) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.mxu_matmul"(%s67) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.vload"(%s69) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.alu_imm"(%s71) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.vload"(%s72) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.delay"(%s73) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.alu_imm"(%s74) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.vload"(%s75) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.alu_imm"(%s77) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.mxu_push"(%s78) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.delay"(%s79) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.vpu_pack"(%s80) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.delay"(%s81) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.mxu_matmul"(%s82) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.delay"(%s83) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.vload"(%s84) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.delay"(%s85) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.alu_imm"(%s86) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.vload"(%s87) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.alu_imm"(%s89) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.vload"(%s90) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.delay"(%s91) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.alu_imm"(%s92) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.mxu_push"(%s93) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.delay"(%s94) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.vpu_pack"(%s95) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.mxu_matmul"(%s97) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.delay"(%s98) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.vload"(%s99) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.delay"(%s100) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.alu_imm"(%s101) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.vload"(%s102) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.delay"(%s103) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.alu_imm"(%s104) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.vload"(%s105) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.delay"(%s106) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.alu_imm"(%s107) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.mxu_push"(%s108) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.delay"(%s109) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.vpu_pack"(%s110) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.delay"(%s111) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.mxu_matmul"(%s112) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.delay"(%s113) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.vload"(%s114) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.delay"(%s115) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.alu_imm"(%s116) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.vload"(%s117) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.delay"(%s118) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.alu_imm"(%s119) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.vload"(%s120) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.delay"(%s121) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.alu_imm"(%s122) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.mxu_push"(%s123) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.vpu_pack"(%s125) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.delay"(%s126) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.mxu_matmul"(%s127) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.delay"(%s128) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.vload"(%s129) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.delay"(%s130) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.alu_imm"(%s131) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.vload"(%s132) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.delay"(%s133) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.alu_imm"(%s134) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.vload"(%s135) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.delay"(%s136) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.alu_imm"(%s137) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.mxu_push"(%s138) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.delay"(%s139) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.vpu_pack"(%s140) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.delay"(%s141) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.mxu_matmul"(%s142) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.delay"(%s143) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.vload"(%s144) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.delay"(%s145) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.alu_imm"(%s146) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.vload"(%s147) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.delay"(%s148) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.alu_imm"(%s149) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.vload"(%s150) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.delay"(%s151) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.alu_imm"(%s152) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.mxu_push"(%s153) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.delay"(%s154) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.vpu_pack"(%s155) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.delay"(%s156) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.mxu_matmul"(%s157) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.delay"(%s158) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.vload"(%s159) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.delay"(%s160) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.alu_imm"(%s161) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.vload"(%s162) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.delay"(%s163) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.alu_imm"(%s164) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.vload"(%s165) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.alu_imm"(%s167) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.mxu_push"(%s168) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.delay"(%s169) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.vpu_pack"(%s170) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.delay"(%s171) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.mxu_matmul"(%s172) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.delay"(%s173) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.vload"(%s174) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.delay"(%s175) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.alu_imm"(%s176) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.vload"(%s177) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.delay"(%s178) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.alu_imm"(%s179) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.vload"(%s180) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.delay"(%s181) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.alu_imm"(%s182) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.mxu_push"(%s183) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.delay"(%s184) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.vpu_pack"(%s185) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.delay"(%s186) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.mxu_matmul"(%s187) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.delay"(%s188) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.vload"(%s189) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.delay"(%s190) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.alu_imm"(%s191) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.vload"(%s192) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.delay"(%s193) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.alu_imm"(%s194) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.vload"(%s195) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.delay"(%s196) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.alu_imm"(%s197) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.mxu_push"(%s198) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.delay"(%s199) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.vpu_pack"(%s200) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.delay"(%s201) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.mxu_matmul"(%s202) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.delay"(%s203) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.vload"(%s204) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.delay"(%s205) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.alu_imm"(%s206) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.vload"(%s207) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.delay"(%s208) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.alu_imm"(%s209) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.vload"(%s210) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.delay"(%s211) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.alu_imm"(%s212) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.mxu_push"(%s213) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.delay"(%s214) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.vpu_pack"(%s215) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.delay"(%s216) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.mxu_matmul"(%s217) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.delay"(%s218) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.vload"(%s219) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.delay"(%s220) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.alu_imm"(%s221) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.vload"(%s222) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.delay"(%s223) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.alu_imm"(%s224) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.vload"(%s225) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.alu_imm"(%s227) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.mxu_push"(%s228) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.delay"(%s229) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.vpu_pack"(%s230) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.delay"(%s231) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.mxu_matmul"(%s232) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.delay"(%s233) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.vload"(%s234) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.delay"(%s235) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.alu_imm"(%s236) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.vload"(%s237) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.delay"(%s238) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.alu_imm"(%s239) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.vload"(%s240) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.delay"(%s241) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.alu_imm"(%s242) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.mxu_push"(%s243) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.delay"(%s244) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.vpu_pack"(%s245) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.delay"(%s246) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.mxu_matmul"(%s247) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.delay"(%s248) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.vload"(%s249) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.delay"(%s250) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.alu_imm"(%s251) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.vload"(%s252) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.delay"(%s253) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.alu_imm"(%s254) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.vload"(%s255) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.delay"(%s256) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.alu_imm"(%s257) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.mxu_push"(%s258) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.delay"(%s259) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.vpu_pack"(%s260) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.delay"(%s261) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.mxu_matmul"(%s262) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.delay"(%s263) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.vload"(%s264) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.delay"(%s265) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.alu_imm"(%s266) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.vload"(%s267) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.delay"(%s268) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.alu_imm"(%s269) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.vload"(%s270) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.delay"(%s271) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.alu_imm"(%s272) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.mxu_push"(%s273) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.delay"(%s274) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.vpu_pack"(%s275) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.delay"(%s276) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.mxu_matmul"(%s277) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.delay"(%s278) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.vload"(%s279) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.delay"(%s280) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.alu_imm"(%s281) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.vload"(%s282) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.delay"(%s283) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.alu_imm"(%s284) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.vload"(%s285) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.delay"(%s286) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.alu_imm"(%s287) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.mxu_push"(%s288) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.delay"(%s289) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.vpu_pack"(%s290) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.delay"(%s291) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.mxu_matmul"(%s292) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.delay"(%s293) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.vload"(%s294) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.delay"(%s295) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.alu_imm"(%s296) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.vload"(%s297) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.delay"(%s298) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.alu_imm"(%s299) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.vload"(%s300) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.delay"(%s301) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.alu_imm"(%s302) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.mxu_push"(%s303) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.delay"(%s304) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.vpu_pack"(%s305) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.delay"(%s306) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.mxu_matmul"(%s307) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.delay"(%s308) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.vload"(%s309) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.delay"(%s310) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.alu_imm"(%s311) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.vload"(%s312) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.delay"(%s313) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.alu_imm"(%s314) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.vload"(%s315) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.delay"(%s316) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.alu_imm"(%s317) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.mxu_push"(%s318) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.delay"(%s319) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.vpu_pack"(%s320) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.delay"(%s321) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.mxu_matmul"(%s322) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.delay"(%s323) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.vload"(%s324) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.delay"(%s325) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.alu_imm"(%s326) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.vload"(%s327) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.delay"(%s328) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.alu_imm"(%s329) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.vload"(%s330) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.delay"(%s331) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.alu_imm"(%s332) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.mxu_push"(%s333) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.delay"(%s334) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.vpu_pack"(%s335) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.delay"(%s336) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.mxu_matmul"(%s337) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.delay"(%s338) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.vload"(%s339) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.delay"(%s340) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.alu_imm"(%s341) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.vload"(%s342) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.delay"(%s343) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.alu_imm"(%s344) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.vload"(%s345) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.delay"(%s346) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.alu_imm"(%s347) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.mxu_push"(%s348) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.delay"(%s349) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.vpu_pack"(%s350) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.delay"(%s351) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.mxu_matmul"(%s352) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.delay"(%s353) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.mxu_pop"(%s354) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.delay"(%s355) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.vpu_binary"(%s356) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.delay"(%s357) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.vstore"(%s358) {src = 10 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.delay"(%s359) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.alu_imm"(%s360) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.vstore"(%s361) {src = 11 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.delay"(%s362) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.alu_imm"(%s363) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.csr"(%s364) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.csr"(%s365) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.alu_reg"(%s366) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.alu_reg"(%s367) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.csr"(%s368) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.csr"(%s369) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.trap"(%s370) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
