// Source-derived pretrained gate M32/N64, distinct K panels, no DMA/DRAM.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vli"(%s3) {mode = "all", dst = 10 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.upper"(%s5) {kind = "lui", dst = 7 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 8 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.upper"(%s9) {kind = "lui", dst = 9 : i32, immediate = 6 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.vload"(%s10) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.vload"(%s13) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.delay"(%s14) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.alu_imm"(%s15) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.vpu_pack"(%s16) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.vload"(%s17) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.alu_imm"(%s19) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.mxu_push"(%s20) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.vload"(%s21) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.alu_imm"(%s23) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.mxu_push"(%s24) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.mxu_matmul"(%s25) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.mxu_matmul"(%s27) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.vload"(%s28) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.delay"(%s29) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.alu_imm"(%s30) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.vload"(%s31) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.delay"(%s32) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.alu_imm"(%s33) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.vpu_pack"(%s34) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vload"(%s35) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_imm"(%s37) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.mxu_push"(%s38) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.vload"(%s39) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.alu_imm"(%s41) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.mxu_push"(%s42) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.mxu_matmul"(%s43) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.delay"(%s44) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.mxu_matmul"(%s45) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.vload"(%s46) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.alu_imm"(%s48) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.vload"(%s49) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.delay"(%s50) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_imm"(%s51) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.vpu_pack"(%s52) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.vload"(%s53) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.alu_imm"(%s55) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.mxu_push"(%s56) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.vload"(%s57) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.delay"(%s58) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.alu_imm"(%s59) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.mxu_push"(%s60) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.mxu_matmul"(%s61) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.delay"(%s62) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.mxu_matmul"(%s63) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.vload"(%s64) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.delay"(%s65) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.alu_imm"(%s66) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.vload"(%s67) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.alu_imm"(%s69) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.vpu_pack"(%s70) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.vload"(%s71) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.alu_imm"(%s73) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.mxu_push"(%s74) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.vload"(%s75) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.alu_imm"(%s77) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.mxu_push"(%s78) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.mxu_matmul"(%s79) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.mxu_matmul"(%s81) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.vload"(%s82) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.delay"(%s83) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.alu_imm"(%s84) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.vload"(%s85) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.alu_imm"(%s87) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.vpu_pack"(%s88) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.vload"(%s89) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.alu_imm"(%s91) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.mxu_push"(%s92) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.vload"(%s93) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.delay"(%s94) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.alu_imm"(%s95) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.mxu_push"(%s96) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.mxu_matmul"(%s97) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.delay"(%s98) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.mxu_matmul"(%s99) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.vload"(%s100) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.delay"(%s101) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.alu_imm"(%s102) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.vload"(%s103) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.delay"(%s104) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.alu_imm"(%s105) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.vpu_pack"(%s106) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.vload"(%s107) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.delay"(%s108) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.alu_imm"(%s109) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.mxu_push"(%s110) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vload"(%s111) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.alu_imm"(%s113) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.mxu_push"(%s114) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.mxu_matmul"(%s115) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.mxu_matmul"(%s117) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.vload"(%s118) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.delay"(%s119) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.alu_imm"(%s120) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.vload"(%s121) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.delay"(%s122) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.alu_imm"(%s123) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.vpu_pack"(%s124) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.vload"(%s125) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.delay"(%s126) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.alu_imm"(%s127) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.mxu_push"(%s128) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.vload"(%s129) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.delay"(%s130) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.alu_imm"(%s131) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.mxu_push"(%s132) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.mxu_matmul"(%s133) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.delay"(%s134) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.mxu_matmul"(%s135) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.vload"(%s136) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.delay"(%s137) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.alu_imm"(%s138) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.vload"(%s139) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.delay"(%s140) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.alu_imm"(%s141) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.vpu_pack"(%s142) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.vload"(%s143) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.delay"(%s144) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.alu_imm"(%s145) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.mxu_push"(%s146) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.vload"(%s147) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.delay"(%s148) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.alu_imm"(%s149) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.mxu_push"(%s150) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.mxu_matmul"(%s151) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.delay"(%s152) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.mxu_matmul"(%s153) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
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
  %s171 = "atlas.delay"(%s170) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.mxu_matmul"(%s171) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.vload"(%s172) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.delay"(%s173) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.alu_imm"(%s174) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.vload"(%s175) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.delay"(%s176) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.alu_imm"(%s177) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.vpu_pack"(%s178) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.vload"(%s179) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.delay"(%s180) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.alu_imm"(%s181) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.mxu_push"(%s182) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.vload"(%s183) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.delay"(%s184) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.alu_imm"(%s185) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.mxu_push"(%s186) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.mxu_matmul"(%s187) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.delay"(%s188) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.mxu_matmul"(%s189) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.vload"(%s190) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.delay"(%s191) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.alu_imm"(%s192) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.vload"(%s193) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.delay"(%s194) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.alu_imm"(%s195) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.vpu_pack"(%s196) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.vload"(%s197) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.delay"(%s198) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.alu_imm"(%s199) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.mxu_push"(%s200) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.vload"(%s201) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.delay"(%s202) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.alu_imm"(%s203) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.mxu_push"(%s204) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.mxu_matmul"(%s205) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.delay"(%s206) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.mxu_matmul"(%s207) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.vload"(%s208) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.delay"(%s209) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.alu_imm"(%s210) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.vload"(%s211) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.delay"(%s212) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.alu_imm"(%s213) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.vpu_pack"(%s214) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.vload"(%s215) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.delay"(%s216) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.alu_imm"(%s217) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.mxu_push"(%s218) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.vload"(%s219) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.delay"(%s220) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.alu_imm"(%s221) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.mxu_push"(%s222) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.mxu_matmul"(%s223) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.delay"(%s224) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.mxu_matmul"(%s225) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.vload"(%s226) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.delay"(%s227) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.alu_imm"(%s228) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.vload"(%s229) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.alu_imm"(%s231) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.vpu_pack"(%s232) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.vload"(%s233) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.delay"(%s234) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.alu_imm"(%s235) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.mxu_push"(%s236) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.vload"(%s237) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.delay"(%s238) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.alu_imm"(%s239) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.mxu_push"(%s240) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.mxu_matmul"(%s241) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.delay"(%s242) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.mxu_matmul"(%s243) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.vload"(%s244) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.delay"(%s245) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.alu_imm"(%s246) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.vload"(%s247) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.delay"(%s248) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.alu_imm"(%s249) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.vpu_pack"(%s250) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.vload"(%s251) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.delay"(%s252) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.alu_imm"(%s253) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.mxu_push"(%s254) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.vload"(%s255) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.delay"(%s256) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.alu_imm"(%s257) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.mxu_push"(%s258) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.mxu_matmul"(%s259) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.delay"(%s260) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.mxu_matmul"(%s261) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.vload"(%s262) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.delay"(%s263) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.alu_imm"(%s264) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.vload"(%s265) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.delay"(%s266) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.alu_imm"(%s267) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.vpu_pack"(%s268) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.vload"(%s269) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.delay"(%s270) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.alu_imm"(%s271) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.mxu_push"(%s272) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.vload"(%s273) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.delay"(%s274) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.alu_imm"(%s275) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.mxu_push"(%s276) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.mxu_matmul"(%s277) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.delay"(%s278) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.mxu_matmul"(%s279) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.vload"(%s280) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.delay"(%s281) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.alu_imm"(%s282) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.vload"(%s283) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.delay"(%s284) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.alu_imm"(%s285) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.vpu_pack"(%s286) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.vload"(%s287) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.delay"(%s288) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.alu_imm"(%s289) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.mxu_push"(%s290) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.vload"(%s291) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.delay"(%s292) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.alu_imm"(%s293) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.mxu_push"(%s294) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.mxu_matmul"(%s295) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.delay"(%s296) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.mxu_matmul"(%s297) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.vload"(%s298) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.delay"(%s299) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.alu_imm"(%s300) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.vload"(%s301) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.delay"(%s302) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.alu_imm"(%s303) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.vpu_pack"(%s304) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.vload"(%s305) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.delay"(%s306) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.alu_imm"(%s307) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.mxu_push"(%s308) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.vload"(%s309) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.delay"(%s310) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.alu_imm"(%s311) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.mxu_push"(%s312) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.mxu_matmul"(%s313) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.delay"(%s314) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.mxu_matmul"(%s315) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.vload"(%s316) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.delay"(%s317) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.alu_imm"(%s318) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.vload"(%s319) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.delay"(%s320) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.alu_imm"(%s321) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.vpu_pack"(%s322) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.vload"(%s323) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.delay"(%s324) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.alu_imm"(%s325) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.mxu_push"(%s326) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.vload"(%s327) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.delay"(%s328) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.alu_imm"(%s329) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.mxu_push"(%s330) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.mxu_matmul"(%s331) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.delay"(%s332) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.mxu_matmul"(%s333) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.vload"(%s334) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.delay"(%s335) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.alu_imm"(%s336) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.vload"(%s337) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.delay"(%s338) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.alu_imm"(%s339) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.vpu_pack"(%s340) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.vload"(%s341) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.delay"(%s342) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.alu_imm"(%s343) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.mxu_push"(%s344) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.vload"(%s345) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.delay"(%s346) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.alu_imm"(%s347) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.mxu_push"(%s348) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.mxu_matmul"(%s349) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.delay"(%s350) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.mxu_matmul"(%s351) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.vload"(%s352) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.delay"(%s353) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.alu_imm"(%s354) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.vload"(%s355) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.delay"(%s356) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.alu_imm"(%s357) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.vpu_pack"(%s358) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.vload"(%s359) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.delay"(%s360) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.alu_imm"(%s361) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.mxu_push"(%s362) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.vload"(%s363) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.delay"(%s364) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.alu_imm"(%s365) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.mxu_push"(%s366) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.mxu_matmul"(%s367) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.delay"(%s368) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.mxu_matmul"(%s369) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.vload"(%s370) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s372 = "atlas.delay"(%s371) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s373 = "atlas.alu_imm"(%s372) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s374 = "atlas.vload"(%s373) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s375 = "atlas.delay"(%s374) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s376 = "atlas.alu_imm"(%s375) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s377 = "atlas.vpu_pack"(%s376) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s378 = "atlas.vload"(%s377) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s379 = "atlas.delay"(%s378) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s380 = "atlas.alu_imm"(%s379) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s381 = "atlas.mxu_push"(%s380) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s382 = "atlas.vload"(%s381) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s383 = "atlas.delay"(%s382) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s384 = "atlas.alu_imm"(%s383) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s385 = "atlas.mxu_push"(%s384) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s386 = "atlas.mxu_matmul"(%s385) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s387 = "atlas.delay"(%s386) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s388 = "atlas.mxu_matmul"(%s387) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s389 = "atlas.vload"(%s388) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s390 = "atlas.delay"(%s389) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s391 = "atlas.alu_imm"(%s390) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s392 = "atlas.vload"(%s391) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s393 = "atlas.delay"(%s392) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s394 = "atlas.alu_imm"(%s393) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s395 = "atlas.vpu_pack"(%s394) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s396 = "atlas.vload"(%s395) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s397 = "atlas.delay"(%s396) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s398 = "atlas.alu_imm"(%s397) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s399 = "atlas.mxu_push"(%s398) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s400 = "atlas.vload"(%s399) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s401 = "atlas.delay"(%s400) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s402 = "atlas.alu_imm"(%s401) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s403 = "atlas.mxu_push"(%s402) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s404 = "atlas.mxu_matmul"(%s403) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s405 = "atlas.delay"(%s404) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s406 = "atlas.mxu_matmul"(%s405) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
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
  %s423 = "atlas.delay"(%s422) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s424 = "atlas.mxu_matmul"(%s423) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s425 = "atlas.delay"(%s424) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s426 = "atlas.mxu_pop"(%s425) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s427 = "atlas.delay"(%s426) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s428 = "atlas.mxu_pop"(%s427) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 1 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s429 = "atlas.delay"(%s428) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s430 = "atlas.vpu_binary"(%s429) {kind = "mul", dst = 12 : i32, lhs = 6 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s431 = "atlas.delay"(%s430) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s432 = "atlas.vpu_binary"(%s431) {kind = "mul", dst = 14 : i32, lhs = 8 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s433 = "atlas.delay"(%s432) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s434 = "atlas.vstore"(%s433) {src = 12 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s435 = "atlas.delay"(%s434) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s436 = "atlas.alu_imm"(%s435) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s437 = "atlas.vstore"(%s436) {src = 13 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s438 = "atlas.delay"(%s437) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s439 = "atlas.alu_imm"(%s438) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s440 = "atlas.vstore"(%s439) {src = 14 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s441 = "atlas.delay"(%s440) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s442 = "atlas.alu_imm"(%s441) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s443 = "atlas.vstore"(%s442) {src = 15 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s444 = "atlas.delay"(%s443) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s445 = "atlas.alu_imm"(%s444) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s446 = "atlas.csr"(%s445) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s447 = "atlas.csr"(%s446) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s448 = "atlas.alu_reg"(%s447) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s449 = "atlas.alu_reg"(%s448) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s450 = "atlas.csr"(%s449) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s451 = "atlas.csr"(%s450) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s452 = "atlas.trap"(%s451) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
