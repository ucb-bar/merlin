// Complete one 32x32x768 SmolVLA patch Conv2d tile; VMEM only, no DMA.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.upper"(%s2) {kind = "lui", dst = 26 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.upper"(%s3) {kind = "lui", dst = 27 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.scalar_load"(%s6) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 120 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.vli"(%s7) {mode = "all", dst = 8 : i32, immediate = 13952 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.delay"(%s8) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.alu_imm"(%s9) {kind = "addi", dst = 10 : i32, src = 26 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.alu_imm"(%s10) {kind = "addi", dst = 11 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.upper"(%s11) {kind = "lui", dst = 12 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.alu_imm"(%s13) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.scalar_load"(%s14) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.delay"(%s15) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.scalar_store"(%s16) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.scalar_load"(%s17) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.scalar_store"(%s19) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 32 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.scalar_load"(%s20) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.scalar_store"(%s22) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.scalar_load"(%s23) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.scalar_store"(%s25) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 36 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.scalar_load"(%s26) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.scalar_store"(%s28) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.scalar_load"(%s29) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.scalar_store"(%s31) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 40 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.scalar_load"(%s32) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.scalar_store"(%s34) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.scalar_load"(%s35) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.scalar_store"(%s37) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 44 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.scalar_load"(%s38) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.scalar_store"(%s40) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.scalar_load"(%s41) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.scalar_store"(%s43) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 48 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.scalar_load"(%s44) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.delay"(%s45) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.scalar_store"(%s46) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.scalar_load"(%s47) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.delay"(%s48) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.scalar_store"(%s49) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 52 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.scalar_load"(%s50) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.delay"(%s51) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.scalar_store"(%s52) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.scalar_load"(%s53) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.scalar_store"(%s55) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 56 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.scalar_load"(%s56) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.delay"(%s57) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.scalar_store"(%s58) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.scalar_load"(%s59) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.delay"(%s60) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.scalar_store"(%s61) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 60 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.alu_imm"(%s62) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.alu_imm"(%s63) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.alu_imm"(%s64) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 64 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.alu_imm"(%s65) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.branch"(%s66) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -104 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.alu_imm"(%s67) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.alu_imm"(%s68) {kind = "addi", dst = 26 : i32, src = 11 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.vload"(%s69) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.vload"(%s71) {dst = 1 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.vpu_pack"(%s73) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.vload"(%s75) {dst = 4 : i32, base = 27 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.mxu_push"(%s77) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.mxu_matmul"(%s79) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.alu_imm"(%s81) {kind = "addi", dst = 27 : i32, src = 27 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.alu_imm"(%s82) {kind = "addi", dst = 18 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.alu_imm"(%s83) {kind = "addi", dst = 19 : i32, src = 0 : i32, immediate = 24 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.alu_imm"(%s84) {kind = "addi", dst = 10 : i32, src = 26 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.alu_imm"(%s85) {kind = "addi", dst = 11 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.upper"(%s86) {kind = "lui", dst = 12 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.alu_imm"(%s87) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.alu_imm"(%s88) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.scalar_load"(%s89) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.scalar_store"(%s91) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.scalar_load"(%s92) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.delay"(%s93) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.scalar_store"(%s94) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 32 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.scalar_load"(%s95) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.scalar_store"(%s97) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.scalar_load"(%s98) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.delay"(%s99) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.scalar_store"(%s100) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 36 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.scalar_load"(%s101) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.scalar_store"(%s103) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.scalar_load"(%s104) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.delay"(%s105) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.scalar_store"(%s106) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 40 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.scalar_load"(%s107) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.delay"(%s108) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.scalar_store"(%s109) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.scalar_load"(%s110) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.delay"(%s111) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.scalar_store"(%s112) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 44 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.scalar_load"(%s113) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.delay"(%s114) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.scalar_store"(%s115) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.scalar_load"(%s116) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.delay"(%s117) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.scalar_store"(%s118) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 48 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.scalar_load"(%s119) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.scalar_store"(%s121) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.scalar_load"(%s122) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.delay"(%s123) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.scalar_store"(%s124) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 52 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.scalar_load"(%s125) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.delay"(%s126) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.scalar_store"(%s127) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.scalar_load"(%s128) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.delay"(%s129) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.scalar_store"(%s130) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 56 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.scalar_load"(%s131) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.delay"(%s132) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.scalar_store"(%s133) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.scalar_load"(%s134) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.delay"(%s135) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.scalar_store"(%s136) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 60 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.alu_imm"(%s137) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.alu_imm"(%s138) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.alu_imm"(%s139) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 64 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.alu_imm"(%s140) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.branch"(%s141) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -104 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.alu_imm"(%s142) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.alu_imm"(%s143) {kind = "addi", dst = 26 : i32, src = 11 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.vload"(%s144) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.delay"(%s145) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.vload"(%s146) {dst = 1 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.delay"(%s147) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.vpu_pack"(%s148) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.delay"(%s149) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.vload"(%s150) {dst = 4 : i32, base = 27 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.delay"(%s151) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.mxu_push"(%s152) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.delay"(%s153) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.mxu_matmul"(%s154) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.delay"(%s155) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.alu_imm"(%s156) {kind = "addi", dst = 27 : i32, src = 27 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.alu_imm"(%s157) {kind = "addi", dst = 18 : i32, src = 18 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.branch"(%s158) {kind = "blt", lhs = 18 : i32, rhs = 19 : i32, offset_bytes = -148 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.alu_imm"(%s159) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.mxu_pop"(%s160) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.delay"(%s161) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.vpu_binary"(%s162) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.delay"(%s163) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.upper"(%s164) {kind = "lui", dst = 9 : i32, immediate = 6 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.vload"(%s165) {dst = 12 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.alu_imm"(%s167) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.vload"(%s168) {dst = 13 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.delay"(%s169) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.vpu_binary"(%s170) {kind = "add", dst = 14 : i32, lhs = 10 : i32, rhs = 12 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.delay"(%s171) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.alu_imm"(%s172) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.vstore"(%s173) {src = 14 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.delay"(%s174) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.alu_imm"(%s175) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.vstore"(%s176) {src = 15 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.delay"(%s177) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.csr"(%s178) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.csr"(%s179) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.alu_reg"(%s180) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.alu_reg"(%s181) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.csr"(%s182) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.csr"(%s183) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.trap"(%s184) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
