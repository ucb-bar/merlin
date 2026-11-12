module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.alu_imm"(%s0) {kind = "addi", dst = 28 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.alu_imm"(%s1) {kind = "addi", dst = 5 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.dma_config"(%s2) {channel = 0 : i32, base_reg = 5 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.alu_imm"(%s3) {kind = "addi", dst = 2 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.upper"(%s5) {kind = "lui", dst = 1 : i32, immediate = 589824 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.dma"(%s6) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.dma_wait"(%s7) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.vload"(%s8) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.alu_imm"(%s10) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.upper"(%s11) {kind = "lui", dst = 1 : i32, immediate = 589829 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.dma"(%s13) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.dma_wait"(%s14) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vload"(%s15) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.mxu_push"(%s17) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.mxu_matmul"(%s19) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.alu_imm"(%s21) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.upper"(%s22) {kind = "lui", dst = 1 : i32, immediate = 589824 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.alu_imm"(%s23) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.dma"(%s24) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.dma_wait"(%s25) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.vload"(%s26) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.upper"(%s29) {kind = "lui", dst = 1 : i32, immediate = 589829 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.dma"(%s30) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.dma_wait"(%s31) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.vload"(%s32) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.mxu_push"(%s34) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.mxu_matmul"(%s36) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.delay"(%s37) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.alu_imm"(%s38) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.upper"(%s39) {kind = "lui", dst = 1 : i32, immediate = 589825 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.dma"(%s41) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.dma_wait"(%s42) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.vload"(%s43) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.delay"(%s44) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.alu_imm"(%s45) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.upper"(%s46) {kind = "lui", dst = 1 : i32, immediate = 589829 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.alu_imm"(%s47) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.dma"(%s48) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.dma_wait"(%s49) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.vload"(%s50) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.delay"(%s51) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.mxu_push"(%s52) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.delay"(%s53) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.mxu_matmul"(%s54) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.delay"(%s55) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.alu_imm"(%s56) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.upper"(%s57) {kind = "lui", dst = 1 : i32, immediate = 589825 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.alu_imm"(%s58) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.dma"(%s59) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.dma_wait"(%s60) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.vload"(%s61) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.delay"(%s62) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.alu_imm"(%s63) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.upper"(%s64) {kind = "lui", dst = 1 : i32, immediate = 589830 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.alu_imm"(%s65) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.dma"(%s66) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.dma_wait"(%s67) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.vload"(%s68) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.delay"(%s69) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.mxu_push"(%s70) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.delay"(%s71) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.mxu_matmul"(%s72) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.delay"(%s73) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.alu_imm"(%s74) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.upper"(%s75) {kind = "lui", dst = 1 : i32, immediate = 589825 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.dma"(%s76) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.dma_wait"(%s77) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.vload"(%s78) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.delay"(%s79) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.alu_imm"(%s80) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.upper"(%s81) {kind = "lui", dst = 1 : i32, immediate = 589830 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.alu_imm"(%s82) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.dma"(%s83) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.dma_wait"(%s84) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.vload"(%s85) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.mxu_push"(%s87) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_matmul"(%s89) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.alu_imm"(%s91) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.upper"(%s92) {kind = "lui", dst = 1 : i32, immediate = 589825 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.alu_imm"(%s93) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.dma"(%s94) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.dma_wait"(%s95) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.vload"(%s96) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.delay"(%s97) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.alu_imm"(%s98) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.upper"(%s99) {kind = "lui", dst = 1 : i32, immediate = 589830 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.dma"(%s100) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.dma_wait"(%s101) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.vload"(%s102) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.delay"(%s103) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.mxu_push"(%s104) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.delay"(%s105) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.mxu_matmul"(%s106) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.delay"(%s107) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.alu_imm"(%s108) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.upper"(%s109) {kind = "lui", dst = 1 : i32, immediate = 589826 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.alu_imm"(%s110) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.dma"(%s111) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.dma_wait"(%s112) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.vload"(%s113) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.delay"(%s114) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.alu_imm"(%s115) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.upper"(%s116) {kind = "lui", dst = 1 : i32, immediate = 589830 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.alu_imm"(%s117) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.dma"(%s118) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.dma_wait"(%s119) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.vload"(%s120) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.delay"(%s121) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.mxu_push"(%s122) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.delay"(%s123) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.mxu_matmul"(%s124) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.delay"(%s125) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.alu_imm"(%s126) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.upper"(%s127) {kind = "lui", dst = 1 : i32, immediate = 589826 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.alu_imm"(%s128) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.dma"(%s129) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.dma_wait"(%s130) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.vload"(%s131) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.delay"(%s132) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.alu_imm"(%s133) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.upper"(%s134) {kind = "lui", dst = 1 : i32, immediate = 589831 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.alu_imm"(%s135) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.dma"(%s136) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.dma_wait"(%s137) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.vload"(%s138) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.delay"(%s139) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.mxu_push"(%s140) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.delay"(%s141) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.mxu_matmul"(%s142) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.delay"(%s143) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.alu_imm"(%s144) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.upper"(%s145) {kind = "lui", dst = 1 : i32, immediate = 589826 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.dma"(%s146) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.dma_wait"(%s147) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.vload"(%s148) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.delay"(%s149) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.alu_imm"(%s150) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.upper"(%s151) {kind = "lui", dst = 1 : i32, immediate = 589831 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.alu_imm"(%s152) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.dma"(%s153) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.dma_wait"(%s154) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.vload"(%s155) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.delay"(%s156) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.mxu_push"(%s157) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.delay"(%s158) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.mxu_matmul"(%s159) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.delay"(%s160) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.alu_imm"(%s161) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.upper"(%s162) {kind = "lui", dst = 1 : i32, immediate = 589826 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.alu_imm"(%s163) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.dma"(%s164) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.dma_wait"(%s165) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.vload"(%s166) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.delay"(%s167) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.alu_imm"(%s168) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.upper"(%s169) {kind = "lui", dst = 1 : i32, immediate = 589831 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.dma"(%s170) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.dma_wait"(%s171) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.vload"(%s172) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.delay"(%s173) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.mxu_push"(%s174) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.delay"(%s175) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.mxu_matmul"(%s176) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.delay"(%s177) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.alu_imm"(%s178) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.upper"(%s179) {kind = "lui", dst = 1 : i32, immediate = 589827 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.alu_imm"(%s180) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.dma"(%s181) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.dma_wait"(%s182) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.vload"(%s183) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.delay"(%s184) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.alu_imm"(%s185) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.upper"(%s186) {kind = "lui", dst = 1 : i32, immediate = 589831 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.alu_imm"(%s187) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.dma"(%s188) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.dma_wait"(%s189) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.vload"(%s190) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.delay"(%s191) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.mxu_push"(%s192) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.delay"(%s193) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.mxu_matmul"(%s194) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.delay"(%s195) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.alu_imm"(%s196) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.upper"(%s197) {kind = "lui", dst = 1 : i32, immediate = 589827 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.alu_imm"(%s198) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.dma"(%s199) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.dma_wait"(%s200) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.vload"(%s201) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.delay"(%s202) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.alu_imm"(%s203) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.upper"(%s204) {kind = "lui", dst = 1 : i32, immediate = 589832 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.alu_imm"(%s205) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.dma"(%s206) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.dma_wait"(%s207) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.vload"(%s208) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.delay"(%s209) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.mxu_push"(%s210) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.delay"(%s211) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.mxu_matmul"(%s212) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.delay"(%s213) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.alu_imm"(%s214) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.upper"(%s215) {kind = "lui", dst = 1 : i32, immediate = 589827 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.dma"(%s216) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.dma_wait"(%s217) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.vload"(%s218) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.delay"(%s219) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.alu_imm"(%s220) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.upper"(%s221) {kind = "lui", dst = 1 : i32, immediate = 589832 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.alu_imm"(%s222) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.dma"(%s223) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.dma_wait"(%s224) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.vload"(%s225) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.mxu_push"(%s227) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.delay"(%s228) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.mxu_matmul"(%s229) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.alu_imm"(%s231) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.upper"(%s232) {kind = "lui", dst = 1 : i32, immediate = 589827 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.alu_imm"(%s233) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.dma"(%s234) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.dma_wait"(%s235) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.vload"(%s236) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.delay"(%s237) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.alu_imm"(%s238) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.upper"(%s239) {kind = "lui", dst = 1 : i32, immediate = 589832 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.dma"(%s240) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.dma_wait"(%s241) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.vload"(%s242) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.delay"(%s243) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.mxu_push"(%s244) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.delay"(%s245) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.mxu_matmul"(%s246) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.delay"(%s247) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.alu_imm"(%s248) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.upper"(%s249) {kind = "lui", dst = 1 : i32, immediate = 589828 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.alu_imm"(%s250) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.dma"(%s251) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.dma_wait"(%s252) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.vload"(%s253) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.delay"(%s254) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.alu_imm"(%s255) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.upper"(%s256) {kind = "lui", dst = 1 : i32, immediate = 589832 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.alu_imm"(%s257) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.dma"(%s258) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.dma_wait"(%s259) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.vload"(%s260) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.delay"(%s261) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.mxu_push"(%s262) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.delay"(%s263) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.mxu_matmul"(%s264) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.delay"(%s265) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.alu_imm"(%s266) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.upper"(%s267) {kind = "lui", dst = 1 : i32, immediate = 589828 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.alu_imm"(%s268) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.dma"(%s269) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.dma_wait"(%s270) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.vload"(%s271) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.delay"(%s272) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.alu_imm"(%s273) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.upper"(%s274) {kind = "lui", dst = 1 : i32, immediate = 589833 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.alu_imm"(%s275) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.dma"(%s276) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.dma_wait"(%s277) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.vload"(%s278) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.delay"(%s279) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.mxu_push"(%s280) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.delay"(%s281) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.mxu_matmul"(%s282) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.delay"(%s283) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.alu_imm"(%s284) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.upper"(%s285) {kind = "lui", dst = 1 : i32, immediate = 589828 : i32} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.dma"(%s286) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.dma_wait"(%s287) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.vload"(%s288) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.delay"(%s289) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.alu_imm"(%s290) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.upper"(%s291) {kind = "lui", dst = 1 : i32, immediate = 589833 : i32} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.alu_imm"(%s292) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.dma"(%s293) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.dma_wait"(%s294) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.vload"(%s295) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.delay"(%s296) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.mxu_push"(%s297) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.delay"(%s298) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.mxu_matmul"(%s299) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.delay"(%s300) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.alu_imm"(%s301) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.upper"(%s302) {kind = "lui", dst = 1 : i32, immediate = 589828 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.alu_imm"(%s303) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.dma"(%s304) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.dma_wait"(%s305) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.vload"(%s306) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.delay"(%s307) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.alu_imm"(%s308) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.upper"(%s309) {kind = "lui", dst = 1 : i32, immediate = 589833 : i32} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.dma"(%s310) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.dma_wait"(%s311) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.vload"(%s312) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.delay"(%s313) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.mxu_push"(%s314) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.delay"(%s315) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.mxu_matmul"(%s316) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.delay"(%s317) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.alu_imm"(%s318) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.upper"(%s319) {kind = "lui", dst = 1 : i32, immediate = 589829 : i32} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.alu_imm"(%s320) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.dma"(%s321) {direction = "load", channel = 0 : i32, reg = 6 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.dma_wait"(%s322) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.vload"(%s323) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.delay"(%s324) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.alu_imm"(%s325) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.upper"(%s326) {kind = "lui", dst = 1 : i32, immediate = 589833 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.alu_imm"(%s327) {kind = "addi", dst = 1 : i32, src = 1 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.dma"(%s328) {direction = "load", channel = 0 : i32, reg = 7 : i32, dram = 1 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.dma_wait"(%s329) {channel = 0 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.vload"(%s330) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.delay"(%s331) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.mxu_push"(%s332) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.delay"(%s333) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.mxu_matmul"(%s334) {unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.delay"(%s335) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.mxu_pop"(%s336) {format = "bf16", unit = 1 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.delay"(%s337) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.alu_imm"(%s338) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.vstore"(%s339) {src = 8 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.delay"(%s340) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.upper"(%s341) {kind = "lui", dst = 3 : i32, immediate = 589834 : i32} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.alu_imm"(%s342) {kind = "addi", dst = 3 : i32, src = 3 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.dma"(%s343) {direction = "store", channel = 1 : i32, reg = 8 : i32, dram = 3 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.dma_wait"(%s344) {channel = 1 : i32} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.alu_imm"(%s345) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.vstore"(%s346) {src = 9 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.delay"(%s347) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.upper"(%s348) {kind = "lui", dst = 3 : i32, immediate = 589834 : i32} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.alu_imm"(%s349) {kind = "addi", dst = 3 : i32, src = 3 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.dma"(%s350) {direction = "store", channel = 1 : i32, reg = 8 : i32, dram = 3 : i32, size = 2 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.dma_wait"(%s351) {channel = 1 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.alu_imm"(%s352) {kind = "addi", dst = 1 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.csr"(%s353) {kind = "rrw", dst = 0 : i32, source = 1 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.trap"(%s354) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
