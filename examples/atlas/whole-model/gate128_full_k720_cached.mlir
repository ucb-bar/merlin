// Pretrained gate M32/N128; packed activation cached in VMEM; zero DMA/DRAM.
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
  %s15 = "atlas.upper"(%s14) {kind = "lui", dst = 12 : i32, immediate = 10 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.alu_imm"(%s15) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.vload"(%s16) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vload"(%s19) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.alu_imm"(%s21) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.vpu_pack"(%s22) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.vload"(%s23) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.alu_imm"(%s25) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.mxu_push"(%s26) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.vload"(%s27) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.delay"(%s28) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.alu_imm"(%s29) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.mxu_push"(%s30) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.mxu_matmul"(%s31) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.delay"(%s32) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.mxu_matmul"(%s33) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vstore"(%s35) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_imm"(%s37) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vload"(%s38) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.vload"(%s41) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.alu_imm"(%s43) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.vpu_pack"(%s44) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.vload"(%s45) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.alu_imm"(%s47) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.mxu_push"(%s48) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.vload"(%s49) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.delay"(%s50) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_imm"(%s51) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.mxu_push"(%s52) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.mxu_matmul"(%s53) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.mxu_matmul"(%s55) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.delay"(%s56) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.vstore"(%s57) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.delay"(%s58) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.alu_imm"(%s59) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.vload"(%s60) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.delay"(%s61) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.alu_imm"(%s62) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.vload"(%s63) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.alu_imm"(%s65) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.vpu_pack"(%s66) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.vload"(%s67) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.alu_imm"(%s69) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.mxu_push"(%s70) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.vload"(%s71) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.alu_imm"(%s73) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.mxu_push"(%s74) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.mxu_matmul"(%s75) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.mxu_matmul"(%s77) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.vstore"(%s79) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.alu_imm"(%s81) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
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
  %s101 = "atlas.delay"(%s100) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.vstore"(%s101) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.alu_imm"(%s103) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.vload"(%s104) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.delay"(%s105) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.alu_imm"(%s106) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.vload"(%s107) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.delay"(%s108) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.alu_imm"(%s109) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.vpu_pack"(%s110) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vload"(%s111) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.alu_imm"(%s113) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.mxu_push"(%s114) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vload"(%s115) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.alu_imm"(%s117) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.mxu_push"(%s118) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.mxu_matmul"(%s119) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.mxu_matmul"(%s121) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.delay"(%s122) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.vstore"(%s123) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.alu_imm"(%s125) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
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
  %s143 = "atlas.delay"(%s142) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.mxu_matmul"(%s143) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.delay"(%s144) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.vstore"(%s145) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.delay"(%s146) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.alu_imm"(%s147) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.vload"(%s148) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.delay"(%s149) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.alu_imm"(%s150) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.vload"(%s151) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.delay"(%s152) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.alu_imm"(%s153) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.vpu_pack"(%s154) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.vload"(%s155) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.delay"(%s156) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.alu_imm"(%s157) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.mxu_push"(%s158) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.vload"(%s159) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.delay"(%s160) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.alu_imm"(%s161) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.mxu_push"(%s162) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.mxu_matmul"(%s163) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.delay"(%s164) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.mxu_matmul"(%s165) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.vstore"(%s167) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.delay"(%s168) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.alu_imm"(%s169) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.vload"(%s170) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.delay"(%s171) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.alu_imm"(%s172) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.vload"(%s173) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.delay"(%s174) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.alu_imm"(%s175) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.vpu_pack"(%s176) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.vload"(%s177) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.delay"(%s178) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.alu_imm"(%s179) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.mxu_push"(%s180) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.vload"(%s181) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.delay"(%s182) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.alu_imm"(%s183) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.mxu_push"(%s184) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.mxu_matmul"(%s185) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.delay"(%s186) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.mxu_matmul"(%s187) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.delay"(%s188) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.vstore"(%s189) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.delay"(%s190) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.alu_imm"(%s191) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.vload"(%s192) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.delay"(%s193) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.alu_imm"(%s194) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.vload"(%s195) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.delay"(%s196) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.alu_imm"(%s197) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.vpu_pack"(%s198) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.vload"(%s199) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.delay"(%s200) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.alu_imm"(%s201) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.mxu_push"(%s202) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.vload"(%s203) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.delay"(%s204) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.alu_imm"(%s205) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.mxu_push"(%s206) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.mxu_matmul"(%s207) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.delay"(%s208) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.mxu_matmul"(%s209) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.delay"(%s210) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.vstore"(%s211) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.delay"(%s212) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.alu_imm"(%s213) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.vload"(%s214) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.delay"(%s215) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.alu_imm"(%s216) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.vload"(%s217) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.delay"(%s218) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.alu_imm"(%s219) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.vpu_pack"(%s220) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.vload"(%s221) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.delay"(%s222) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.alu_imm"(%s223) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.mxu_push"(%s224) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.vload"(%s225) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.alu_imm"(%s227) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.mxu_push"(%s228) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.mxu_matmul"(%s229) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.mxu_matmul"(%s231) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.delay"(%s232) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.vstore"(%s233) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.delay"(%s234) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.alu_imm"(%s235) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.vload"(%s236) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.delay"(%s237) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.alu_imm"(%s238) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.vload"(%s239) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.delay"(%s240) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.alu_imm"(%s241) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.vpu_pack"(%s242) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.vload"(%s243) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.delay"(%s244) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.alu_imm"(%s245) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.mxu_push"(%s246) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.vload"(%s247) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.delay"(%s248) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.alu_imm"(%s249) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.mxu_push"(%s250) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.mxu_matmul"(%s251) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.delay"(%s252) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.mxu_matmul"(%s253) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.delay"(%s254) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.vstore"(%s255) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.delay"(%s256) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.alu_imm"(%s257) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.vload"(%s258) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.delay"(%s259) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.alu_imm"(%s260) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.vload"(%s261) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.delay"(%s262) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.alu_imm"(%s263) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.vpu_pack"(%s264) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.vload"(%s265) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.delay"(%s266) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.alu_imm"(%s267) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.mxu_push"(%s268) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.vload"(%s269) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.delay"(%s270) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.alu_imm"(%s271) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.mxu_push"(%s272) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.mxu_matmul"(%s273) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.delay"(%s274) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.mxu_matmul"(%s275) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.delay"(%s276) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.vstore"(%s277) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.delay"(%s278) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.alu_imm"(%s279) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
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
  %s299 = "atlas.delay"(%s298) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.vstore"(%s299) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.delay"(%s300) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.alu_imm"(%s301) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.vload"(%s302) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.delay"(%s303) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.alu_imm"(%s304) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.vload"(%s305) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.delay"(%s306) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.alu_imm"(%s307) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.vpu_pack"(%s308) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.vload"(%s309) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.delay"(%s310) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.alu_imm"(%s311) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.mxu_push"(%s312) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.vload"(%s313) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.delay"(%s314) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.alu_imm"(%s315) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.mxu_push"(%s316) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.mxu_matmul"(%s317) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.delay"(%s318) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.mxu_matmul"(%s319) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.delay"(%s320) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.vstore"(%s321) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.delay"(%s322) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.alu_imm"(%s323) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.vload"(%s324) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.delay"(%s325) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.alu_imm"(%s326) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.vload"(%s327) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.delay"(%s328) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.alu_imm"(%s329) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.vpu_pack"(%s330) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.vload"(%s331) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.delay"(%s332) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.alu_imm"(%s333) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.mxu_push"(%s334) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.vload"(%s335) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.delay"(%s336) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.alu_imm"(%s337) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.mxu_push"(%s338) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.mxu_matmul"(%s339) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.delay"(%s340) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.mxu_matmul"(%s341) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.delay"(%s342) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.vstore"(%s343) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.delay"(%s344) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.alu_imm"(%s345) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.vload"(%s346) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.delay"(%s347) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.alu_imm"(%s348) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.vload"(%s349) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.delay"(%s350) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.alu_imm"(%s351) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.vpu_pack"(%s352) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.vload"(%s353) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.delay"(%s354) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.alu_imm"(%s355) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.mxu_push"(%s356) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.vload"(%s357) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.delay"(%s358) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.alu_imm"(%s359) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.mxu_push"(%s360) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.mxu_matmul"(%s361) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.delay"(%s362) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.mxu_matmul"(%s363) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.delay"(%s364) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.vstore"(%s365) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.delay"(%s366) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.alu_imm"(%s367) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.vload"(%s368) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.delay"(%s369) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.alu_imm"(%s370) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s372 = "atlas.vload"(%s371) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s373 = "atlas.delay"(%s372) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s374 = "atlas.alu_imm"(%s373) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s375 = "atlas.vpu_pack"(%s374) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s376 = "atlas.vload"(%s375) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s377 = "atlas.delay"(%s376) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s378 = "atlas.alu_imm"(%s377) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s379 = "atlas.mxu_push"(%s378) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s380 = "atlas.vload"(%s379) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s381 = "atlas.delay"(%s380) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s382 = "atlas.alu_imm"(%s381) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s383 = "atlas.mxu_push"(%s382) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s384 = "atlas.mxu_matmul"(%s383) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s385 = "atlas.delay"(%s384) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s386 = "atlas.mxu_matmul"(%s385) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s387 = "atlas.delay"(%s386) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s388 = "atlas.vstore"(%s387) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s389 = "atlas.delay"(%s388) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s390 = "atlas.alu_imm"(%s389) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s391 = "atlas.vload"(%s390) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s392 = "atlas.delay"(%s391) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s393 = "atlas.alu_imm"(%s392) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s394 = "atlas.vload"(%s393) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s395 = "atlas.delay"(%s394) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s396 = "atlas.alu_imm"(%s395) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s397 = "atlas.vpu_pack"(%s396) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s398 = "atlas.vload"(%s397) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s399 = "atlas.delay"(%s398) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s400 = "atlas.alu_imm"(%s399) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s401 = "atlas.mxu_push"(%s400) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s402 = "atlas.vload"(%s401) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s403 = "atlas.delay"(%s402) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s404 = "atlas.alu_imm"(%s403) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s405 = "atlas.mxu_push"(%s404) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s406 = "atlas.mxu_matmul"(%s405) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s407 = "atlas.delay"(%s406) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s408 = "atlas.mxu_matmul"(%s407) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s409 = "atlas.delay"(%s408) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s410 = "atlas.vstore"(%s409) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s411 = "atlas.delay"(%s410) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s412 = "atlas.alu_imm"(%s411) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s413 = "atlas.vload"(%s412) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s414 = "atlas.delay"(%s413) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s415 = "atlas.alu_imm"(%s414) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s416 = "atlas.vload"(%s415) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s417 = "atlas.delay"(%s416) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s418 = "atlas.alu_imm"(%s417) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s419 = "atlas.vpu_pack"(%s418) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s420 = "atlas.vload"(%s419) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s421 = "atlas.delay"(%s420) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s422 = "atlas.alu_imm"(%s421) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s423 = "atlas.mxu_push"(%s422) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s424 = "atlas.vload"(%s423) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s425 = "atlas.delay"(%s424) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s426 = "atlas.alu_imm"(%s425) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s427 = "atlas.mxu_push"(%s426) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s428 = "atlas.mxu_matmul"(%s427) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s429 = "atlas.delay"(%s428) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s430 = "atlas.mxu_matmul"(%s429) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s431 = "atlas.delay"(%s430) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s432 = "atlas.vstore"(%s431) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s433 = "atlas.delay"(%s432) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s434 = "atlas.alu_imm"(%s433) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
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
  %s451 = "atlas.delay"(%s450) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s452 = "atlas.mxu_matmul"(%s451) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s453 = "atlas.delay"(%s452) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s454 = "atlas.vstore"(%s453) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s455 = "atlas.delay"(%s454) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s456 = "atlas.alu_imm"(%s455) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s457 = "atlas.vload"(%s456) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s458 = "atlas.delay"(%s457) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s459 = "atlas.alu_imm"(%s458) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s460 = "atlas.vload"(%s459) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s461 = "atlas.delay"(%s460) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s462 = "atlas.alu_imm"(%s461) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s463 = "atlas.vpu_pack"(%s462) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s464 = "atlas.vload"(%s463) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s465 = "atlas.delay"(%s464) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s466 = "atlas.alu_imm"(%s465) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s467 = "atlas.mxu_push"(%s466) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s468 = "atlas.vload"(%s467) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s469 = "atlas.delay"(%s468) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s470 = "atlas.alu_imm"(%s469) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s471 = "atlas.mxu_push"(%s470) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s472 = "atlas.mxu_matmul"(%s471) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s473 = "atlas.delay"(%s472) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s474 = "atlas.mxu_matmul"(%s473) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s475 = "atlas.delay"(%s474) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s476 = "atlas.vstore"(%s475) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s477 = "atlas.delay"(%s476) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s478 = "atlas.alu_imm"(%s477) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s479 = "atlas.vload"(%s478) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s480 = "atlas.delay"(%s479) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s481 = "atlas.alu_imm"(%s480) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s482 = "atlas.vload"(%s481) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s483 = "atlas.delay"(%s482) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s484 = "atlas.alu_imm"(%s483) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s485 = "atlas.vpu_pack"(%s484) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s486 = "atlas.vload"(%s485) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s487 = "atlas.delay"(%s486) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s488 = "atlas.alu_imm"(%s487) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s489 = "atlas.mxu_push"(%s488) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s490 = "atlas.vload"(%s489) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s491 = "atlas.delay"(%s490) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s492 = "atlas.alu_imm"(%s491) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s493 = "atlas.mxu_push"(%s492) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s494 = "atlas.mxu_matmul"(%s493) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s495 = "atlas.delay"(%s494) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s496 = "atlas.mxu_matmul"(%s495) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s497 = "atlas.delay"(%s496) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s498 = "atlas.vstore"(%s497) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s499 = "atlas.delay"(%s498) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s500 = "atlas.alu_imm"(%s499) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s501 = "atlas.vload"(%s500) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s502 = "atlas.delay"(%s501) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s503 = "atlas.alu_imm"(%s502) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s504 = "atlas.vload"(%s503) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s505 = "atlas.delay"(%s504) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s506 = "atlas.alu_imm"(%s505) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s507 = "atlas.vpu_pack"(%s506) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s508 = "atlas.vload"(%s507) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s509 = "atlas.delay"(%s508) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s510 = "atlas.alu_imm"(%s509) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s511 = "atlas.mxu_push"(%s510) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s512 = "atlas.vload"(%s511) {dst = 5 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s513 = "atlas.delay"(%s512) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s514 = "atlas.alu_imm"(%s513) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s515 = "atlas.mxu_push"(%s514) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s516 = "atlas.mxu_matmul"(%s515) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s517 = "atlas.delay"(%s516) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s518 = "atlas.mxu_matmul"(%s517) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s519 = "atlas.delay"(%s518) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s520 = "atlas.vstore"(%s519) {src = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s521 = "atlas.delay"(%s520) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s522 = "atlas.alu_imm"(%s521) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s523 = "atlas.delay"(%s522) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s524 = "atlas.mxu_pop"(%s523) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s525 = "atlas.delay"(%s524) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s526 = "atlas.mxu_pop"(%s525) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 1 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s527 = "atlas.delay"(%s526) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s528 = "atlas.vpu_binary"(%s527) {kind = "mul", dst = 12 : i32, lhs = 6 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s529 = "atlas.delay"(%s528) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s530 = "atlas.vpu_binary"(%s529) {kind = "mul", dst = 14 : i32, lhs = 8 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s531 = "atlas.delay"(%s530) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s532 = "atlas.vstore"(%s531) {src = 12 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s533 = "atlas.delay"(%s532) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s534 = "atlas.alu_imm"(%s533) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s535 = "atlas.vstore"(%s534) {src = 13 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s536 = "atlas.delay"(%s535) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s537 = "atlas.alu_imm"(%s536) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s538 = "atlas.vstore"(%s537) {src = 14 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s539 = "atlas.delay"(%s538) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s540 = "atlas.alu_imm"(%s539) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s541 = "atlas.vstore"(%s540) {src = 15 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s542 = "atlas.delay"(%s541) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s543 = "atlas.alu_imm"(%s542) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s544 = "atlas.upper"(%s543) {kind = "lui", dst = 11 : i32, immediate = 9 : i32} : (!atlas.state) -> !atlas.state
  %s545 = "atlas.alu_imm"(%s544) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s546 = "atlas.vload"(%s545) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s547 = "atlas.delay"(%s546) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s548 = "atlas.alu_imm"(%s547) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s549 = "atlas.mxu_push"(%s548) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s550 = "atlas.vload"(%s549) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s551 = "atlas.delay"(%s550) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s552 = "atlas.alu_imm"(%s551) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s553 = "atlas.mxu_push"(%s552) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s554 = "atlas.vload"(%s553) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s555 = "atlas.delay"(%s554) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s556 = "atlas.alu_imm"(%s555) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s557 = "atlas.mxu_matmul"(%s556) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s558 = "atlas.delay"(%s557) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s559 = "atlas.mxu_matmul"(%s558) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s560 = "atlas.vload"(%s559) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s561 = "atlas.delay"(%s560) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s562 = "atlas.alu_imm"(%s561) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s563 = "atlas.mxu_push"(%s562) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s564 = "atlas.vload"(%s563) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s565 = "atlas.delay"(%s564) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s566 = "atlas.alu_imm"(%s565) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s567 = "atlas.mxu_push"(%s566) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s568 = "atlas.vload"(%s567) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s569 = "atlas.delay"(%s568) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s570 = "atlas.alu_imm"(%s569) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s571 = "atlas.mxu_matmul"(%s570) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s572 = "atlas.delay"(%s571) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s573 = "atlas.mxu_matmul"(%s572) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s574 = "atlas.vload"(%s573) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s575 = "atlas.delay"(%s574) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s576 = "atlas.alu_imm"(%s575) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s577 = "atlas.mxu_push"(%s576) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s578 = "atlas.vload"(%s577) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s579 = "atlas.delay"(%s578) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s580 = "atlas.alu_imm"(%s579) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s581 = "atlas.mxu_push"(%s580) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s582 = "atlas.vload"(%s581) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s583 = "atlas.delay"(%s582) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s584 = "atlas.alu_imm"(%s583) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s585 = "atlas.mxu_matmul"(%s584) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s586 = "atlas.delay"(%s585) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s587 = "atlas.mxu_matmul"(%s586) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s588 = "atlas.vload"(%s587) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s589 = "atlas.delay"(%s588) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s590 = "atlas.alu_imm"(%s589) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s591 = "atlas.mxu_push"(%s590) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s592 = "atlas.vload"(%s591) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s593 = "atlas.delay"(%s592) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s594 = "atlas.alu_imm"(%s593) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s595 = "atlas.mxu_push"(%s594) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s596 = "atlas.vload"(%s595) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s597 = "atlas.delay"(%s596) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s598 = "atlas.alu_imm"(%s597) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s599 = "atlas.mxu_matmul"(%s598) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s600 = "atlas.delay"(%s599) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s601 = "atlas.mxu_matmul"(%s600) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s602 = "atlas.vload"(%s601) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s603 = "atlas.delay"(%s602) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s604 = "atlas.alu_imm"(%s603) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s605 = "atlas.mxu_push"(%s604) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s606 = "atlas.vload"(%s605) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s607 = "atlas.delay"(%s606) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s608 = "atlas.alu_imm"(%s607) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s609 = "atlas.mxu_push"(%s608) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s610 = "atlas.vload"(%s609) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s611 = "atlas.delay"(%s610) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s612 = "atlas.alu_imm"(%s611) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s613 = "atlas.mxu_matmul"(%s612) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s614 = "atlas.delay"(%s613) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s615 = "atlas.mxu_matmul"(%s614) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s616 = "atlas.vload"(%s615) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s617 = "atlas.delay"(%s616) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s618 = "atlas.alu_imm"(%s617) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s619 = "atlas.mxu_push"(%s618) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s620 = "atlas.vload"(%s619) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s621 = "atlas.delay"(%s620) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s622 = "atlas.alu_imm"(%s621) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s623 = "atlas.mxu_push"(%s622) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s624 = "atlas.vload"(%s623) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s625 = "atlas.delay"(%s624) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s626 = "atlas.alu_imm"(%s625) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s627 = "atlas.mxu_matmul"(%s626) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s628 = "atlas.delay"(%s627) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s629 = "atlas.mxu_matmul"(%s628) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s630 = "atlas.vload"(%s629) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s631 = "atlas.delay"(%s630) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s632 = "atlas.alu_imm"(%s631) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s633 = "atlas.mxu_push"(%s632) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s634 = "atlas.vload"(%s633) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s635 = "atlas.delay"(%s634) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s636 = "atlas.alu_imm"(%s635) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s637 = "atlas.mxu_push"(%s636) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s638 = "atlas.vload"(%s637) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s639 = "atlas.delay"(%s638) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s640 = "atlas.alu_imm"(%s639) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s641 = "atlas.mxu_matmul"(%s640) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s642 = "atlas.delay"(%s641) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s643 = "atlas.mxu_matmul"(%s642) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s644 = "atlas.vload"(%s643) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s645 = "atlas.delay"(%s644) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s646 = "atlas.alu_imm"(%s645) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s647 = "atlas.mxu_push"(%s646) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s648 = "atlas.vload"(%s647) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s649 = "atlas.delay"(%s648) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s650 = "atlas.alu_imm"(%s649) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s651 = "atlas.mxu_push"(%s650) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s652 = "atlas.vload"(%s651) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s653 = "atlas.delay"(%s652) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s654 = "atlas.alu_imm"(%s653) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s655 = "atlas.mxu_matmul"(%s654) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s656 = "atlas.delay"(%s655) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s657 = "atlas.mxu_matmul"(%s656) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s658 = "atlas.vload"(%s657) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s659 = "atlas.delay"(%s658) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s660 = "atlas.alu_imm"(%s659) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s661 = "atlas.mxu_push"(%s660) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s662 = "atlas.vload"(%s661) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s663 = "atlas.delay"(%s662) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s664 = "atlas.alu_imm"(%s663) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s665 = "atlas.mxu_push"(%s664) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s666 = "atlas.vload"(%s665) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s667 = "atlas.delay"(%s666) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s668 = "atlas.alu_imm"(%s667) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s669 = "atlas.mxu_matmul"(%s668) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s670 = "atlas.delay"(%s669) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s671 = "atlas.mxu_matmul"(%s670) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s672 = "atlas.vload"(%s671) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s673 = "atlas.delay"(%s672) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s674 = "atlas.alu_imm"(%s673) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s675 = "atlas.mxu_push"(%s674) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s676 = "atlas.vload"(%s675) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s677 = "atlas.delay"(%s676) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s678 = "atlas.alu_imm"(%s677) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s679 = "atlas.mxu_push"(%s678) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s680 = "atlas.vload"(%s679) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s681 = "atlas.delay"(%s680) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s682 = "atlas.alu_imm"(%s681) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s683 = "atlas.mxu_matmul"(%s682) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s684 = "atlas.delay"(%s683) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s685 = "atlas.mxu_matmul"(%s684) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s686 = "atlas.vload"(%s685) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s687 = "atlas.delay"(%s686) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s688 = "atlas.alu_imm"(%s687) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s689 = "atlas.mxu_push"(%s688) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s690 = "atlas.vload"(%s689) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s691 = "atlas.delay"(%s690) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s692 = "atlas.alu_imm"(%s691) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s693 = "atlas.mxu_push"(%s692) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s694 = "atlas.vload"(%s693) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s695 = "atlas.delay"(%s694) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s696 = "atlas.alu_imm"(%s695) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s697 = "atlas.mxu_matmul"(%s696) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s698 = "atlas.delay"(%s697) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s699 = "atlas.mxu_matmul"(%s698) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s700 = "atlas.vload"(%s699) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s701 = "atlas.delay"(%s700) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s702 = "atlas.alu_imm"(%s701) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s703 = "atlas.mxu_push"(%s702) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s704 = "atlas.vload"(%s703) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s705 = "atlas.delay"(%s704) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s706 = "atlas.alu_imm"(%s705) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s707 = "atlas.mxu_push"(%s706) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s708 = "atlas.vload"(%s707) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s709 = "atlas.delay"(%s708) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s710 = "atlas.alu_imm"(%s709) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s711 = "atlas.mxu_matmul"(%s710) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s712 = "atlas.delay"(%s711) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s713 = "atlas.mxu_matmul"(%s712) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s714 = "atlas.vload"(%s713) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s715 = "atlas.delay"(%s714) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s716 = "atlas.alu_imm"(%s715) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s717 = "atlas.mxu_push"(%s716) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s718 = "atlas.vload"(%s717) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s719 = "atlas.delay"(%s718) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s720 = "atlas.alu_imm"(%s719) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s721 = "atlas.mxu_push"(%s720) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s722 = "atlas.vload"(%s721) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s723 = "atlas.delay"(%s722) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s724 = "atlas.alu_imm"(%s723) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s725 = "atlas.mxu_matmul"(%s724) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s726 = "atlas.delay"(%s725) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s727 = "atlas.mxu_matmul"(%s726) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s728 = "atlas.vload"(%s727) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s729 = "atlas.delay"(%s728) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s730 = "atlas.alu_imm"(%s729) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s731 = "atlas.mxu_push"(%s730) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s732 = "atlas.vload"(%s731) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s733 = "atlas.delay"(%s732) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s734 = "atlas.alu_imm"(%s733) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s735 = "atlas.mxu_push"(%s734) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s736 = "atlas.vload"(%s735) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s737 = "atlas.delay"(%s736) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s738 = "atlas.alu_imm"(%s737) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s739 = "atlas.mxu_matmul"(%s738) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s740 = "atlas.delay"(%s739) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s741 = "atlas.mxu_matmul"(%s740) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s742 = "atlas.vload"(%s741) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s743 = "atlas.delay"(%s742) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s744 = "atlas.alu_imm"(%s743) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s745 = "atlas.mxu_push"(%s744) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s746 = "atlas.vload"(%s745) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s747 = "atlas.delay"(%s746) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s748 = "atlas.alu_imm"(%s747) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s749 = "atlas.mxu_push"(%s748) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s750 = "atlas.vload"(%s749) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s751 = "atlas.delay"(%s750) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s752 = "atlas.alu_imm"(%s751) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s753 = "atlas.mxu_matmul"(%s752) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s754 = "atlas.delay"(%s753) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s755 = "atlas.mxu_matmul"(%s754) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s756 = "atlas.vload"(%s755) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s757 = "atlas.delay"(%s756) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s758 = "atlas.alu_imm"(%s757) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s759 = "atlas.mxu_push"(%s758) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s760 = "atlas.vload"(%s759) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s761 = "atlas.delay"(%s760) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s762 = "atlas.alu_imm"(%s761) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s763 = "atlas.mxu_push"(%s762) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s764 = "atlas.vload"(%s763) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s765 = "atlas.delay"(%s764) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s766 = "atlas.alu_imm"(%s765) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s767 = "atlas.mxu_matmul"(%s766) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s768 = "atlas.delay"(%s767) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s769 = "atlas.mxu_matmul"(%s768) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s770 = "atlas.vload"(%s769) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s771 = "atlas.delay"(%s770) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s772 = "atlas.alu_imm"(%s771) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s773 = "atlas.mxu_push"(%s772) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s774 = "atlas.vload"(%s773) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s775 = "atlas.delay"(%s774) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s776 = "atlas.alu_imm"(%s775) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s777 = "atlas.mxu_push"(%s776) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s778 = "atlas.vload"(%s777) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s779 = "atlas.delay"(%s778) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s780 = "atlas.alu_imm"(%s779) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s781 = "atlas.mxu_matmul"(%s780) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s782 = "atlas.delay"(%s781) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s783 = "atlas.mxu_matmul"(%s782) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s784 = "atlas.vload"(%s783) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s785 = "atlas.delay"(%s784) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s786 = "atlas.alu_imm"(%s785) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s787 = "atlas.mxu_push"(%s786) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s788 = "atlas.vload"(%s787) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s789 = "atlas.delay"(%s788) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s790 = "atlas.alu_imm"(%s789) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s791 = "atlas.mxu_push"(%s790) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s792 = "atlas.vload"(%s791) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s793 = "atlas.delay"(%s792) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s794 = "atlas.alu_imm"(%s793) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s795 = "atlas.mxu_matmul"(%s794) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s796 = "atlas.delay"(%s795) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s797 = "atlas.mxu_matmul"(%s796) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s798 = "atlas.vload"(%s797) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s799 = "atlas.delay"(%s798) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s800 = "atlas.alu_imm"(%s799) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s801 = "atlas.mxu_push"(%s800) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s802 = "atlas.vload"(%s801) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s803 = "atlas.delay"(%s802) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s804 = "atlas.alu_imm"(%s803) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s805 = "atlas.mxu_push"(%s804) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s806 = "atlas.vload"(%s805) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s807 = "atlas.delay"(%s806) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s808 = "atlas.alu_imm"(%s807) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s809 = "atlas.mxu_matmul"(%s808) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s810 = "atlas.delay"(%s809) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s811 = "atlas.mxu_matmul"(%s810) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s812 = "atlas.vload"(%s811) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s813 = "atlas.delay"(%s812) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s814 = "atlas.alu_imm"(%s813) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s815 = "atlas.mxu_push"(%s814) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s816 = "atlas.vload"(%s815) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s817 = "atlas.delay"(%s816) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s818 = "atlas.alu_imm"(%s817) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s819 = "atlas.mxu_push"(%s818) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s820 = "atlas.vload"(%s819) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s821 = "atlas.delay"(%s820) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s822 = "atlas.alu_imm"(%s821) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s823 = "atlas.mxu_matmul"(%s822) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s824 = "atlas.delay"(%s823) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s825 = "atlas.mxu_matmul"(%s824) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s826 = "atlas.vload"(%s825) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s827 = "atlas.delay"(%s826) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s828 = "atlas.alu_imm"(%s827) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s829 = "atlas.mxu_push"(%s828) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s830 = "atlas.vload"(%s829) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s831 = "atlas.delay"(%s830) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s832 = "atlas.alu_imm"(%s831) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s833 = "atlas.mxu_push"(%s832) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s834 = "atlas.vload"(%s833) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s835 = "atlas.delay"(%s834) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s836 = "atlas.alu_imm"(%s835) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s837 = "atlas.mxu_matmul"(%s836) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s838 = "atlas.delay"(%s837) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s839 = "atlas.mxu_matmul"(%s838) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s840 = "atlas.vload"(%s839) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s841 = "atlas.delay"(%s840) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s842 = "atlas.alu_imm"(%s841) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s843 = "atlas.mxu_push"(%s842) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s844 = "atlas.vload"(%s843) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s845 = "atlas.delay"(%s844) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s846 = "atlas.alu_imm"(%s845) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s847 = "atlas.mxu_push"(%s846) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s848 = "atlas.vload"(%s847) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s849 = "atlas.delay"(%s848) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s850 = "atlas.alu_imm"(%s849) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s851 = "atlas.mxu_matmul"(%s850) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s852 = "atlas.delay"(%s851) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s853 = "atlas.mxu_matmul"(%s852) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s854 = "atlas.vload"(%s853) {dst = 4 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s855 = "atlas.delay"(%s854) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s856 = "atlas.alu_imm"(%s855) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s857 = "atlas.mxu_push"(%s856) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s858 = "atlas.vload"(%s857) {dst = 5 : i32, base = 10 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s859 = "atlas.delay"(%s858) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s860 = "atlas.alu_imm"(%s859) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s861 = "atlas.mxu_push"(%s860) {kind = "weight_fp8", unit = 0 : i32, src = 5 : i32, slot = 1 : i32} : (!atlas.state) -> !atlas.state
  %s862 = "atlas.vload"(%s861) {dst = 2 : i32, base = 11 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s863 = "atlas.delay"(%s862) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s864 = "atlas.alu_imm"(%s863) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s865 = "atlas.mxu_matmul"(%s864) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s866 = "atlas.delay"(%s865) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s867 = "atlas.mxu_matmul"(%s866) {unit = 0 : i32, src = 2 : i32, weight_slot = 1 : i32, acc_slot = 1 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s868 = "atlas.delay"(%s867) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s869 = "atlas.mxu_pop"(%s868) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s870 = "atlas.delay"(%s869) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s871 = "atlas.mxu_pop"(%s870) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 1 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s872 = "atlas.delay"(%s871) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s873 = "atlas.vpu_binary"(%s872) {kind = "mul", dst = 12 : i32, lhs = 6 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s874 = "atlas.delay"(%s873) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s875 = "atlas.vpu_binary"(%s874) {kind = "mul", dst = 14 : i32, lhs = 8 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s876 = "atlas.delay"(%s875) {cycles = 65 : i32} : (!atlas.state) -> !atlas.state
  %s877 = "atlas.vstore"(%s876) {src = 12 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s878 = "atlas.delay"(%s877) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s879 = "atlas.alu_imm"(%s878) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s880 = "atlas.vstore"(%s879) {src = 13 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s881 = "atlas.delay"(%s880) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s882 = "atlas.alu_imm"(%s881) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s883 = "atlas.vstore"(%s882) {src = 14 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s884 = "atlas.delay"(%s883) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s885 = "atlas.alu_imm"(%s884) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s886 = "atlas.vstore"(%s885) {src = 15 : i32, base = 12 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s887 = "atlas.delay"(%s886) {cycles = 35 : i32} : (!atlas.state) -> !atlas.state
  %s888 = "atlas.alu_imm"(%s887) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s889 = "atlas.csr"(%s888) {kind = "rrs", dst = 26 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s890 = "atlas.csr"(%s889) {kind = "rrs", dst = 27 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s891 = "atlas.alu_reg"(%s890) {kind = "sub", dst = 28 : i32, lhs = 27 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s892 = "atlas.alu_reg"(%s891) {kind = "sub", dst = 29 : i32, lhs = 26 : i32, rhs = 25 : i32} : (!atlas.state) -> !atlas.state
  %s893 = "atlas.csr"(%s892) {kind = "rrw", dst = 0 : i32, source = 28 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s894 = "atlas.csr"(%s893) {kind = "rrw", dst = 0 : i32, source = 29 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s895 = "atlas.trap"(%s894) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
