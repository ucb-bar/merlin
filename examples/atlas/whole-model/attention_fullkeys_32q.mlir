// BF16 Q producer, prepacked K/V; device QK->mask->cross-key softmax->PV.
// Q rows 0:32, full K=64, all 163 keys, output columns 0:32.
// The first 32 query rows and first 32 output columns are source-shape partials.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 121 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.upper"(%s3) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.vload"(%s5) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.delay"(%s6) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vload"(%s9) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.vpu_pack"(%s11) {direction = "bf16_to_fp8", dst = 42 : i32, src = 40 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.delay"(%s12) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.upper"(%s13) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vstore"(%s15) {src = 42 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.upper"(%s17) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vload"(%s19) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.upper"(%s21) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.alu_imm"(%s22) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.vload"(%s23) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vpu_pack"(%s25) {direction = "bf16_to_fp8", dst = 42 : i32, src = 40 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.upper"(%s27) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vstore"(%s29) {src = 42 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.upper"(%s31) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.alu_imm"(%s32) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.vload"(%s33) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.upper"(%s35) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.alu_imm"(%s36) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.vload"(%s37) {dst = 2 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.delay"(%s38) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.vli"(%s39) {mode = "all", dst = 34 : i32, immediate = 14720 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.upper"(%s41) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.alu_imm"(%s42) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.vload"(%s43) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.delay"(%s44) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.mxu_push"(%s45) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.mxu_matmul"(%s47) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.delay"(%s48) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.upper"(%s49) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.alu_imm"(%s50) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.vload"(%s51) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.delay"(%s52) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.mxu_push"(%s53) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.mxu_matmul"(%s55) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.delay"(%s56) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.mxu_pop"(%s57) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.delay"(%s58) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.vpu_binary"(%s59) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.delay"(%s60) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.upper"(%s61) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.alu_imm"(%s62) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.vload"(%s63) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.upper"(%s65) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.alu_imm"(%s66) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.vload"(%s67) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.vpu_binary"(%s69) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.vpu_reduce"(%s71) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.vpu_binary"(%s73) {kind = "max", dst = 28 : i32, lhs = 24 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.upper"(%s75) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.alu_imm"(%s76) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.vstore"(%s77) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.upper"(%s79) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.alu_imm"(%s80) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.vstore"(%s81) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.delay"(%s82) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.upper"(%s83) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.alu_imm"(%s84) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.vload"(%s85) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.mxu_push"(%s87) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_matmul"(%s89) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.upper"(%s91) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.alu_imm"(%s92) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.vload"(%s93) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.delay"(%s94) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.mxu_push"(%s95) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.mxu_matmul"(%s97) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.delay"(%s98) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.mxu_pop"(%s99) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.delay"(%s100) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.vpu_binary"(%s101) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.upper"(%s103) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.alu_imm"(%s104) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.vload"(%s105) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.delay"(%s106) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.upper"(%s107) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.alu_imm"(%s108) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.vload"(%s109) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.delay"(%s110) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vpu_binary"(%s111) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.vpu_reduce"(%s113) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.delay"(%s114) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vpu_binary"(%s115) {kind = "max", dst = 28 : i32, lhs = 28 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.upper"(%s117) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.alu_imm"(%s118) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.vstore"(%s119) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.upper"(%s121) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.alu_imm"(%s122) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.vstore"(%s123) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.upper"(%s125) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.alu_imm"(%s126) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.vload"(%s127) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.delay"(%s128) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.mxu_push"(%s129) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.delay"(%s130) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.mxu_matmul"(%s131) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.delay"(%s132) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.upper"(%s133) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.alu_imm"(%s134) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.vload"(%s135) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.delay"(%s136) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.mxu_push"(%s137) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.delay"(%s138) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.mxu_matmul"(%s139) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.delay"(%s140) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.mxu_pop"(%s141) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.delay"(%s142) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.vpu_binary"(%s143) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.delay"(%s144) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.upper"(%s145) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.alu_imm"(%s146) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.vload"(%s147) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.delay"(%s148) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.upper"(%s149) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.alu_imm"(%s150) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.vload"(%s151) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.delay"(%s152) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.vpu_binary"(%s153) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.delay"(%s154) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.vpu_reduce"(%s155) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.delay"(%s156) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.vpu_binary"(%s157) {kind = "max", dst = 28 : i32, lhs = 28 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.delay"(%s158) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.upper"(%s159) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.alu_imm"(%s160) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.vstore"(%s161) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.delay"(%s162) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.upper"(%s163) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.alu_imm"(%s164) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.vstore"(%s165) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.upper"(%s167) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.alu_imm"(%s168) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.vload"(%s169) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.delay"(%s170) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.mxu_push"(%s171) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.delay"(%s172) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.mxu_matmul"(%s173) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.delay"(%s174) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.upper"(%s175) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.alu_imm"(%s176) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.vload"(%s177) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.delay"(%s178) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.mxu_push"(%s179) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.delay"(%s180) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.mxu_matmul"(%s181) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.delay"(%s182) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.mxu_pop"(%s183) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.delay"(%s184) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.vpu_binary"(%s185) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.delay"(%s186) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.upper"(%s187) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.alu_imm"(%s188) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.vload"(%s189) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.delay"(%s190) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.upper"(%s191) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.alu_imm"(%s192) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.vload"(%s193) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.delay"(%s194) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.vpu_binary"(%s195) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.delay"(%s196) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.vpu_reduce"(%s197) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.delay"(%s198) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.vpu_binary"(%s199) {kind = "max", dst = 28 : i32, lhs = 28 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.delay"(%s200) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.upper"(%s201) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.alu_imm"(%s202) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.vstore"(%s203) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.delay"(%s204) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.upper"(%s205) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.alu_imm"(%s206) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.vstore"(%s207) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.delay"(%s208) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.upper"(%s209) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.alu_imm"(%s210) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.vload"(%s211) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.delay"(%s212) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.mxu_push"(%s213) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.delay"(%s214) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.mxu_matmul"(%s215) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.delay"(%s216) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.upper"(%s217) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.alu_imm"(%s218) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.vload"(%s219) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.delay"(%s220) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.mxu_push"(%s221) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.delay"(%s222) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.mxu_matmul"(%s223) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.delay"(%s224) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.mxu_pop"(%s225) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.vpu_binary"(%s227) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.delay"(%s228) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.upper"(%s229) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.vload"(%s230) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.delay"(%s231) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.upper"(%s232) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.alu_imm"(%s233) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.vload"(%s234) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.delay"(%s235) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.vpu_binary"(%s236) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.delay"(%s237) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.vpu_reduce"(%s238) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.delay"(%s239) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.vpu_binary"(%s240) {kind = "max", dst = 28 : i32, lhs = 28 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.delay"(%s241) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.upper"(%s242) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.alu_imm"(%s243) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.vstore"(%s244) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.delay"(%s245) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.upper"(%s246) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.alu_imm"(%s247) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.vstore"(%s248) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.delay"(%s249) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.upper"(%s250) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.vload"(%s251) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.delay"(%s252) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.mxu_push"(%s253) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.delay"(%s254) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.mxu_matmul"(%s255) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.delay"(%s256) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.upper"(%s257) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.alu_imm"(%s258) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.vload"(%s259) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.delay"(%s260) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.mxu_push"(%s261) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.delay"(%s262) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.mxu_matmul"(%s263) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.delay"(%s264) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.mxu_pop"(%s265) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.delay"(%s266) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s268 = "atlas.vpu_binary"(%s267) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s269 = "atlas.delay"(%s268) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s270 = "atlas.upper"(%s269) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s271 = "atlas.alu_imm"(%s270) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s272 = "atlas.vload"(%s271) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s273 = "atlas.delay"(%s272) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s274 = "atlas.upper"(%s273) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s275 = "atlas.alu_imm"(%s274) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s276 = "atlas.vload"(%s275) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s277 = "atlas.delay"(%s276) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s278 = "atlas.vpu_binary"(%s277) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s279 = "atlas.delay"(%s278) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s280 = "atlas.vpu_reduce"(%s279) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s281 = "atlas.delay"(%s280) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s282 = "atlas.vpu_binary"(%s281) {kind = "max", dst = 28 : i32, lhs = 28 : i32, rhs = 24 : i32} : (!atlas.state) -> !atlas.state
  %s283 = "atlas.delay"(%s282) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s284 = "atlas.upper"(%s283) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s285 = "atlas.alu_imm"(%s284) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s286 = "atlas.vstore"(%s285) {src = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s287 = "atlas.delay"(%s286) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s288 = "atlas.upper"(%s287) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s289 = "atlas.alu_imm"(%s288) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s290 = "atlas.vstore"(%s289) {src = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s291 = "atlas.delay"(%s290) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s292 = "atlas.vli"(%s291) {mode = "all", dst = 34 : i32, immediate = 15929 : i32} : (!atlas.state) -> !atlas.state
  %s293 = "atlas.delay"(%s292) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s294 = "atlas.vli"(%s293) {mode = "all", dst = 46 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s295 = "atlas.delay"(%s294) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s296 = "atlas.upper"(%s295) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s297 = "atlas.alu_imm"(%s296) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s298 = "atlas.vload"(%s297) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s299 = "atlas.delay"(%s298) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s300 = "atlas.upper"(%s299) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s301 = "atlas.alu_imm"(%s300) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s302 = "atlas.vload"(%s301) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s303 = "atlas.delay"(%s302) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s304 = "atlas.vpu_binary"(%s303) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s305 = "atlas.delay"(%s304) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s306 = "atlas.vpu_binary"(%s305) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s307 = "atlas.delay"(%s306) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s308 = "atlas.vpu_unary"(%s307) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s309 = "atlas.delay"(%s308) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s310 = "atlas.vpu_reduce"(%s309) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s311 = "atlas.delay"(%s310) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s312 = "atlas.vpu_binary"(%s311) {kind = "add", dst = 48 : i32, lhs = 44 : i32, rhs = 46 : i32} : (!atlas.state) -> !atlas.state
  %s313 = "atlas.delay"(%s312) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s314 = "atlas.upper"(%s313) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s315 = "atlas.vstore"(%s314) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s316 = "atlas.delay"(%s315) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s317 = "atlas.upper"(%s316) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s318 = "atlas.alu_imm"(%s317) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s319 = "atlas.vstore"(%s318) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s320 = "atlas.delay"(%s319) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s321 = "atlas.upper"(%s320) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s322 = "atlas.alu_imm"(%s321) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s323 = "atlas.vload"(%s322) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s324 = "atlas.delay"(%s323) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s325 = "atlas.upper"(%s324) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s326 = "atlas.alu_imm"(%s325) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s327 = "atlas.vload"(%s326) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s328 = "atlas.delay"(%s327) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s329 = "atlas.vpu_binary"(%s328) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s330 = "atlas.delay"(%s329) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s331 = "atlas.vpu_binary"(%s330) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s332 = "atlas.delay"(%s331) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s333 = "atlas.vpu_unary"(%s332) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s334 = "atlas.delay"(%s333) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s335 = "atlas.vpu_reduce"(%s334) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s336 = "atlas.delay"(%s335) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s337 = "atlas.vpu_binary"(%s336) {kind = "add", dst = 48 : i32, lhs = 48 : i32, rhs = 44 : i32} : (!atlas.state) -> !atlas.state
  %s338 = "atlas.delay"(%s337) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s339 = "atlas.upper"(%s338) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s340 = "atlas.alu_imm"(%s339) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s341 = "atlas.vstore"(%s340) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s342 = "atlas.delay"(%s341) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s343 = "atlas.upper"(%s342) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s344 = "atlas.alu_imm"(%s343) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s345 = "atlas.vstore"(%s344) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s346 = "atlas.delay"(%s345) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s347 = "atlas.upper"(%s346) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s348 = "atlas.alu_imm"(%s347) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s349 = "atlas.vload"(%s348) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s350 = "atlas.delay"(%s349) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s351 = "atlas.upper"(%s350) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s352 = "atlas.alu_imm"(%s351) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s353 = "atlas.vload"(%s352) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s354 = "atlas.delay"(%s353) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s355 = "atlas.vpu_binary"(%s354) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s356 = "atlas.delay"(%s355) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s357 = "atlas.vpu_binary"(%s356) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s358 = "atlas.delay"(%s357) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s359 = "atlas.vpu_unary"(%s358) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s360 = "atlas.delay"(%s359) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s361 = "atlas.vpu_reduce"(%s360) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s362 = "atlas.delay"(%s361) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s363 = "atlas.vpu_binary"(%s362) {kind = "add", dst = 48 : i32, lhs = 48 : i32, rhs = 44 : i32} : (!atlas.state) -> !atlas.state
  %s364 = "atlas.delay"(%s363) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s365 = "atlas.upper"(%s364) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s366 = "atlas.alu_imm"(%s365) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s367 = "atlas.vstore"(%s366) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s368 = "atlas.delay"(%s367) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s369 = "atlas.upper"(%s368) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s370 = "atlas.alu_imm"(%s369) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s371 = "atlas.vstore"(%s370) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s372 = "atlas.delay"(%s371) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s373 = "atlas.upper"(%s372) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s374 = "atlas.alu_imm"(%s373) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s375 = "atlas.vload"(%s374) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s376 = "atlas.delay"(%s375) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s377 = "atlas.upper"(%s376) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s378 = "atlas.alu_imm"(%s377) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s379 = "atlas.vload"(%s378) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s380 = "atlas.delay"(%s379) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s381 = "atlas.vpu_binary"(%s380) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s382 = "atlas.delay"(%s381) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s383 = "atlas.vpu_binary"(%s382) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s384 = "atlas.delay"(%s383) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s385 = "atlas.vpu_unary"(%s384) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s386 = "atlas.delay"(%s385) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s387 = "atlas.vpu_reduce"(%s386) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s388 = "atlas.delay"(%s387) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s389 = "atlas.vpu_binary"(%s388) {kind = "add", dst = 48 : i32, lhs = 48 : i32, rhs = 44 : i32} : (!atlas.state) -> !atlas.state
  %s390 = "atlas.delay"(%s389) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s391 = "atlas.upper"(%s390) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s392 = "atlas.alu_imm"(%s391) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s393 = "atlas.vstore"(%s392) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s394 = "atlas.delay"(%s393) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s395 = "atlas.upper"(%s394) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s396 = "atlas.alu_imm"(%s395) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s397 = "atlas.vstore"(%s396) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s398 = "atlas.delay"(%s397) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s399 = "atlas.upper"(%s398) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s400 = "atlas.alu_imm"(%s399) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s401 = "atlas.vload"(%s400) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s402 = "atlas.delay"(%s401) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s403 = "atlas.upper"(%s402) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s404 = "atlas.alu_imm"(%s403) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s405 = "atlas.vload"(%s404) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s406 = "atlas.delay"(%s405) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s407 = "atlas.vpu_binary"(%s406) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s408 = "atlas.delay"(%s407) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s409 = "atlas.vpu_binary"(%s408) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s410 = "atlas.delay"(%s409) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s411 = "atlas.vpu_unary"(%s410) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s412 = "atlas.delay"(%s411) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s413 = "atlas.vpu_reduce"(%s412) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s414 = "atlas.delay"(%s413) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s415 = "atlas.vpu_binary"(%s414) {kind = "add", dst = 48 : i32, lhs = 48 : i32, rhs = 44 : i32} : (!atlas.state) -> !atlas.state
  %s416 = "atlas.delay"(%s415) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s417 = "atlas.upper"(%s416) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s418 = "atlas.alu_imm"(%s417) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s419 = "atlas.vstore"(%s418) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s420 = "atlas.delay"(%s419) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s421 = "atlas.upper"(%s420) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s422 = "atlas.alu_imm"(%s421) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s423 = "atlas.vstore"(%s422) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s424 = "atlas.delay"(%s423) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s425 = "atlas.upper"(%s424) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s426 = "atlas.alu_imm"(%s425) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s427 = "atlas.vload"(%s426) {dst = 20 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s428 = "atlas.delay"(%s427) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s429 = "atlas.upper"(%s428) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s430 = "atlas.alu_imm"(%s429) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s431 = "atlas.vload"(%s430) {dst = 21 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s432 = "atlas.delay"(%s431) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s433 = "atlas.vpu_binary"(%s432) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s434 = "atlas.delay"(%s433) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s435 = "atlas.vpu_binary"(%s434) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s436 = "atlas.delay"(%s435) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s437 = "atlas.vpu_unary"(%s436) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s438 = "atlas.delay"(%s437) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s439 = "atlas.vpu_reduce"(%s438) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s440 = "atlas.delay"(%s439) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s441 = "atlas.vpu_binary"(%s440) {kind = "add", dst = 48 : i32, lhs = 48 : i32, rhs = 44 : i32} : (!atlas.state) -> !atlas.state
  %s442 = "atlas.delay"(%s441) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s443 = "atlas.upper"(%s442) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s444 = "atlas.alu_imm"(%s443) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s445 = "atlas.vstore"(%s444) {src = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s446 = "atlas.delay"(%s445) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s447 = "atlas.upper"(%s446) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s448 = "atlas.alu_imm"(%s447) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s449 = "atlas.vstore"(%s448) {src = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s450 = "atlas.delay"(%s449) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s451 = "atlas.vpu_unary"(%s450) {kind = "recip", dst = 50 : i32, src = 48 : i32} : (!atlas.state) -> !atlas.state
  %s452 = "atlas.delay"(%s451) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s453 = "atlas.scalar_load"(%s452) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 117 : i32} : (!atlas.state) -> !atlas.state
  %s454 = "atlas.upper"(%s453) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s455 = "atlas.vload"(%s454) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s456 = "atlas.delay"(%s455) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s457 = "atlas.upper"(%s456) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s458 = "atlas.alu_imm"(%s457) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s459 = "atlas.vload"(%s458) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s460 = "atlas.delay"(%s459) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s461 = "atlas.vpu_binary"(%s460) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s462 = "atlas.delay"(%s461) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s463 = "atlas.vpu_pack"(%s462) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s464 = "atlas.delay"(%s463) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s465 = "atlas.upper"(%s464) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s466 = "atlas.alu_imm"(%s465) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s467 = "atlas.vstore"(%s466) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s468 = "atlas.delay"(%s467) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s469 = "atlas.upper"(%s468) {kind = "lui", dst = 10 : i32, immediate = 15 : i32} : (!atlas.state) -> !atlas.state
  %s470 = "atlas.upper"(%s469) {kind = "lui", dst = 11 : i32, immediate = 15 : i32} : (!atlas.state) -> !atlas.state
  %s471 = "atlas.alu_imm"(%s470) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s472 = "atlas.upper"(%s471) {kind = "lui", dst = 12 : i32, immediate = 17 : i32} : (!atlas.state) -> !atlas.state
  %s473 = "atlas.alu_imm"(%s472) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s474 = "atlas.alu_imm"(%s473) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s475 = "atlas.alu_imm"(%s474) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s476 = "atlas.scalar_load"(%s475) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s477 = "atlas.delay"(%s476) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s478 = "atlas.scalar_store"(%s477) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s479 = "atlas.scalar_load"(%s478) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s480 = "atlas.delay"(%s479) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s481 = "atlas.scalar_store"(%s480) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s482 = "atlas.scalar_load"(%s481) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s483 = "atlas.delay"(%s482) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s484 = "atlas.scalar_store"(%s483) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s485 = "atlas.scalar_load"(%s484) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s486 = "atlas.delay"(%s485) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s487 = "atlas.scalar_store"(%s486) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s488 = "atlas.scalar_load"(%s487) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s489 = "atlas.delay"(%s488) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s490 = "atlas.scalar_store"(%s489) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s491 = "atlas.scalar_load"(%s490) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s492 = "atlas.delay"(%s491) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s493 = "atlas.scalar_store"(%s492) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s494 = "atlas.scalar_load"(%s493) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s495 = "atlas.delay"(%s494) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s496 = "atlas.scalar_store"(%s495) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s497 = "atlas.scalar_load"(%s496) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s498 = "atlas.delay"(%s497) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s499 = "atlas.scalar_store"(%s498) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s500 = "atlas.alu_imm"(%s499) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s501 = "atlas.alu_imm"(%s500) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s502 = "atlas.alu_imm"(%s501) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s503 = "atlas.alu_imm"(%s502) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s504 = "atlas.branch"(%s503) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s505 = "atlas.alu_imm"(%s504) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s506 = "atlas.delay"(%s505) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s507 = "atlas.upper"(%s506) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s508 = "atlas.alu_imm"(%s507) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s509 = "atlas.vload"(%s508) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s510 = "atlas.delay"(%s509) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s511 = "atlas.upper"(%s510) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s512 = "atlas.alu_imm"(%s511) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s513 = "atlas.vload"(%s512) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s514 = "atlas.delay"(%s513) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s515 = "atlas.mxu_push"(%s514) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s516 = "atlas.delay"(%s515) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s517 = "atlas.mxu_matmul"(%s516) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s518 = "atlas.delay"(%s517) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s519 = "atlas.upper"(%s518) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s520 = "atlas.alu_imm"(%s519) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s521 = "atlas.vload"(%s520) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s522 = "atlas.delay"(%s521) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s523 = "atlas.upper"(%s522) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s524 = "atlas.alu_imm"(%s523) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s525 = "atlas.vload"(%s524) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s526 = "atlas.delay"(%s525) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s527 = "atlas.vpu_binary"(%s526) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s528 = "atlas.delay"(%s527) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s529 = "atlas.vpu_pack"(%s528) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s530 = "atlas.delay"(%s529) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s531 = "atlas.upper"(%s530) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s532 = "atlas.alu_imm"(%s531) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s533 = "atlas.vstore"(%s532) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s534 = "atlas.delay"(%s533) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s535 = "atlas.upper"(%s534) {kind = "lui", dst = 10 : i32, immediate = 15 : i32} : (!atlas.state) -> !atlas.state
  %s536 = "atlas.alu_imm"(%s535) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s537 = "atlas.upper"(%s536) {kind = "lui", dst = 11 : i32, immediate = 15 : i32} : (!atlas.state) -> !atlas.state
  %s538 = "atlas.alu_imm"(%s537) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s539 = "atlas.upper"(%s538) {kind = "lui", dst = 12 : i32, immediate = 17 : i32} : (!atlas.state) -> !atlas.state
  %s540 = "atlas.alu_imm"(%s539) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s541 = "atlas.alu_imm"(%s540) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s542 = "atlas.alu_imm"(%s541) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s543 = "atlas.scalar_load"(%s542) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s544 = "atlas.delay"(%s543) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s545 = "atlas.scalar_store"(%s544) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s546 = "atlas.scalar_load"(%s545) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s547 = "atlas.delay"(%s546) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s548 = "atlas.scalar_store"(%s547) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s549 = "atlas.scalar_load"(%s548) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s550 = "atlas.delay"(%s549) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s551 = "atlas.scalar_store"(%s550) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s552 = "atlas.scalar_load"(%s551) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s553 = "atlas.delay"(%s552) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s554 = "atlas.scalar_store"(%s553) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s555 = "atlas.scalar_load"(%s554) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s556 = "atlas.delay"(%s555) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s557 = "atlas.scalar_store"(%s556) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s558 = "atlas.scalar_load"(%s557) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s559 = "atlas.delay"(%s558) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s560 = "atlas.scalar_store"(%s559) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s561 = "atlas.scalar_load"(%s560) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s562 = "atlas.delay"(%s561) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s563 = "atlas.scalar_store"(%s562) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s564 = "atlas.scalar_load"(%s563) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s565 = "atlas.delay"(%s564) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s566 = "atlas.scalar_store"(%s565) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s567 = "atlas.alu_imm"(%s566) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s568 = "atlas.alu_imm"(%s567) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s569 = "atlas.alu_imm"(%s568) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s570 = "atlas.alu_imm"(%s569) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s571 = "atlas.branch"(%s570) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s572 = "atlas.alu_imm"(%s571) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s573 = "atlas.delay"(%s572) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s574 = "atlas.upper"(%s573) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s575 = "atlas.alu_imm"(%s574) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s576 = "atlas.vload"(%s575) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s577 = "atlas.delay"(%s576) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s578 = "atlas.upper"(%s577) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s579 = "atlas.alu_imm"(%s578) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s580 = "atlas.vload"(%s579) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s581 = "atlas.delay"(%s580) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s582 = "atlas.mxu_push"(%s581) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s583 = "atlas.delay"(%s582) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s584 = "atlas.mxu_matmul"(%s583) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s585 = "atlas.delay"(%s584) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s586 = "atlas.upper"(%s585) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s587 = "atlas.alu_imm"(%s586) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s588 = "atlas.vload"(%s587) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s589 = "atlas.delay"(%s588) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s590 = "atlas.upper"(%s589) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s591 = "atlas.alu_imm"(%s590) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s592 = "atlas.vload"(%s591) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s593 = "atlas.delay"(%s592) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s594 = "atlas.vpu_binary"(%s593) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s595 = "atlas.delay"(%s594) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s596 = "atlas.vpu_pack"(%s595) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s597 = "atlas.delay"(%s596) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s598 = "atlas.upper"(%s597) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s599 = "atlas.alu_imm"(%s598) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s600 = "atlas.vstore"(%s599) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s601 = "atlas.delay"(%s600) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s602 = "atlas.upper"(%s601) {kind = "lui", dst = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s603 = "atlas.alu_imm"(%s602) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s604 = "atlas.upper"(%s603) {kind = "lui", dst = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s605 = "atlas.alu_imm"(%s604) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s606 = "atlas.upper"(%s605) {kind = "lui", dst = 12 : i32, immediate = 17 : i32} : (!atlas.state) -> !atlas.state
  %s607 = "atlas.alu_imm"(%s606) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s608 = "atlas.alu_imm"(%s607) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s609 = "atlas.scalar_load"(%s608) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s610 = "atlas.delay"(%s609) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s611 = "atlas.scalar_store"(%s610) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s612 = "atlas.scalar_load"(%s611) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s613 = "atlas.delay"(%s612) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s614 = "atlas.scalar_store"(%s613) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s615 = "atlas.scalar_load"(%s614) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s616 = "atlas.delay"(%s615) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s617 = "atlas.scalar_store"(%s616) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s618 = "atlas.scalar_load"(%s617) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s619 = "atlas.delay"(%s618) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s620 = "atlas.scalar_store"(%s619) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s621 = "atlas.scalar_load"(%s620) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s622 = "atlas.delay"(%s621) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s623 = "atlas.scalar_store"(%s622) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s624 = "atlas.scalar_load"(%s623) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s625 = "atlas.delay"(%s624) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s626 = "atlas.scalar_store"(%s625) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s627 = "atlas.scalar_load"(%s626) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s628 = "atlas.delay"(%s627) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s629 = "atlas.scalar_store"(%s628) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s630 = "atlas.scalar_load"(%s629) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s631 = "atlas.delay"(%s630) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s632 = "atlas.scalar_store"(%s631) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s633 = "atlas.alu_imm"(%s632) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s634 = "atlas.alu_imm"(%s633) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s635 = "atlas.alu_imm"(%s634) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s636 = "atlas.alu_imm"(%s635) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s637 = "atlas.branch"(%s636) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s638 = "atlas.alu_imm"(%s637) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s639 = "atlas.delay"(%s638) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s640 = "atlas.upper"(%s639) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s641 = "atlas.alu_imm"(%s640) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s642 = "atlas.vload"(%s641) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s643 = "atlas.delay"(%s642) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s644 = "atlas.upper"(%s643) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s645 = "atlas.alu_imm"(%s644) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s646 = "atlas.vload"(%s645) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s647 = "atlas.delay"(%s646) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s648 = "atlas.mxu_push"(%s647) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s649 = "atlas.delay"(%s648) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s650 = "atlas.mxu_matmul"(%s649) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s651 = "atlas.delay"(%s650) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s652 = "atlas.upper"(%s651) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s653 = "atlas.alu_imm"(%s652) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s654 = "atlas.vload"(%s653) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s655 = "atlas.delay"(%s654) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s656 = "atlas.upper"(%s655) {kind = "lui", dst = 6 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s657 = "atlas.alu_imm"(%s656) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s658 = "atlas.vload"(%s657) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s659 = "atlas.delay"(%s658) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s660 = "atlas.vpu_binary"(%s659) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s661 = "atlas.delay"(%s660) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s662 = "atlas.vpu_pack"(%s661) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s663 = "atlas.delay"(%s662) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s664 = "atlas.upper"(%s663) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s665 = "atlas.alu_imm"(%s664) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s666 = "atlas.vstore"(%s665) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s667 = "atlas.delay"(%s666) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s668 = "atlas.upper"(%s667) {kind = "lui", dst = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s669 = "atlas.alu_imm"(%s668) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s670 = "atlas.upper"(%s669) {kind = "lui", dst = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s671 = "atlas.alu_imm"(%s670) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s672 = "atlas.upper"(%s671) {kind = "lui", dst = 12 : i32, immediate = 17 : i32} : (!atlas.state) -> !atlas.state
  %s673 = "atlas.alu_imm"(%s672) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s674 = "atlas.alu_imm"(%s673) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s675 = "atlas.alu_imm"(%s674) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s676 = "atlas.scalar_load"(%s675) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s677 = "atlas.delay"(%s676) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s678 = "atlas.scalar_store"(%s677) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s679 = "atlas.scalar_load"(%s678) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s680 = "atlas.delay"(%s679) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s681 = "atlas.scalar_store"(%s680) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s682 = "atlas.scalar_load"(%s681) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s683 = "atlas.delay"(%s682) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s684 = "atlas.scalar_store"(%s683) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s685 = "atlas.scalar_load"(%s684) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s686 = "atlas.delay"(%s685) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s687 = "atlas.scalar_store"(%s686) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s688 = "atlas.scalar_load"(%s687) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s689 = "atlas.delay"(%s688) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s690 = "atlas.scalar_store"(%s689) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s691 = "atlas.scalar_load"(%s690) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s692 = "atlas.delay"(%s691) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s693 = "atlas.scalar_store"(%s692) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s694 = "atlas.scalar_load"(%s693) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s695 = "atlas.delay"(%s694) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s696 = "atlas.scalar_store"(%s695) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s697 = "atlas.scalar_load"(%s696) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s698 = "atlas.delay"(%s697) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s699 = "atlas.scalar_store"(%s698) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s700 = "atlas.alu_imm"(%s699) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s701 = "atlas.alu_imm"(%s700) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s702 = "atlas.alu_imm"(%s701) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s703 = "atlas.alu_imm"(%s702) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s704 = "atlas.branch"(%s703) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s705 = "atlas.alu_imm"(%s704) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s706 = "atlas.delay"(%s705) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s707 = "atlas.upper"(%s706) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s708 = "atlas.alu_imm"(%s707) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s709 = "atlas.vload"(%s708) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s710 = "atlas.delay"(%s709) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s711 = "atlas.upper"(%s710) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s712 = "atlas.alu_imm"(%s711) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s713 = "atlas.vload"(%s712) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s714 = "atlas.delay"(%s713) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s715 = "atlas.mxu_push"(%s714) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s716 = "atlas.delay"(%s715) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s717 = "atlas.mxu_matmul"(%s716) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s718 = "atlas.delay"(%s717) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s719 = "atlas.upper"(%s718) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s720 = "atlas.alu_imm"(%s719) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s721 = "atlas.vload"(%s720) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s722 = "atlas.delay"(%s721) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s723 = "atlas.upper"(%s722) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s724 = "atlas.alu_imm"(%s723) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s725 = "atlas.vload"(%s724) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s726 = "atlas.delay"(%s725) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s727 = "atlas.vpu_binary"(%s726) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s728 = "atlas.delay"(%s727) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s729 = "atlas.vpu_pack"(%s728) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s730 = "atlas.delay"(%s729) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s731 = "atlas.upper"(%s730) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s732 = "atlas.vstore"(%s731) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s733 = "atlas.delay"(%s732) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s734 = "atlas.upper"(%s733) {kind = "lui", dst = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s735 = "atlas.upper"(%s734) {kind = "lui", dst = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s736 = "atlas.alu_imm"(%s735) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s737 = "atlas.upper"(%s736) {kind = "lui", dst = 12 : i32, immediate = 18 : i32} : (!atlas.state) -> !atlas.state
  %s738 = "atlas.alu_imm"(%s737) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s739 = "atlas.alu_imm"(%s738) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s740 = "atlas.alu_imm"(%s739) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s741 = "atlas.scalar_load"(%s740) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s742 = "atlas.delay"(%s741) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s743 = "atlas.scalar_store"(%s742) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s744 = "atlas.scalar_load"(%s743) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s745 = "atlas.delay"(%s744) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s746 = "atlas.scalar_store"(%s745) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s747 = "atlas.scalar_load"(%s746) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s748 = "atlas.delay"(%s747) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s749 = "atlas.scalar_store"(%s748) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s750 = "atlas.scalar_load"(%s749) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s751 = "atlas.delay"(%s750) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s752 = "atlas.scalar_store"(%s751) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s753 = "atlas.scalar_load"(%s752) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s754 = "atlas.delay"(%s753) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s755 = "atlas.scalar_store"(%s754) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s756 = "atlas.scalar_load"(%s755) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s757 = "atlas.delay"(%s756) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s758 = "atlas.scalar_store"(%s757) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s759 = "atlas.scalar_load"(%s758) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s760 = "atlas.delay"(%s759) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s761 = "atlas.scalar_store"(%s760) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s762 = "atlas.scalar_load"(%s761) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s763 = "atlas.delay"(%s762) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s764 = "atlas.scalar_store"(%s763) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s765 = "atlas.alu_imm"(%s764) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s766 = "atlas.alu_imm"(%s765) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s767 = "atlas.alu_imm"(%s766) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s768 = "atlas.alu_imm"(%s767) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s769 = "atlas.branch"(%s768) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s770 = "atlas.alu_imm"(%s769) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s771 = "atlas.delay"(%s770) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s772 = "atlas.upper"(%s771) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s773 = "atlas.alu_imm"(%s772) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s774 = "atlas.vload"(%s773) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s775 = "atlas.delay"(%s774) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s776 = "atlas.upper"(%s775) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s777 = "atlas.alu_imm"(%s776) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s778 = "atlas.vload"(%s777) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s779 = "atlas.delay"(%s778) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s780 = "atlas.mxu_push"(%s779) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s781 = "atlas.delay"(%s780) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s782 = "atlas.mxu_matmul"(%s781) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s783 = "atlas.delay"(%s782) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s784 = "atlas.upper"(%s783) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s785 = "atlas.alu_imm"(%s784) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s786 = "atlas.vload"(%s785) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s787 = "atlas.delay"(%s786) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s788 = "atlas.upper"(%s787) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s789 = "atlas.alu_imm"(%s788) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s790 = "atlas.vload"(%s789) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s791 = "atlas.delay"(%s790) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s792 = "atlas.vpu_binary"(%s791) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s793 = "atlas.delay"(%s792) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s794 = "atlas.vpu_pack"(%s793) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s795 = "atlas.delay"(%s794) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s796 = "atlas.upper"(%s795) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s797 = "atlas.alu_imm"(%s796) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s798 = "atlas.vstore"(%s797) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s799 = "atlas.delay"(%s798) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s800 = "atlas.upper"(%s799) {kind = "lui", dst = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s801 = "atlas.alu_imm"(%s800) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s802 = "atlas.upper"(%s801) {kind = "lui", dst = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s803 = "atlas.alu_imm"(%s802) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s804 = "atlas.upper"(%s803) {kind = "lui", dst = 12 : i32, immediate = 18 : i32} : (!atlas.state) -> !atlas.state
  %s805 = "atlas.alu_imm"(%s804) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s806 = "atlas.alu_imm"(%s805) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s807 = "atlas.alu_imm"(%s806) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s808 = "atlas.scalar_load"(%s807) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s809 = "atlas.delay"(%s808) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s810 = "atlas.scalar_store"(%s809) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s811 = "atlas.scalar_load"(%s810) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s812 = "atlas.delay"(%s811) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s813 = "atlas.scalar_store"(%s812) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s814 = "atlas.scalar_load"(%s813) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s815 = "atlas.delay"(%s814) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s816 = "atlas.scalar_store"(%s815) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s817 = "atlas.scalar_load"(%s816) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s818 = "atlas.delay"(%s817) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s819 = "atlas.scalar_store"(%s818) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s820 = "atlas.scalar_load"(%s819) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s821 = "atlas.delay"(%s820) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s822 = "atlas.scalar_store"(%s821) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s823 = "atlas.scalar_load"(%s822) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s824 = "atlas.delay"(%s823) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s825 = "atlas.scalar_store"(%s824) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s826 = "atlas.scalar_load"(%s825) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s827 = "atlas.delay"(%s826) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s828 = "atlas.scalar_store"(%s827) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s829 = "atlas.scalar_load"(%s828) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s830 = "atlas.delay"(%s829) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s831 = "atlas.scalar_store"(%s830) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s832 = "atlas.alu_imm"(%s831) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s833 = "atlas.alu_imm"(%s832) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s834 = "atlas.alu_imm"(%s833) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s835 = "atlas.alu_imm"(%s834) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s836 = "atlas.branch"(%s835) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s837 = "atlas.alu_imm"(%s836) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s838 = "atlas.delay"(%s837) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s839 = "atlas.upper"(%s838) {kind = "lui", dst = 6 : i32, immediate = 4 : i32} : (!atlas.state) -> !atlas.state
  %s840 = "atlas.alu_imm"(%s839) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s841 = "atlas.vload"(%s840) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s842 = "atlas.delay"(%s841) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s843 = "atlas.upper"(%s842) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s844 = "atlas.alu_imm"(%s843) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s845 = "atlas.vload"(%s844) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s846 = "atlas.delay"(%s845) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s847 = "atlas.mxu_push"(%s846) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s848 = "atlas.delay"(%s847) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s849 = "atlas.mxu_matmul"(%s848) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s850 = "atlas.delay"(%s849) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s851 = "atlas.mxu_pop"(%s850) {format = "bf16", unit = 1 : i32, dst = 60 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s852 = "atlas.delay"(%s851) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s853 = "atlas.vli"(%s852) {mode = "all", dst = 62 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s854 = "atlas.delay"(%s853) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s855 = "atlas.vpu_binary"(%s854) {kind = "mul", dst = 36 : i32, lhs = 60 : i32, rhs = 62 : i32} : (!atlas.state) -> !atlas.state
  %s856 = "atlas.delay"(%s855) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s857 = "atlas.upper"(%s856) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s858 = "atlas.alu_imm"(%s857) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s859 = "atlas.vstore"(%s858) {src = 36 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s860 = "atlas.delay"(%s859) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s861 = "atlas.upper"(%s860) {kind = "lui", dst = 6 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s862 = "atlas.alu_imm"(%s861) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s863 = "atlas.vstore"(%s862) {src = 37 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s864 = "atlas.delay"(%s863) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s865 = "atlas.csr"(%s864) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s866 = "atlas.csr"(%s865) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s867 = "atlas.alu_reg"(%s866) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s868 = "atlas.alu_reg"(%s867) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s869 = "atlas.csr"(%s868) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s870 = "atlas.csr"(%s869) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s871 = "atlas.trap"(%s870) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
