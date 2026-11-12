// BF16 Q producer, prepacked K/V; device QK->mask->cross-key softmax->PV.
// Q rows 0:32, full K=64, keys 96:160, output columns 0:32.
// This 64-key partial head is not the full 163-key source attention.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 121 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.upper"(%s3) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.vload"(%s5) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.delay"(%s6) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vload"(%s9) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.vpu_pack"(%s11) {direction = "bf16_to_fp8", dst = 42 : i32, src = 40 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.delay"(%s12) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.upper"(%s13) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vstore"(%s15) {src = 42 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.upper"(%s17) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vload"(%s19) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.upper"(%s21) {kind = "lui", dst = 6 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.alu_imm"(%s22) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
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
  %s40 = "atlas.upper"(%s39) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.vload"(%s41) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.mxu_push"(%s43) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.delay"(%s44) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.mxu_matmul"(%s45) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.upper"(%s47) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.alu_imm"(%s48) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.vload"(%s49) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.delay"(%s50) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.mxu_push"(%s51) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.delay"(%s52) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.mxu_matmul"(%s53) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.mxu_pop"(%s55) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.delay"(%s56) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.upper"(%s57) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.alu_imm"(%s58) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.vload"(%s59) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.delay"(%s60) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.mxu_push"(%s61) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.delay"(%s62) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.mxu_matmul"(%s63) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.upper"(%s65) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.alu_imm"(%s66) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.vload"(%s67) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.mxu_push"(%s69) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.mxu_matmul"(%s71) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.mxu_pop"(%s73) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.vli"(%s75) {mode = "all", dst = 34 : i32, immediate = 14720 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.delay"(%s76) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.vpu_binary"(%s77) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.upper"(%s79) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.alu_imm"(%s80) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.vload"(%s81) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.delay"(%s82) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.upper"(%s83) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.alu_imm"(%s84) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.vload"(%s85) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.vpu_binary"(%s87) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.vpu_reduce"(%s89) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vpu_binary"(%s91) {kind = "mul", dst = 18 : i32, lhs = 12 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.upper"(%s93) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.alu_imm"(%s94) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.vload"(%s95) {dst = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.upper"(%s97) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.alu_imm"(%s98) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.vload"(%s99) {dst = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.delay"(%s100) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.vpu_binary"(%s101) {kind = "add", dst = 22 : i32, lhs = 18 : i32, rhs = 14 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.vpu_reduce"(%s103) {kind = "row_max", dst = 26 : i32, src = 22 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.delay"(%s104) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.vpu_binary"(%s105) {kind = "max", dst = 28 : i32, lhs = 24 : i32, rhs = 26 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.delay"(%s106) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.vli"(%s107) {mode = "all", dst = 34 : i32, immediate = 15929 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.delay"(%s108) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.vpu_binary"(%s109) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.delay"(%s110) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vpu_binary"(%s111) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.vpu_unary"(%s113) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.delay"(%s114) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vpu_reduce"(%s115) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.vpu_binary"(%s117) {kind = "sub", dst = 32 : i32, lhs = 22 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.delay"(%s118) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.vpu_binary"(%s119) {kind = "mul", dst = 38 : i32, lhs = 32 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.delay"(%s120) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.vpu_unary"(%s121) {kind = "exp2", dst = 42 : i32, src = 38 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.delay"(%s122) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.vpu_reduce"(%s123) {kind = "row_sum", dst = 46 : i32, src = 42 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.delay"(%s124) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.vpu_binary"(%s125) {kind = "add", dst = 48 : i32, lhs = 44 : i32, rhs = 46 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.delay"(%s126) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.vpu_unary"(%s127) {kind = "recip", dst = 50 : i32, src = 48 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.delay"(%s128) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.scalar_load"(%s129) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 117 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.vpu_binary"(%s130) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.delay"(%s131) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.vpu_pack"(%s132) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.delay"(%s133) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.upper"(%s134) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.alu_imm"(%s135) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.vstore"(%s136) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.delay"(%s137) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.vpu_binary"(%s138) {kind = "mul", dst = 54 : i32, lhs = 42 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.delay"(%s139) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.vpu_pack"(%s140) {direction = "bf16_to_fp8", dst = 58 : i32, src = 54 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.delay"(%s141) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.upper"(%s142) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.alu_imm"(%s143) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.vstore"(%s144) {src = 58 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.delay"(%s145) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.upper"(%s146) {kind = "lui", dst = 10 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.alu_imm"(%s147) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.upper"(%s148) {kind = "lui", dst = 11 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.alu_imm"(%s149) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.upper"(%s150) {kind = "lui", dst = 12 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.alu_imm"(%s151) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.alu_imm"(%s152) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.scalar_load"(%s153) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.delay"(%s154) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.scalar_store"(%s155) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.scalar_load"(%s156) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.delay"(%s157) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.scalar_store"(%s158) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.scalar_load"(%s159) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.delay"(%s160) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.scalar_store"(%s161) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.scalar_load"(%s162) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.delay"(%s163) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.scalar_store"(%s164) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.scalar_load"(%s165) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.delay"(%s166) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.scalar_store"(%s167) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.scalar_load"(%s168) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.delay"(%s169) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.scalar_store"(%s170) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.scalar_load"(%s171) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.delay"(%s172) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.scalar_store"(%s173) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.scalar_load"(%s174) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.delay"(%s175) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.scalar_store"(%s176) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.alu_imm"(%s177) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.alu_imm"(%s178) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.alu_imm"(%s179) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.alu_imm"(%s180) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.branch"(%s181) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.alu_imm"(%s182) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.delay"(%s183) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.upper"(%s184) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.alu_imm"(%s185) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.vload"(%s186) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.delay"(%s187) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.upper"(%s188) {kind = "lui", dst = 10 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.alu_imm"(%s189) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.upper"(%s190) {kind = "lui", dst = 11 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.alu_imm"(%s191) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.upper"(%s192) {kind = "lui", dst = 12 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.alu_imm"(%s193) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.alu_imm"(%s194) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.alu_imm"(%s195) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.scalar_load"(%s196) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.delay"(%s197) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.scalar_store"(%s198) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.scalar_load"(%s199) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.delay"(%s200) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.scalar_store"(%s201) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.scalar_load"(%s202) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.delay"(%s203) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.scalar_store"(%s204) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.scalar_load"(%s205) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.delay"(%s206) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.scalar_store"(%s207) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.scalar_load"(%s208) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.delay"(%s209) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.scalar_store"(%s210) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.scalar_load"(%s211) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.delay"(%s212) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.scalar_store"(%s213) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.scalar_load"(%s214) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.delay"(%s215) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.scalar_store"(%s216) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.scalar_load"(%s217) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.delay"(%s218) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.scalar_store"(%s219) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.alu_imm"(%s220) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.alu_imm"(%s221) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.alu_imm"(%s222) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.alu_imm"(%s223) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.branch"(%s224) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.alu_imm"(%s225) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.upper"(%s227) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.alu_imm"(%s228) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.vload"(%s229) {dst = 58 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.upper"(%s231) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.alu_imm"(%s232) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.vload"(%s233) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.delay"(%s234) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.mxu_push"(%s235) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.delay"(%s236) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.mxu_matmul"(%s237) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s239 = "atlas.delay"(%s238) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s240 = "atlas.upper"(%s239) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s241 = "atlas.alu_imm"(%s240) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s242 = "atlas.vload"(%s241) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s243 = "atlas.delay"(%s242) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s244 = "atlas.mxu_push"(%s243) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s245 = "atlas.delay"(%s244) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s246 = "atlas.mxu_matmul"(%s245) {unit = 1 : i32, src = 58 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s247 = "atlas.delay"(%s246) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s248 = "atlas.mxu_pop"(%s247) {format = "bf16", unit = 1 : i32, dst = 60 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s249 = "atlas.delay"(%s248) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s250 = "atlas.vli"(%s249) {mode = "all", dst = 62 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s251 = "atlas.delay"(%s250) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s252 = "atlas.vpu_binary"(%s251) {kind = "mul", dst = 36 : i32, lhs = 60 : i32, rhs = 62 : i32} : (!atlas.state) -> !atlas.state
  %s253 = "atlas.delay"(%s252) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s254 = "atlas.upper"(%s253) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s255 = "atlas.vstore"(%s254) {src = 36 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s256 = "atlas.delay"(%s255) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s257 = "atlas.upper"(%s256) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s258 = "atlas.alu_imm"(%s257) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s259 = "atlas.vstore"(%s258) {src = 37 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s260 = "atlas.delay"(%s259) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s261 = "atlas.csr"(%s260) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s262 = "atlas.csr"(%s261) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s263 = "atlas.alu_reg"(%s262) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s264 = "atlas.alu_reg"(%s263) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s265 = "atlas.csr"(%s264) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s266 = "atlas.csr"(%s265) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s267 = "atlas.trap"(%s266) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
