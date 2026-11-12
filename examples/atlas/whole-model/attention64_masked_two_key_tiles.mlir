// Prepacked Q/K/V fixture input; device QK->mask->cross-key softmax->PV.
// Q rows 0:32, full K=64, keys 96:160, output columns 0:32.
// This 64-key partial head is not the full 163-key source attention.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.upper"(%s2) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.alu_imm"(%s3) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.vload"(%s4) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.delay"(%s5) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.upper"(%s6) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.alu_imm"(%s7) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.vload"(%s8) {dst = 2 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.upper"(%s10) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.alu_imm"(%s11) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.vload"(%s12) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.mxu_push"(%s14) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.delay"(%s15) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.mxu_matmul"(%s16) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.upper"(%s18) {kind = "lui", dst = 6 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.alu_imm"(%s19) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.vload"(%s20) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.mxu_push"(%s22) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.mxu_matmul"(%s24) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.delay"(%s25) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.mxu_pop"(%s26) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.upper"(%s28) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.alu_imm"(%s29) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.vload"(%s30) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.delay"(%s31) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.mxu_push"(%s32) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.mxu_matmul"(%s34) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.upper"(%s36) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_imm"(%s37) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vload"(%s38) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.mxu_push"(%s40) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.delay"(%s41) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.mxu_matmul"(%s42) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.delay"(%s43) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.mxu_pop"(%s44) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.delay"(%s45) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.vli"(%s46) {mode = "all", dst = 34 : i32, immediate = 14720 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.vpu_binary"(%s48) {kind = "mul", dst = 16 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.delay"(%s49) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.upper"(%s50) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_imm"(%s51) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.vload"(%s52) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.delay"(%s53) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.upper"(%s54) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.alu_imm"(%s55) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -768 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.vload"(%s56) {dst = 11 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.delay"(%s57) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.vpu_binary"(%s58) {kind = "add", dst = 20 : i32, lhs = 16 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.delay"(%s59) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.vpu_reduce"(%s60) {kind = "row_max", dst = 24 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.delay"(%s61) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.vpu_binary"(%s62) {kind = "mul", dst = 18 : i32, lhs = 12 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.delay"(%s63) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.upper"(%s64) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.alu_imm"(%s65) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.vload"(%s66) {dst = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.delay"(%s67) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.upper"(%s68) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.alu_imm"(%s69) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -256 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.vload"(%s70) {dst = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.delay"(%s71) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.vpu_binary"(%s72) {kind = "add", dst = 22 : i32, lhs = 18 : i32, rhs = 14 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.delay"(%s73) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.vpu_reduce"(%s74) {kind = "row_max", dst = 26 : i32, src = 22 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.delay"(%s75) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.vpu_binary"(%s76) {kind = "max", dst = 28 : i32, lhs = 24 : i32, rhs = 26 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.delay"(%s77) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.vli"(%s78) {mode = "all", dst = 34 : i32, immediate = 15929 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.delay"(%s79) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.vpu_binary"(%s80) {kind = "sub", dst = 30 : i32, lhs = 20 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.delay"(%s81) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.vpu_binary"(%s82) {kind = "mul", dst = 36 : i32, lhs = 30 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.delay"(%s83) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.vpu_unary"(%s84) {kind = "exp2", dst = 40 : i32, src = 36 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.delay"(%s85) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.vpu_reduce"(%s86) {kind = "row_sum", dst = 44 : i32, src = 40 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.delay"(%s87) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.vpu_binary"(%s88) {kind = "sub", dst = 32 : i32, lhs = 22 : i32, rhs = 28 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.delay"(%s89) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.vpu_binary"(%s90) {kind = "mul", dst = 38 : i32, lhs = 32 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.delay"(%s91) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.vpu_unary"(%s92) {kind = "exp2", dst = 42 : i32, src = 38 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.delay"(%s93) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.vpu_reduce"(%s94) {kind = "row_sum", dst = 46 : i32, src = 42 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.delay"(%s95) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.vpu_binary"(%s96) {kind = "add", dst = 48 : i32, lhs = 44 : i32, rhs = 46 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.delay"(%s97) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.vpu_unary"(%s98) {kind = "recip", dst = 50 : i32, src = 48 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.delay"(%s99) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.scalar_load"(%s100) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 117 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.vpu_binary"(%s101) {kind = "mul", dst = 52 : i32, lhs = 40 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.delay"(%s102) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.vpu_pack"(%s103) {direction = "bf16_to_fp8", dst = 56 : i32, src = 52 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.delay"(%s104) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.upper"(%s105) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.alu_imm"(%s106) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.vstore"(%s107) {src = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.delay"(%s108) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.vpu_binary"(%s109) {kind = "mul", dst = 54 : i32, lhs = 42 : i32, rhs = 50 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.delay"(%s110) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vpu_pack"(%s111) {direction = "bf16_to_fp8", dst = 58 : i32, src = 54 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.upper"(%s113) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.alu_imm"(%s114) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vstore"(%s115) {src = 58 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.upper"(%s117) {kind = "lui", dst = 10 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.alu_imm"(%s118) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.upper"(%s119) {kind = "lui", dst = 11 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.alu_imm"(%s120) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.upper"(%s121) {kind = "lui", dst = 12 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.alu_imm"(%s122) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.alu_imm"(%s123) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s125 = "atlas.scalar_load"(%s124) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s126 = "atlas.delay"(%s125) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s127 = "atlas.scalar_store"(%s126) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s128 = "atlas.scalar_load"(%s127) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s129 = "atlas.delay"(%s128) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s130 = "atlas.scalar_store"(%s129) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s131 = "atlas.scalar_load"(%s130) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s132 = "atlas.delay"(%s131) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s133 = "atlas.scalar_store"(%s132) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s134 = "atlas.scalar_load"(%s133) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s135 = "atlas.delay"(%s134) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s136 = "atlas.scalar_store"(%s135) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s137 = "atlas.scalar_load"(%s136) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s138 = "atlas.delay"(%s137) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s139 = "atlas.scalar_store"(%s138) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s140 = "atlas.scalar_load"(%s139) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s141 = "atlas.delay"(%s140) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s142 = "atlas.scalar_store"(%s141) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s143 = "atlas.scalar_load"(%s142) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s144 = "atlas.delay"(%s143) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s145 = "atlas.scalar_store"(%s144) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s146 = "atlas.scalar_load"(%s145) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s147 = "atlas.delay"(%s146) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s148 = "atlas.scalar_store"(%s147) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s149 = "atlas.alu_imm"(%s148) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s150 = "atlas.alu_imm"(%s149) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s151 = "atlas.alu_imm"(%s150) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s152 = "atlas.alu_imm"(%s151) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s153 = "atlas.branch"(%s152) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s154 = "atlas.alu_imm"(%s153) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s155 = "atlas.delay"(%s154) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s156 = "atlas.upper"(%s155) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s157 = "atlas.alu_imm"(%s156) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s158 = "atlas.vload"(%s157) {dst = 56 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s159 = "atlas.delay"(%s158) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s160 = "atlas.upper"(%s159) {kind = "lui", dst = 10 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s161 = "atlas.alu_imm"(%s160) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s162 = "atlas.upper"(%s161) {kind = "lui", dst = 11 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s163 = "atlas.alu_imm"(%s162) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = -512 : i32} : (!atlas.state) -> !atlas.state
  %s164 = "atlas.upper"(%s163) {kind = "lui", dst = 12 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s165 = "atlas.alu_imm"(%s164) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s166 = "atlas.alu_imm"(%s165) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s167 = "atlas.alu_imm"(%s166) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s168 = "atlas.scalar_load"(%s167) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s169 = "atlas.delay"(%s168) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s170 = "atlas.scalar_store"(%s169) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s171 = "atlas.scalar_load"(%s170) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s172 = "atlas.delay"(%s171) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s173 = "atlas.scalar_store"(%s172) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s174 = "atlas.scalar_load"(%s173) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s175 = "atlas.delay"(%s174) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s176 = "atlas.scalar_store"(%s175) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s177 = "atlas.scalar_load"(%s176) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s178 = "atlas.delay"(%s177) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s179 = "atlas.scalar_store"(%s178) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s180 = "atlas.scalar_load"(%s179) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s181 = "atlas.delay"(%s180) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s182 = "atlas.scalar_store"(%s181) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s183 = "atlas.scalar_load"(%s182) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s184 = "atlas.delay"(%s183) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s185 = "atlas.scalar_store"(%s184) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s186 = "atlas.scalar_load"(%s185) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s187 = "atlas.delay"(%s186) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s188 = "atlas.scalar_store"(%s187) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s189 = "atlas.scalar_load"(%s188) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s190 = "atlas.delay"(%s189) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s191 = "atlas.scalar_store"(%s190) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s192 = "atlas.alu_imm"(%s191) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s193 = "atlas.alu_imm"(%s192) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s194 = "atlas.alu_imm"(%s193) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s195 = "atlas.alu_imm"(%s194) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s196 = "atlas.branch"(%s195) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s197 = "atlas.alu_imm"(%s196) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s198 = "atlas.delay"(%s197) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s199 = "atlas.upper"(%s198) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s200 = "atlas.alu_imm"(%s199) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s201 = "atlas.vload"(%s200) {dst = 58 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s202 = "atlas.delay"(%s201) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s203 = "atlas.upper"(%s202) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s204 = "atlas.alu_imm"(%s203) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s205 = "atlas.vload"(%s204) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s206 = "atlas.delay"(%s205) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s207 = "atlas.mxu_push"(%s206) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s208 = "atlas.delay"(%s207) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s209 = "atlas.mxu_matmul"(%s208) {unit = 1 : i32, src = 56 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s210 = "atlas.delay"(%s209) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s211 = "atlas.upper"(%s210) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s212 = "atlas.alu_imm"(%s211) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s213 = "atlas.vload"(%s212) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s214 = "atlas.delay"(%s213) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s215 = "atlas.mxu_push"(%s214) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s216 = "atlas.delay"(%s215) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s217 = "atlas.mxu_matmul"(%s216) {unit = 1 : i32, src = 58 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s218 = "atlas.delay"(%s217) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s219 = "atlas.mxu_pop"(%s218) {format = "bf16", unit = 1 : i32, dst = 60 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s220 = "atlas.delay"(%s219) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s221 = "atlas.vli"(%s220) {mode = "all", dst = 62 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s222 = "atlas.delay"(%s221) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s223 = "atlas.vpu_binary"(%s222) {kind = "mul", dst = 36 : i32, lhs = 60 : i32, rhs = 62 : i32} : (!atlas.state) -> !atlas.state
  %s224 = "atlas.delay"(%s223) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s225 = "atlas.upper"(%s224) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s226 = "atlas.vstore"(%s225) {src = 36 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s227 = "atlas.delay"(%s226) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s228 = "atlas.upper"(%s227) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s229 = "atlas.alu_imm"(%s228) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s230 = "atlas.vstore"(%s229) {src = 37 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s231 = "atlas.delay"(%s230) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s232 = "atlas.csr"(%s231) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s233 = "atlas.csr"(%s232) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s234 = "atlas.alu_reg"(%s233) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s235 = "atlas.alu_reg"(%s234) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s236 = "atlas.csr"(%s235) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s237 = "atlas.csr"(%s236) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s238 = "atlas.trap"(%s237) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
