// Device-resident BF16 Q producer -> FP8 pack -> QK -> VPU softmax/pack -> PV.
// Q BF16 source 0x2c00..0x33ff; packed Q produced at 0x1000..0x13ff.
// K^T 0x1400, V 0x1800 remain prepacked fixture inputs; output/P layout unchanged.
// E8M0 Q/K=121, P=117, V=121; unmasked 32-key partial contraction only.
// No DMA, DRAM, host numerical intermediate, or board dependence.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.upper"(%s2) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.alu_imm"(%s3) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1280 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.vload"(%s4) {dst = 40 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.delay"(%s5) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.vload"(%s7) {dst = 41 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.delay"(%s8) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.scalar_load"(%s9) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 121 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.vpu_pack"(%s10) {direction = "bf16_to_fp8", dst = 42 : i32, src = 40 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.vstore"(%s13) {src = 42 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.delay"(%s14) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.alu_imm"(%s15) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.vload"(%s16) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vload"(%s19) {dst = 2 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.alu_imm"(%s21) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.vload"(%s22) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.mxu_push"(%s24) {kind = "weight_fp8", unit = 0 : i32, src = 2 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.delay"(%s25) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.mxu_matmul"(%s26) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.mxu_pop"(%s28) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.delay"(%s29) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.vli"(%s30) {mode = "all", dst = 34 : i32, immediate = 14720 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.delay"(%s31) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.vpu_binary"(%s32) {kind = "mul", dst = 32 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.vpu_reduce"(%s34) {kind = "row_max", dst = 10 : i32, src = 32 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.vpu_binary"(%s36) {kind = "sub", dst = 12 : i32, lhs = 32 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.delay"(%s37) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vli"(%s38) {mode = "all", dst = 14 : i32, immediate = 16003 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.vpu_binary"(%s40) {kind = "mul", dst = 16 : i32, lhs = 12 : i32, rhs = 14 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.delay"(%s41) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.vpu_unary"(%s42) {kind = "exp2", dst = 18 : i32, src = 16 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.delay"(%s43) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.vpu_reduce"(%s44) {kind = "row_sum", dst = 20 : i32, src = 18 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.delay"(%s45) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.vpu_unary"(%s46) {kind = "recip", dst = 22 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.vpu_binary"(%s48) {kind = "mul", dst = 24 : i32, lhs = 18 : i32, rhs = 22 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.delay"(%s49) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.scalar_load"(%s50) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 117 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.vpu_pack"(%s51) {direction = "bf16_to_fp8", dst = 26 : i32, src = 24 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.delay"(%s52) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.upper"(%s53) {kind = "lui", dst = 8 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.alu_imm"(%s54) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = -1792 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.vstore"(%s55) {src = 26 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.delay"(%s56) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.upper"(%s57) {kind = "lui", dst = 10 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.alu_imm"(%s58) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.upper"(%s59) {kind = "lui", dst = 11 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.alu_imm"(%s60) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.upper"(%s61) {kind = "lui", dst = 12 : i32, immediate = 3 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.alu_imm"(%s62) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.alu_imm"(%s63) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.alu_imm"(%s64) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.scalar_load"(%s65) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.delay"(%s66) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.scalar_store"(%s67) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.scalar_load"(%s68) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.delay"(%s69) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.scalar_store"(%s70) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.scalar_load"(%s71) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.scalar_store"(%s73) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.scalar_load"(%s74) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.delay"(%s75) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.scalar_store"(%s76) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.scalar_load"(%s77) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.delay"(%s78) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.scalar_store"(%s79) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.scalar_load"(%s80) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.delay"(%s81) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.scalar_store"(%s82) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.scalar_load"(%s83) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.delay"(%s84) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.scalar_store"(%s85) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.scalar_load"(%s86) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.delay"(%s87) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.scalar_store"(%s88) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.alu_imm"(%s89) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.alu_imm"(%s90) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.alu_imm"(%s91) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.alu_imm"(%s92) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.branch"(%s93) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.alu_imm"(%s94) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.delay"(%s95) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.upper"(%s96) {kind = "lui", dst = 6 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.alu_imm"(%s97) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = -1536 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.vload"(%s98) {dst = 26 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.delay"(%s99) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.mxu_push"(%s100) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.delay"(%s101) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.mxu_matmul"(%s102) {unit = 1 : i32, src = 26 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.delay"(%s103) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.mxu_pop"(%s104) {format = "bf16", unit = 1 : i32, dst = 28 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.delay"(%s105) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.vli"(%s106) {mode = "all", dst = 34 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.delay"(%s107) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.vpu_binary"(%s108) {kind = "mul", dst = 36 : i32, lhs = 28 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.delay"(%s109) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.alu_imm"(%s110) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.vstore"(%s111) {src = 36 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.delay"(%s112) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.upper"(%s113) {kind = "lui", dst = 8 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.alu_imm"(%s114) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.vstore"(%s115) {src = 37 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s117 = "atlas.delay"(%s116) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s118 = "atlas.csr"(%s117) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s119 = "atlas.csr"(%s118) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s120 = "atlas.alu_reg"(%s119) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s121 = "atlas.alu_reg"(%s120) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s122 = "atlas.csr"(%s121) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s123 = "atlas.csr"(%s122) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s124 = "atlas.trap"(%s123) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
