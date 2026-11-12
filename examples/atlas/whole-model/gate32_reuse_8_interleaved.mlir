// Reuse one prepacked 32x32x32 gate panel; hand-scheduled model diagnostic.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.mxu_push"(%s8) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.vli"(%s10) {mode = "all", dst = 4 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.mxu_matmul"(%s13) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.delay"(%s14) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.mxu_pop"(%s15) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.mxu_matmul"(%s17) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vpu_binary"(%s19) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.mxu_pop"(%s21) {format = "bf16", unit = 0 : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.vpu_binary"(%s23) {kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vstore"(%s25) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.alu_imm"(%s27) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.vstore"(%s28) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.delay"(%s29) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.alu_imm"(%s30) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.vstore"(%s31) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.delay"(%s32) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.alu_imm"(%s33) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.vstore"(%s34) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.alu_imm"(%s36) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.mxu_matmul"(%s37) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.delay"(%s38) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.mxu_pop"(%s39) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.mxu_matmul"(%s41) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.vpu_binary"(%s43) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.delay"(%s44) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.mxu_pop"(%s45) {format = "bf16", unit = 0 : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.delay"(%s46) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.vpu_binary"(%s47) {kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.delay"(%s48) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.vstore"(%s49) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.delay"(%s50) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_imm"(%s51) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.vstore"(%s52) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.delay"(%s53) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.alu_imm"(%s54) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.vstore"(%s55) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.delay"(%s56) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.alu_imm"(%s57) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.vstore"(%s58) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.delay"(%s59) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.alu_imm"(%s60) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.mxu_matmul"(%s61) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.delay"(%s62) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.mxu_pop"(%s63) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.mxu_matmul"(%s65) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.delay"(%s66) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.vpu_binary"(%s67) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.delay"(%s68) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.mxu_pop"(%s69) {format = "bf16", unit = 0 : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.vpu_binary"(%s71) {kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.delay"(%s72) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.vstore"(%s73) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.delay"(%s74) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.alu_imm"(%s75) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.vstore"(%s76) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.delay"(%s77) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.alu_imm"(%s78) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.vstore"(%s79) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.alu_imm"(%s81) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.vstore"(%s82) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.delay"(%s83) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.alu_imm"(%s84) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.mxu_matmul"(%s85) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.mxu_pop"(%s87) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_matmul"(%s89) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vpu_binary"(%s91) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.mxu_pop"(%s93) {format = "bf16", unit = 0 : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.delay"(%s94) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.vpu_binary"(%s95) {kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.delay"(%s96) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.vstore"(%s97) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.delay"(%s98) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.alu_imm"(%s99) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.vstore"(%s100) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.delay"(%s101) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.alu_imm"(%s102) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.vstore"(%s103) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.delay"(%s104) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.alu_imm"(%s105) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.vstore"(%s106) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.delay"(%s107) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s109 = "atlas.alu_imm"(%s108) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s110 = "atlas.csr"(%s109) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s111 = "atlas.csr"(%s110) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s112 = "atlas.alu_reg"(%s111) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s113 = "atlas.alu_reg"(%s112) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s114 = "atlas.csr"(%s113) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s115 = "atlas.csr"(%s114) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s116 = "atlas.trap"(%s115) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
