// Complete one 32x32x2048 SmolVLA down projection tile; VMEM only, no DMA.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.scalar_load"(%s2) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vli"(%s3) {mode = "all", dst = 8 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_imm"(%s4) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.upper"(%s5) {kind = "lui", dst = 7 : i32, immediate = 9 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.upper"(%s7) {kind = "lui", dst = 9 : i32, immediate = 13 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = -1024 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vload"(%s9) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.alu_imm"(%s11) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.vload"(%s12) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vload"(%s15) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.alu_imm"(%s17) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.mxu_push"(%s18) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.delay"(%s19) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.vpu_pack"(%s20) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.mxu_matmul"(%s22) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.alu_imm"(%s24) {kind = "addi", dst = 18 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.alu_imm"(%s25) {kind = "addi", dst = 19 : i32, src = 0 : i32, immediate = 64 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.vload"(%s26) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vload"(%s29) {dst = 1 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.alu_imm"(%s31) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.vload"(%s32) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.alu_imm"(%s34) {kind = "addi", dst = 7 : i32, src = 7 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.mxu_push"(%s35) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.vpu_pack"(%s37) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.delay"(%s38) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.mxu_matmul"(%s39) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = true} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.delay"(%s40) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.alu_imm"(%s41) {kind = "addi", dst = 18 : i32, src = 18 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.branch"(%s42) {kind = "blt", lhs = 18 : i32, rhs = 19 : i32, offset_bytes = -32 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.alu_imm"(%s43) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.mxu_pop"(%s44) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.delay"(%s45) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.vpu_binary"(%s46) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.vstore"(%s48) {src = 10 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.delay"(%s49) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.alu_imm"(%s50) {kind = "addi", dst = 9 : i32, src = 9 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.vstore"(%s51) {src = 11 : i32, base = 9 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.delay"(%s52) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.csr"(%s53) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.csr"(%s54) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.alu_reg"(%s55) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.alu_reg"(%s56) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.csr"(%s57) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.csr"(%s58) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.trap"(%s59) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
