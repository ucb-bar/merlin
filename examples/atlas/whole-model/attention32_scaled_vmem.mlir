// VMEM-only connected 32x32 attention with source panel E8M0 input scaling.
// Q,K inputs use 2^-6 each: QK product scaled by 2^-12 before softmax.
// P is packed at E8M0 code 117 (2^-10); V uses 2^-6; PV output scales by 2^-16.
// Inputs, outputs, no-DMA contract, and 32-key unmasked normalization match attention32_vmem.mlir.
// This is a partial tile with handoff sqrt(32) policy, not full 163-key SmolVLA attention.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 2 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_imm"(%s8) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vload"(%s9) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.mxu_push"(%s11) {kind = "weight_fp8", unit = 0 : i32, src = 2 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.delay"(%s12) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.mxu_matmul"(%s13) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.delay"(%s14) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.mxu_pop"(%s15) {format = "bf16", unit = 0 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.vli"(%s17) {mode = "all", dst = 34 : i32, immediate = 14720 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vpu_binary"(%s19) {kind = "mul", dst = 32 : i32, lhs = 8 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.vpu_reduce"(%s21) {kind = "row_max", dst = 10 : i32, src = 32 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.vpu_binary"(%s23) {kind = "sub", dst = 12 : i32, lhs = 32 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vli"(%s25) {mode = "all", dst = 14 : i32, immediate = 16003 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.vpu_binary"(%s27) {kind = "mul", dst = 16 : i32, lhs = 12 : i32, rhs = 14 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.delay"(%s28) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vpu_unary"(%s29) {kind = "exp2", dst = 18 : i32, src = 16 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.vpu_reduce"(%s31) {kind = "row_sum", dst = 20 : i32, src = 18 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.delay"(%s32) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.vpu_unary"(%s33) {kind = "recip", dst = 22 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vpu_binary"(%s35) {kind = "mul", dst = 24 : i32, lhs = 18 : i32, rhs = 22 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.scalar_load"(%s37) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 117 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vpu_pack"(%s38) {direction = "bf16_to_fp8", dst = 26 : i32, src = 24 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.vstore"(%s41) {src = 26 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.delay"(%s42) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.upper"(%s43) {kind = "lui", dst = 10 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_imm"(%s44) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.upper"(%s45) {kind = "lui", dst = 11 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.alu_imm"(%s46) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.upper"(%s47) {kind = "lui", dst = 12 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.alu_imm"(%s48) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.alu_imm"(%s49) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.alu_imm"(%s50) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.scalar_load"(%s51) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.delay"(%s52) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.scalar_store"(%s53) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.scalar_load"(%s54) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.delay"(%s55) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.scalar_store"(%s56) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.scalar_load"(%s57) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.delay"(%s58) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.scalar_store"(%s59) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.scalar_load"(%s60) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.delay"(%s61) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.scalar_store"(%s62) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.scalar_load"(%s63) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.delay"(%s64) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.scalar_store"(%s65) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.scalar_load"(%s66) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.delay"(%s67) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.scalar_store"(%s68) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.scalar_load"(%s69) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.delay"(%s70) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.scalar_store"(%s71) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.scalar_load"(%s72) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.delay"(%s73) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.scalar_store"(%s74) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.alu_imm"(%s75) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.alu_imm"(%s76) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.alu_imm"(%s77) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.alu_imm"(%s78) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.branch"(%s79) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.alu_imm"(%s80) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.delay"(%s81) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.alu_imm"(%s82) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.vload"(%s83) {dst = 26 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.delay"(%s84) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.mxu_push"(%s85) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.mxu_matmul"(%s87) {unit = 1 : i32, src = 26 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.delay"(%s88) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.mxu_pop"(%s89) {format = "bf16", unit = 1 : i32, dst = 28 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.delay"(%s90) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vli"(%s91) {mode = "all", dst = 34 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.vpu_binary"(%s93) {kind = "mul", dst = 36 : i32, lhs = 28 : i32, rhs = 34 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.delay"(%s94) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.alu_imm"(%s95) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.vstore"(%s96) {src = 36 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.delay"(%s97) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.alu_imm"(%s98) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.vstore"(%s99) {src = 37 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s101 = "atlas.delay"(%s100) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s102 = "atlas.csr"(%s101) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s103 = "atlas.csr"(%s102) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s104 = "atlas.alu_reg"(%s103) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s105 = "atlas.alu_reg"(%s104) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s106 = "atlas.csr"(%s105) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s107 = "atlas.csr"(%s106) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s108 = "atlas.trap"(%s107) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
