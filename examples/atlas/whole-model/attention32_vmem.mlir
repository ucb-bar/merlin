// VMEM-only 32x32 unmasked attention diagnostic: QK^T -> VPU BF16 softmax -> FP8 pack -> scalar relayout -> PV.
// Q is MxK row-major; K^T and V are NxK output-major FP8 weight tiles.
// They are preloaded at VMEM 0x0000,0x0400,0x0800 respectively.
// BF16 output halves: 0x0c00,0x1000. Packed P: 0x1400/0x1600; relayout: 0x1800.
// BF16 0x3e83 approximates log2(e)/sqrt(32); this selected precision policy is not full model attention.
// No DMA, DRAM, causal mask, rotary embedding, or host numerical intermediate.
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
  %s18 = "atlas.vpu_reduce"(%s17) {kind = "row_max", dst = 10 : i32, src = 8 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.delay"(%s18) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vpu_binary"(%s19) {kind = "sub", dst = 12 : i32, lhs = 8 : i32, rhs = 10 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.vli"(%s21) {mode = "all", dst = 14 : i32, immediate = 16003 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.delay"(%s22) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.vpu_binary"(%s23) {kind = "mul", dst = 16 : i32, lhs = 12 : i32, rhs = 14 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.delay"(%s24) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.vpu_unary"(%s25) {kind = "exp2", dst = 18 : i32, src = 16 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.delay"(%s26) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.vpu_reduce"(%s27) {kind = "row_sum", dst = 20 : i32, src = 18 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.delay"(%s28) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vpu_unary"(%s29) {kind = "recip", dst = 22 : i32, src = 20 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.vpu_binary"(%s31) {kind = "mul", dst = 24 : i32, lhs = 18 : i32, rhs = 22 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.delay"(%s32) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.scalar_load"(%s33) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 127 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.vpu_pack"(%s34) {direction = "bf16_to_fp8", dst = 26 : i32, src = 24 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 127 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.alu_imm"(%s36) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.vstore"(%s37) {src = 26 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.delay"(%s38) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.upper"(%s39) {kind = "lui", dst = 10 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.upper"(%s41) {kind = "lui", dst = 11 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.alu_imm"(%s42) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.upper"(%s43) {kind = "lui", dst = 12 : i32, immediate = 2 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_imm"(%s44) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = -2048 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.alu_imm"(%s45) {kind = "addi", dst = 13 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.alu_imm"(%s46) {kind = "addi", dst = 14 : i32, src = 0 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.scalar_load"(%s47) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.delay"(%s48) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.scalar_store"(%s49) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.scalar_load"(%s50) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.delay"(%s51) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.scalar_store"(%s52) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 16 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.scalar_load"(%s53) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.delay"(%s54) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s56 = "atlas.scalar_store"(%s55) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s57 = "atlas.scalar_load"(%s56) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 4 : i32} : (!atlas.state) -> !atlas.state
  %s58 = "atlas.delay"(%s57) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s59 = "atlas.scalar_store"(%s58) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 20 : i32} : (!atlas.state) -> !atlas.state
  %s60 = "atlas.scalar_load"(%s59) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s61 = "atlas.delay"(%s60) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s62 = "atlas.scalar_store"(%s61) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s63 = "atlas.scalar_load"(%s62) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 8 : i32} : (!atlas.state) -> !atlas.state
  %s64 = "atlas.delay"(%s63) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s65 = "atlas.scalar_store"(%s64) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 24 : i32} : (!atlas.state) -> !atlas.state
  %s66 = "atlas.scalar_load"(%s65) {kind = "lw", dst = 16 : i32, base = 10 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s67 = "atlas.delay"(%s66) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s68 = "atlas.scalar_store"(%s67) {kind = "sw", src = 16 : i32, base = 12 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s69 = "atlas.scalar_load"(%s68) {kind = "lw", dst = 17 : i32, base = 11 : i32, offset = 12 : i32} : (!atlas.state) -> !atlas.state
  %s70 = "atlas.delay"(%s69) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s71 = "atlas.scalar_store"(%s70) {kind = "sw", src = 17 : i32, base = 12 : i32, offset = 28 : i32} : (!atlas.state) -> !atlas.state
  %s72 = "atlas.alu_imm"(%s71) {kind = "addi", dst = 10 : i32, src = 10 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s73 = "atlas.alu_imm"(%s72) {kind = "addi", dst = 11 : i32, src = 11 : i32, immediate = 16 : i32} : (!atlas.state) -> !atlas.state
  %s74 = "atlas.alu_imm"(%s73) {kind = "addi", dst = 12 : i32, src = 12 : i32, immediate = 32 : i32} : (!atlas.state) -> !atlas.state
  %s75 = "atlas.alu_imm"(%s74) {kind = "addi", dst = 13 : i32, src = 13 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s76 = "atlas.branch"(%s75) {kind = "blt", lhs = 13 : i32, rhs = 14 : i32, offset_bytes = -56 : i32} : (!atlas.state) -> !atlas.state
  %s77 = "atlas.alu_imm"(%s76) {kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32} : (!atlas.state) -> !atlas.state
  %s78 = "atlas.delay"(%s77) {cycles = 4 : i32} : (!atlas.state) -> !atlas.state
  %s79 = "atlas.alu_imm"(%s78) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s80 = "atlas.vload"(%s79) {dst = 26 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s81 = "atlas.delay"(%s80) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s82 = "atlas.mxu_push"(%s81) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s83 = "atlas.delay"(%s82) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s84 = "atlas.mxu_matmul"(%s83) {unit = 1 : i32, src = 26 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s85 = "atlas.delay"(%s84) {cycles = 95 : i32} : (!atlas.state) -> !atlas.state
  %s86 = "atlas.mxu_pop"(%s85) {format = "bf16", unit = 1 : i32, dst = 28 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s87 = "atlas.delay"(%s86) {cycles = 31 : i32} : (!atlas.state) -> !atlas.state
  %s88 = "atlas.alu_imm"(%s87) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s89 = "atlas.vstore"(%s88) {src = 28 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s90 = "atlas.delay"(%s89) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s91 = "atlas.alu_imm"(%s90) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s92 = "atlas.vstore"(%s91) {src = 29 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s93 = "atlas.delay"(%s92) {cycles = 33 : i32} : (!atlas.state) -> !atlas.state
  %s94 = "atlas.csr"(%s93) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s95 = "atlas.csr"(%s94) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s96 = "atlas.alu_reg"(%s95) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s97 = "atlas.alu_reg"(%s96) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s98 = "atlas.csr"(%s97) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s99 = "atlas.csr"(%s98) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s100 = "atlas.trap"(%s99) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
