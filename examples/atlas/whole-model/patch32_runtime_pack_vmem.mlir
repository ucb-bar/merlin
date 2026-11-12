// SmolVLA partial patch Conv2d K-panel: BF16 pack -> MXU0 -> VPU scale. Hand scheduled; patch gather and bias absent.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 1 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.scalar_load"(%s8) {kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 120 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.vpu_pack"(%s9) {direction = "bf16_to_fp8", dst = 2 : i32, src = 0 : i32, scale_reg = 3 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.delay"(%s10) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.alu_imm"(%s11) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.alu_imm"(%s12) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.vstore"(%s13) {src = 2 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.delay"(%s14) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.alu_imm"(%s15) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.vload"(%s16) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.mxu_push"(%s18) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.delay"(%s19) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.mxu_matmul"(%s20) {unit = 0 : i32, src = 2 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.mxu_pop"(%s22) {format = "bf16", unit = 0 : i32, dst = 6 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.vli"(%s24) {mode = "all", dst = 8 : i32, immediate = 13952 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.delay"(%s25) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.vpu_binary"(%s26) {kind = "mul", dst = 10 : i32, lhs = 6 : i32, rhs = 8 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vstore"(%s29) {src = 10 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.alu_imm"(%s31) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.alu_imm"(%s32) {kind = "addi", dst = 8 : i32, src = 8 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.vstore"(%s33) {src = 11 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.delay"(%s34) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.csr"(%s35) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.csr"(%s36) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_reg"(%s37) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.alu_reg"(%s38) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.csr"(%s39) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.csr"(%s40) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.trap"(%s41) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
