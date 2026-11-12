// Reuse one prepacked 32x32x32 gate panel; hand-scheduled model diagnostic.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.vload"(%s5) {dst = 8 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.delay"(%s6) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.alu_imm"(%s7) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.vload"(%s8) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.mxu_push"(%s10) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.mxu_push"(%s12) {kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.vli"(%s14) {mode = "all", dst = 4 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.delay"(%s15) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.mxu_matmul"(%s16) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 1 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.mxu_matmul"(%s18) {unit = 1 : i32, src = 8 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.delay"(%s19) {cycles = 96 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.mxu_pop"(%s20) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.delay"(%s21) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.mxu_pop"(%s22) {format = "bf16", unit = 1 : i32, dst = 10 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.vpu_binary"(%s24) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.delay"(%s25) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.vpu_binary"(%s26) {kind = "mul", dst = 14 : i32, lhs = 10 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.vstore"(%s29) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.delay"(%s30) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.alu_imm"(%s31) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.vstore"(%s32) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.alu_imm"(%s34) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.vstore"(%s35) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.delay"(%s36) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.alu_imm"(%s37) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vstore"(%s38) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 32 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.csr"(%s41) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.csr"(%s42) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.alu_reg"(%s43) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_reg"(%s44) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.csr"(%s45) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.csr"(%s46) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.trap"(%s47) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
