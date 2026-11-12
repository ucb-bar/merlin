// Two identical pretrained gate32 FP8 panels, separate VMEM outputs.
// Hand-scheduled diagnostic; see model profile for serial or interleaved schedule.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 4 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.mxu_push"(%s8) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.mxu_matmul"(%s10) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.mxu_pop"(%s12) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.vli"(%s14) {mode = "all", dst = 4 : i32, immediate = 14208 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.delay"(%s15) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.vpu_binary"(%s16) {kind = "mul", dst = 6 : i32, lhs = 2 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.delay"(%s17) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vstore"(%s19) {src = 6 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.alu_imm"(%s21) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.vstore"(%s22) {src = 7 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.alu_imm"(%s24) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.alu_imm"(%s25) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 256 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.vload"(%s26) {dst = 8 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.delay"(%s27) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.alu_imm"(%s28) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.alu_imm"(%s29) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.vload"(%s30) {dst = 10 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s32 = "atlas.delay"(%s31) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s33 = "atlas.mxu_push"(%s32) {kind = "weight_fp8", unit = 0 : i32, src = 10 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s34 = "atlas.delay"(%s33) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s35 = "atlas.mxu_matmul"(%s34) {unit = 0 : i32, src = 8 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s36 = "atlas.delay"(%s35) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s37 = "atlas.mxu_pop"(%s36) {format = "bf16", unit = 0 : i32, dst = 12 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s38 = "atlas.delay"(%s37) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s39 = "atlas.vpu_binary"(%s38) {kind = "mul", dst = 14 : i32, lhs = 12 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s40 = "atlas.delay"(%s39) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s41 = "atlas.alu_imm"(%s40) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s42 = "atlas.alu_imm"(%s41) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 768 : i32} : (!atlas.state) -> !atlas.state
  %s43 = "atlas.vstore"(%s42) {src = 14 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s44 = "atlas.delay"(%s43) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s45 = "atlas.alu_imm"(%s44) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s46 = "atlas.alu_imm"(%s45) {kind = "addi", dst = 6 : i32, src = 6 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s47 = "atlas.vstore"(%s46) {src = 15 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s48 = "atlas.delay"(%s47) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s49 = "atlas.csr"(%s48) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s50 = "atlas.csr"(%s49) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s51 = "atlas.alu_reg"(%s50) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s52 = "atlas.alu_reg"(%s51) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s53 = "atlas.csr"(%s52) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s54 = "atlas.csr"(%s53) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s55 = "atlas.trap"(%s54) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
