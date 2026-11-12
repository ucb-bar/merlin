// Hand-scheduled VMEM-only diagnostic for one MXU0-domain SmolVLA gate32 tile.
// Inputs: x FP8 bytes at 0x1000, w FP8 bytes at 0x1400.
// Outputs: BF16 pair halves at 0x1800 and 0x1c00.
// Scale: VPU BF16 multiply by 2^-16 (BF16 word 0x3780), broadcast in registers.
// This is distinct from Merlin's native DRAM-backed semantic compilation.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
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
  %s19 = "atlas.alu_imm"(%s18) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.vstore"(%s19) {src = 6 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.delay"(%s20) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.alu_imm"(%s21) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.vstore"(%s22) {src = 7 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.delay"(%s23) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.csr"(%s24) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.csr"(%s25) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.alu_reg"(%s26) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s28 = "atlas.alu_reg"(%s27) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s29 = "atlas.csr"(%s28) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s30 = "atlas.csr"(%s29) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s31 = "atlas.trap"(%s30) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
