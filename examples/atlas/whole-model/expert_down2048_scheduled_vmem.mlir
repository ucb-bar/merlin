module attributes {atlas.timing_provider = "npu-model-rtl-match-v1", atlas.timing_state = "timed"} {
  %0 = "atlas.start"() : () -> !atlas.state
  %1 = "atlas.csr"(%0) <{address = 3072 : i32, dst = 20 : i32, kind = "rrs", source = 0 : i32}> : (!atlas.state) -> !atlas.state
  %2 = "atlas.csr"(%1) <{address = 3073 : i32, dst = 21 : i32, kind = "rrs", source = 0 : i32}> : (!atlas.state) -> !atlas.state
  %3 = "atlas.alu_imm"(%2) <{dst = 6 : i32, immediate = 1024 : i32, kind = "addi", src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %4 = "atlas.vload"(%3) <{base = 6 : i32, dst = 0 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %5 = "atlas.alu_imm"(%4) <{dst = 6 : i32, immediate = 256 : i32, kind = "addi", src = 6 : i32}> : (!atlas.state) -> !atlas.state
  %6 = "atlas.scalar_load"(%5) <{base = 0 : i32, dst = 3 : i32, kind = "seli", offset = 122 : i32}> : (!atlas.state) -> !atlas.state
  %7 = "atlas.upper"(%6) <{dst = 7 : i32, immediate = 9 : i32, kind = "lui"}> : (!atlas.state) -> !atlas.state
  %8 = "atlas.alu_imm"(%7) <{dst = 7 : i32, immediate = -2048 : i32, kind = "addi", src = 7 : i32}> : (!atlas.state) -> !atlas.state
  %9 = "atlas.vli"(%8) <{dst = 8 : i32, immediate = 14208 : i32, mode = "all"}> : (!atlas.state) -> !atlas.state
  %10 = "atlas.upper"(%9) <{dst = 9 : i32, immediate = 13 : i32, kind = "lui"}> : (!atlas.state) -> !atlas.state
  %11 = "atlas.alu_imm"(%10) <{dst = 9 : i32, immediate = -1024 : i32, kind = "addi", src = 9 : i32}> : (!atlas.state) -> !atlas.state
  %12 = "atlas.alu_imm"(%11) <{dst = 18 : i32, immediate = 1 : i32, kind = "addi", src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %13 = "atlas.alu_imm"(%12) <{dst = 19 : i32, immediate = 64 : i32, kind = "addi", src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %14 = "atlas.delay"(%13) <{cycles = 24 : i32}> {atlas.reason = "VLOAD path 0 busy"} : (!atlas.state) -> !atlas.state
  %15 = "atlas.vload"(%14) <{base = 6 : i32, dst = 1 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %16 = "atlas.alu_imm"(%15) <{dst = 6 : i32, immediate = 256 : i32, kind = "addi", src = 6 : i32}> : (!atlas.state) -> !atlas.state
  %17 = "atlas.delay"(%16) <{cycles = 32 : i32}> {atlas.reason = "m1 reserved for writing until age 34 after atlas.vload"} : (!atlas.state) -> !atlas.state
  %18 = "atlas.vpu_pack"(%17) <{direction = "bf16_to_fp8", dst = 2 : i32, scale_reg = 3 : i32, src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %19 = "atlas.vload"(%18) <{base = 7 : i32, dst = 4 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %20 = "atlas.alu_imm"(%19) <{dst = 7 : i32, immediate = 256 : i32, kind = "addi", src = 7 : i32}> : (!atlas.state) -> !atlas.state
  %21 = "atlas.delay"(%20) <{cycles = 32 : i32}> {atlas.reason = "m4 reserved for writing until age 34 after atlas.vload"} : (!atlas.state) -> !atlas.state
  %22 = "atlas.mxu_push"(%21) <{kind = "weight_fp8", slot = 0 : i32, src = 4 : i32, unit = 0 : i32}> : (!atlas.state) -> !atlas.state
  %23 = "atlas.delay"(%22) <{cycles = 28 : i32}> {atlas.reason = "m2 reserved for writing until age 65 after atlas.vpu_pack"} : (!atlas.state) -> !atlas.state
  %24 = "atlas.mxu_matmul"(%23) <{acc_slot = 0 : i32, accumulate = false, src = 2 : i32, unit = 0 : i32, weight_slot = 0 : i32}> : (!atlas.state) -> !atlas.state
  %25 = "atlas.delay"(%24) <{cycles = 93 : i32}> {atlas.reason = "this block finishes before the next one starts"} : (!atlas.state) -> !atlas.state
  %26 = "atlas.vload"(%25) <{base = 6 : i32, dst = 0 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %27 = "atlas.alu_imm"(%26) <{dst = 6 : i32, immediate = 256 : i32, kind = "addi", src = 6 : i32}> : (!atlas.state) -> !atlas.state
  %28 = "atlas.alu_imm"(%27) <{dst = 18 : i32, immediate = 1 : i32, kind = "addi", src = 18 : i32}> : (!atlas.state) -> !atlas.state
  %29 = "atlas.delay"(%28) <{cycles = 31 : i32}> {atlas.reason = "VLOAD path 0 busy"} : (!atlas.state) -> !atlas.state
  %30 = "atlas.vload"(%29) <{base = 6 : i32, dst = 1 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %31 = "atlas.alu_imm"(%30) <{dst = 6 : i32, immediate = 256 : i32, kind = "addi", src = 6 : i32}> : (!atlas.state) -> !atlas.state
  %32 = "atlas.delay"(%31) <{cycles = 32 : i32}> {atlas.reason = "m1 reserved for writing until age 34 after atlas.vload"} : (!atlas.state) -> !atlas.state
  %33 = "atlas.vpu_pack"(%32) <{direction = "bf16_to_fp8", dst = 2 : i32, scale_reg = 3 : i32, src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %34 = "atlas.vload"(%33) <{base = 7 : i32, dst = 4 : i32, format = "raw", offset = 0 : i32}> : (!atlas.state) -> !atlas.state
  %35 = "atlas.alu_imm"(%34) <{dst = 7 : i32, immediate = 256 : i32, kind = "addi", src = 7 : i32}> : (!atlas.state) -> !atlas.state
  %36 = "atlas.delay"(%35) <{cycles = 32 : i32}> {atlas.reason = "m4 reserved for writing until age 34 after atlas.vload"} : (!atlas.state) -> !atlas.state
  %37 = "atlas.mxu_push"(%36) <{kind = "weight_fp8", slot = 0 : i32, src = 4 : i32, unit = 0 : i32}> : (!atlas.state) -> !atlas.state
  %38 = "atlas.delay"(%37) <{cycles = 28 : i32}> {atlas.reason = "m2 reserved for writing until age 65 after atlas.vpu_pack"} : (!atlas.state) -> !atlas.state
  %39 = "atlas.mxu_matmul"(%38) <{acc_slot = 0 : i32, accumulate = true, src = 2 : i32, unit = 0 : i32, weight_slot = 0 : i32}> : (!atlas.state) -> !atlas.state
  %40 = "atlas.delay"(%39) <{cycles = 91 : i32}> {atlas.reason = "this block finishes before the branch's successors start"} : (!atlas.state) -> !atlas.state
  %41 = "atlas.branch"(%40) <{kind = "blt", lhs = 18 : i32, offset_bytes = -30 : i32, rhs = 19 : i32}> : (!atlas.state) -> !atlas.state
  %42 = "atlas.alu_imm"(%41) <{dst = 0 : i32, immediate = 0 : i32, kind = "addi", src = 0 : i32}> : (!atlas.state) -> !atlas.state
  %43 = "atlas.mxu_pop"(%42) <{dst = 6 : i32, format = "bf16", scale_reg = 0 : i32, slot = 0 : i32, unit = 0 : i32}> : (!atlas.state) -> !atlas.state
  %44 = "atlas.delay"(%43) <{cycles = 31 : i32}> {atlas.reason = "m6 reserved for writing until age 32 after atlas.mxu_pop"} : (!atlas.state) -> !atlas.state
  %45 = "atlas.vpu_binary"(%44) <{dst = 10 : i32, kind = "mul", lhs = 6 : i32, rhs = 8 : i32}> : (!atlas.state) -> !atlas.state
  %46 = "atlas.delay"(%45) <{cycles = 64 : i32}> {atlas.reason = "m10 reserved for writing until age 65 after atlas.vpu_binary"} : (!atlas.state) -> !atlas.state
  %47 = "atlas.vstore"(%46) <{base = 9 : i32, format = "raw", offset = 0 : i32, src = 10 : i32}> : (!atlas.state) -> !atlas.state
  %48 = "atlas.alu_imm"(%47) <{dst = 9 : i32, immediate = 256 : i32, kind = "addi", src = 9 : i32}> : (!atlas.state) -> !atlas.state
  %49 = "atlas.delay"(%48) <{cycles = 32 : i32}> {atlas.reason = "VSTORE path 0 busy"} : (!atlas.state) -> !atlas.state
  %50 = "atlas.vstore"(%49) <{base = 9 : i32, format = "raw", offset = 0 : i32, src = 11 : i32}> : (!atlas.state) -> !atlas.state
  %51 = "atlas.csr"(%50) <{address = 3073 : i32, dst = 22 : i32, kind = "rrs", source = 0 : i32}> : (!atlas.state) -> !atlas.state
  %52 = "atlas.csr"(%51) <{address = 3072 : i32, dst = 23 : i32, kind = "rrs", source = 0 : i32}> : (!atlas.state) -> !atlas.state
  %53 = "atlas.alu_reg"(%52) <{dst = 24 : i32, kind = "sub", lhs = 23 : i32, rhs = 20 : i32}> : (!atlas.state) -> !atlas.state
  %54 = "atlas.alu_reg"(%53) <{dst = 25 : i32, kind = "sub", lhs = 22 : i32, rhs = 21 : i32}> : (!atlas.state) -> !atlas.state
  %55 = "atlas.delay"(%54) <{cycles = 29 : i32}> {atlas.reason = "atlas.complete waits for prior fixed-latency work to complete after atlas.vstore"} : (!atlas.state) -> !atlas.state
  %56 = "atlas.csr"(%55) <{address = 3088 : i32, dst = 0 : i32, kind = "rrw", source = 24 : i32}> : (!atlas.state) -> !atlas.state
  %57 = "atlas.csr"(%56) <{address = 3089 : i32, dst = 0 : i32, kind = "rrw", source = 25 : i32}> : (!atlas.state) -> !atlas.state
  %58 = "atlas.trap"(%57) <{kind = "ecall"}> : (!atlas.state) -> !atlas.state
}

