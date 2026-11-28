"builtin.module"() ({
  "hw.module"() ({
  ^bb0(%clk: !seq.clock loc("src/acc/Top.scala":3:7), %funct: i7 loc("src/acc/Top.scala":4:14), %rs1: i16 loc("src/acc/Top.scala":4:14)):
    %q:2 = "hw.instance"(%clk, %funct, %rs1) {argNames = ["clock", "io_funct", "io_rs1"], instanceName = "queue", moduleName = @Queue, parameters = [], resultNames = ["io_deq_funct", "io_deq_rs1"]} : (!seq.clock, i7, i16) -> (i7, i16) loc("src/acc/Top.scala":6:21)
    %rows = "hw.instance"(%q#0, %q#1) {argNames = ["io_funct", "io_rs1"], instanceName = "ctrl", moduleName = @Ctrl, parameters = [], resultNames = ["io_rows"]} : (i7, i16) -> i4 loc("src/acc/Top.scala":7:20)
    "hw.instance"(%clk) {argNames = ["clock"], instanceName = "spad", moduleName = @Spad, parameters = [], resultNames = []} : (!seq.clock) -> () loc("src/acc/Top.scala":8:20)
    "hw.instance"() {argNames = [], instanceName = "mesh", moduleName = @Mesh, parameters = [], resultNames = []} : () -> () loc("src/acc/Top.scala":9:20)
    "hw.output"(%rows) : (i4) -> () loc("src/acc/Top.scala":3:7)
  }) {module_type = !hw.modty<input clock : !seq.clock, input io_cmd_funct : i7, input io_cmd_rs1 : i16, output io_rows : i4>, parameters = [], result_locs = [loc("src/acc/Top.scala":4:14)], sym_name = "Top"} : () -> () loc("src/acc/Top.scala":3:7)
  "hw.module"() ({
  ^bb0(%clk: !seq.clock loc("src/main/scala/chisel3/util/Decoupled.scala":250:7), %f: i7 loc("src/main/scala/chisel3/util/Decoupled.scala":250:7), %r: i16 loc("src/main/scala/chisel3/util/Decoupled.scala":250:7)):
    %packed = "comb.concat"(%f, %r) : (i7, i16) -> i23 loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    %mem = "seq.firmem"() <{name = "ram", prefix = "", readLatency = 0 : i32, ruw = 0 : i32, writeLatency = 1 : i32, wuw = 1 : i32}> : () -> !seq.firmem<2 x 23> loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    %true = "hw.constant"() {value = true} : () -> i1 loc(unknown)
    %addr = "hw.constant"() {value = false} : () -> i1 loc(unknown)
    "seq.firmem.write_port"(%mem, %addr, %clk, %true, %packed) <{operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0>}> : (!seq.firmem<2 x 23>, i1, !seq.clock, i1, i23) -> () loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    %rd = "seq.firmem.read_port"(%mem, %addr, %clk) : (!seq.firmem<2 x 23>, i1, !seq.clock) -> i23 loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    %held = "seq.firreg"(%rd, %clk) <{name = "held"}> : (i23, !seq.clock) -> i23 loc("src/main/scala/chisel3/util/Decoupled.scala":260:20)
    %of = "comb.extract"(%held) <{lowBit = 16 : i32}> : (i23) -> i7 loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    %or = "comb.extract"(%held) <{lowBit = 0 : i32}> : (i23) -> i16 loc("src/main/scala/chisel3/util/Decoupled.scala":256:91)
    "hw.output"(%of, %or) : (i7, i16) -> () loc("src/main/scala/chisel3/util/Decoupled.scala":250:7)
  }) {module_type = !hw.modty<input clock : !seq.clock, input io_funct : i7, input io_rs1 : i16, output io_deq_funct : i7, output io_deq_rs1 : i16>, parameters = [], result_locs = [loc("src/main/scala/chisel3/util/Decoupled.scala":250:7), loc("src/main/scala/chisel3/util/Decoupled.scala":250:7)], sym_name = "Queue"} : () -> () loc("src/main/scala/chisel3/util/Decoupled.scala":250:7)
  "hw.module"() ({
  ^bb0(%f: i7 loc("src/acc/Ctrl.scala":6:14), %r: i16 loc("src/acc/Ctrl.scala":6:14)):
    %c2 = "hw.constant"() {value = 2 : i7} : () -> i7 loc(unknown)
    %c3 = "hw.constant"() {value = 3 : i7} : () -> i7 loc(unknown)
    %c9 = "hw.constant"() {value = 9 : i7} : () -> i7 loc(unknown)
    %c19 = "hw.constant"() {value = -13 : i5} : () -> i5 loc(unknown)
    %is_load = "comb.icmp"(%f, %c2) <{predicate = 0 : i64, twoState}> {sv.namehint = "is_load"} : (i7, i7) -> i1 loc(fused["src/acc/Ctrl.scala":8:26, "Accel.fir":120:5])
    %is_store = "comb.icmp"(%c3, %f) <{predicate = 0 : i64, twoState}> : (i7, i7) -> i1 loc("src/acc/Ctrl.scala":9:11)
    %is_loop = "comb.icmp"(%f, %c9) <{predicate = 8 : i64, twoState}> {sv.namehint = "is_loop"} : (i7, i7) -> i1 loc("src/acc/Ctrl.scala":13:26)
    %lo = "comb.extract"(%f) <{lowBit = 0 : i32}> : (i7) -> i3 loc("src/main/scala/chisel3/util/Lookup.scala":31:38)
    %hi = "comb.extract"(%f) <{lowBit = 5 : i32}> : (i7) -> i2 loc("src/main/scala/chisel3/util/Lookup.scala":31:38)
    %cat = "comb.concat"(%hi, %lo) : (i2, i3) -> i5 loc("src/main/scala/chisel3/util/Lookup.scala":31:38)
    %is_odd = "comb.icmp"(%cat, %c19) <{predicate = 0 : i64, twoState}> : (i5, i5) -> i1 loc("src/main/scala/chisel3/util/Lookup.scala":31:38)
    %rows = "comb.extract"(%r) <{lowBit = 4 : i32}> : (i16) -> i4 loc("src/acc/Ctrl.scala":14:22)
    "hw.output"(%rows) : (i4) -> () loc("src/acc/Ctrl.scala":5:7)
  }) {module_type = !hw.modty<input io_funct : i7, input io_rs1 : i16, output io_rows : i4>, parameters = [], result_locs = [loc("src/acc/Ctrl.scala":6:14)], sym_name = "Ctrl"} : () -> () loc("src/acc/Ctrl.scala":5:7)
  "hw.module"() ({
  ^bb0(%clk: !seq.clock loc("src/acc/Spad.scala":3:7)):
    %b0 = "seq.firmem"() <{name = "banks_0", prefix = "", readLatency = 1 : i32, ruw = 0 : i32, writeLatency = 1 : i32, wuw = 1 : i32}> : () -> !seq.firmem<1024 x 64, mask 8> loc("src/acc/Spad.scala":6:27)
    %b1 = "seq.firmem"() <{name = "banks_1", prefix = "", readLatency = 1 : i32, ruw = 0 : i32, writeLatency = 1 : i32, wuw = 1 : i32}> : () -> !seq.firmem<1024 x 64, mask 8> loc("src/acc/Spad.scala":6:27)
    "hw.output"() : () -> () loc("src/acc/Spad.scala":3:7)
  }) {module_type = !hw.modty<input clock : !seq.clock>, parameters = [], result_locs = [], sym_name = "Spad"} : () -> () loc("src/acc/Spad.scala":3:7)
  "hw.module"() ({
    %a = "hw.constant"() {value = 1 : i8} : () -> i8 loc(unknown)
    %p00 = "hw.instance"(%a, %a) {argNames = ["io_a", "io_b"], instanceName = "pe_0_0", moduleName = @PE, parameters = [], resultNames = ["io_out"]} : (i8, i8) -> i16 loc("src/acc/Mesh.scala":4:55)
    %p01 = "hw.instance"(%a, %a) {argNames = ["io_a", "io_b"], instanceName = "pe_0_1", moduleName = @PE, parameters = [], resultNames = ["io_out"]} : (i8, i8) -> i16 loc("src/acc/Mesh.scala":4:55)
    %p10 = "hw.instance"(%a, %a) {argNames = ["io_a", "io_b"], instanceName = "pe_1_0", moduleName = @PE, parameters = [], resultNames = ["io_out"]} : (i8, i8) -> i16 loc("src/acc/Mesh.scala":4:55)
    %p11 = "hw.instance"(%a, %a) {argNames = ["io_a", "io_b"], instanceName = "pe_1_1", moduleName = @PE, parameters = [], resultNames = ["io_out"]} : (i8, i8) -> i16 loc("src/acc/Mesh.scala":4:55)
    "hw.output"() : () -> () loc("src/acc/Mesh.scala":3:7)
  }) {module_type = !hw.modty<>, parameters = [], result_locs = [], sym_name = "Mesh"} : () -> () loc("src/acc/Mesh.scala":3:7)
  "hw.module"() ({
  ^bb0(%a: i8 loc("src/acc/Mesh.scala":8:14), %b: i8 loc("src/acc/Mesh.scala":8:14)):
    %z = "hw.constant"() {value = 0 : i8} : () -> i8 loc(unknown)
    %a16 = "comb.concat"(%z, %a) : (i8, i8) -> i16 loc("src/acc/Mesh.scala":9:19)
    %b16 = "comb.concat"(%z, %b) : (i8, i8) -> i16 loc("src/acc/Mesh.scala":9:19)
    %p = "comb.mul"(%a16, %b16) : (i16, i16) -> i16 loc("src/acc/Mesh.scala":9:19)
    "hw.output"(%p) : (i16) -> () loc("src/acc/Mesh.scala":7:7)
  }) {module_type = !hw.modty<input io_a : i8, input io_b : i8, output io_out : i16>, parameters = [], result_locs = [loc("src/acc/Mesh.scala":8:14)], sym_name = "PE"} : () -> () loc("src/acc/Mesh.scala":7:7)
}) : () -> ()
