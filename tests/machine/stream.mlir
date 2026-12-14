module {
  %s0 = "atlas_isa.start"() : () -> !atlas_isa.state
  %s1 = "atlas_isa.beq"(%s0) {word_rs1 = 0 : ui64, word_rs2 = 0 : ui64, word_immediate_4_1 = 0 : ui64, word_immediate_10_5 = 0 : ui64, word_immediate_11 = 0 : ui64, word_immediate_12 = 0 : ui64} : (!atlas_isa.state) -> !atlas_isa.state
  %s2 = "atlas_isa.add"(%s1) {word_rd = 0 : ui64, word_rs1 = 0 : ui64, word_rs2 = 0 : ui64} : (!atlas_isa.state) -> !atlas_isa.state
}
